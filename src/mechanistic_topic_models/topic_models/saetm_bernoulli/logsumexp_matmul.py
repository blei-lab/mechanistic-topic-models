import torch
import triton
import triton.language as tl


@triton.jit
def _logsumexp_matmul_forward_kernel(
    # Pointers to matrices
    a_ptr,
    b_ptr,
    c_ptr,
    # Matrix dimensions
    M,
    N,
    K,
    # The strides for accessing the matrices
    stride_a_m,
    stride_a_k,
    stride_b_k,
    stride_b_n,
    stride_c_m,
    stride_c_n,
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    """
    Computes C = log(exp(A) @ exp(B)) in a numerically stable way.
    This is equivalent to C_ij = log(sum_k exp(A_ik + B_kj))
    """
    # Program ID
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)

    # Offset to the beginning of the tile
    m_offset = pid_m * BLOCK_SIZE_M
    n_offset = pid_n * BLOCK_SIZE_N

    # Compute the indices for this thread
    m_idx = m_offset + tl.arange(0, BLOCK_SIZE_M)
    n_idx = n_offset + tl.arange(0, BLOCK_SIZE_N)

    # Mask for bounds checking
    m_mask = m_idx < M
    n_mask = n_idx < N

    # Initialize accumulators for max values and sum values
    neg_inf = -float("inf")
    max_vals = tl.full([BLOCK_SIZE_M, BLOCK_SIZE_N], neg_inf, dtype=tl.float32)
    acc_vals = tl.zeros([BLOCK_SIZE_M, BLOCK_SIZE_N], dtype=tl.float32)

    # Iterate through the K dimension in blocks
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K) * BLOCK_SIZE_K, BLOCK_SIZE_K):
        # Process each K element separately to avoid transposing
        for kk in range(BLOCK_SIZE_K):
            if k + kk < K:  # Check if this k index is valid
                # Load a single column of A (M values) and a single row of B (N values)
                a_col_ptr = a_ptr + m_idx * stride_a_m + (k + kk) * stride_a_k
                b_row_ptr = b_ptr + (k + kk) * stride_b_k + n_idx * stride_b_n

                a_col = tl.load(a_col_ptr, mask=m_mask, other=neg_inf)  # Shape: [BLOCK_SIZE_M]
                b_row = tl.load(b_row_ptr, mask=n_mask, other=neg_inf)  # Shape: [BLOCK_SIZE_N]

                # Compute the outer sum: a_col[:, None] + b_row[None, :]
                # This gives us A_ik + B_kj for this specific k for all (i,j) pairs
                sum_vals = (
                    a_col[:, None] + b_row[None, :]
                )  # Shape: [BLOCK_SIZE_M, BLOCK_SIZE_N]

                # Update max values and scale the accumulator
                new_max_vals = tl.maximum(max_vals, sum_vals)
                scale_factor = tl.exp(max_vals - new_max_vals)
                acc_vals = acc_vals * scale_factor

                # Add the new values to the accumulator
                acc_vals = acc_vals + tl.exp(sum_vals - new_max_vals)

                # Update max values
                max_vals = new_max_vals

    # Apply log-sum-exp stabilization: log(sum(exp(x_i))) = max_i(x_i) + log(sum_i(exp(x_i - max_i(x_i))))
    result = tl.log(acc_vals) + max_vals

    # Write the result to C
    c_block_ptr = c_ptr + m_idx[:, None] * stride_c_m + n_idx[None, :] * stride_c_n
    tl.store(c_block_ptr, result, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _logsumexp_matmul_backward_kernel(
    # Pointers to matrices
    grad_output_ptr,
    a_ptr,
    b_ptr,
    grad_a_ptr,
    grad_b_ptr,
    c_ptr,
    # Matrix dimensions
    M,
    N,
    K,
    # The strides for accessing the matrices
    stride_grad_output_m,
    stride_grad_output_n,
    stride_a_m,
    stride_a_k,
    stride_b_k,
    stride_b_n,
    stride_grad_a_m,
    stride_grad_a_k,
    stride_grad_b_k,
    stride_grad_b_n,
    stride_c_m,
    stride_c_n,
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    mode: tl.constexpr,  # 0 for grad_a, 1 for grad_b
):
    """
    Computes the gradients for the logsumexp_matmul operation.

    For mode=0, computes grad_A.
    For mode=1, computes grad_B.
    """
    neg_inf = -float("inf")

    if mode == 0:
        # Computing grad_A: we work with blocks of (M, K)
        pid_m = tl.program_id(axis=0)
        pid_k = tl.program_id(axis=1)

        # Compute offsets and indices
        m_offset = pid_m * BLOCK_SIZE_M
        k_offset = pid_k * BLOCK_SIZE_K

        m_idx = m_offset + tl.arange(0, BLOCK_SIZE_M)
        k_idx = k_offset + tl.arange(0, BLOCK_SIZE_K)

        # Masks for bounds checking
        m_mask = m_idx < M
        k_mask = k_idx < K

        # Initialize gradient accumulation for A
        grad_a_block = tl.zeros([BLOCK_SIZE_M, BLOCK_SIZE_K], dtype=tl.float32)

        # Iterate over all N dimensions to compute the gradient contribution
        for n_offset in range(0, N, BLOCK_SIZE_N):
            n_idx = n_offset + tl.arange(0, BLOCK_SIZE_N)
            n_mask = n_idx < N

            # For each element in the current M,K block, accumulate gradient contributions from all N
            for n_i in range(min(BLOCK_SIZE_N, N - n_offset)):
                n = n_offset + n_i

                # For each row m in the current block
                for m_i in range(BLOCK_SIZE_M):
                    if m_offset + m_i < M:
                        # Load the gradient output value
                        grad_output_val = tl.load(
                            grad_output_ptr
                            + (m_offset + m_i) * stride_grad_output_m
                            + n * stride_grad_output_n,
                            mask=True,
                            other=0.0,
                        )

                        # Load the output value C[m,n]
                        c_val = tl.load(
                            c_ptr + (m_offset + m_i) * stride_c_m + n * stride_c_n,
                            mask=True,
                            other=neg_inf,
                        )

                        # For each k in the current block
                        for k_i in range(BLOCK_SIZE_K):
                            if k_offset + k_i < K:
                                # Load A[m,k] and B[k,n]
                                a_val = tl.load(
                                    a_ptr
                                    + (m_offset + m_i) * stride_a_m
                                    + (k_offset + k_i) * stride_a_k,
                                    mask=True,
                                    other=neg_inf,
                                )
                                b_val = tl.load(
                                    b_ptr + (k_offset + k_i) * stride_b_k + n * stride_b_n,
                                    mask=True,
                                    other=neg_inf,
                                )

                                # Compute the softmax-like term: exp(A[m,k] + B[k,n] - C[m,n])
                                # This gives the gradient contribution
                                softmax_term = tl.exp(a_val + b_val - c_val)

                                # Accumulate gradient
                                grad_a_block[m_i, k_i] += grad_output_val * softmax_term

        # Write back the accumulated gradients for A
        grad_a_ptr_block = (
            grad_a_ptr + m_idx[:, None] * stride_grad_a_m + k_idx[None, :] * stride_grad_a_k
        )
        tl.store(grad_a_ptr_block, grad_a_block, mask=m_mask[:, None] & k_mask[None, :])

    else:  # mode == 1, compute grad_B
        # Computing grad_B: we work with blocks of (K, N)
        pid_k = tl.program_id(axis=0)
        pid_n = tl.program_id(axis=1)

        # Compute offsets and indices
        k_offset = pid_k * BLOCK_SIZE_K
        n_offset = pid_n * BLOCK_SIZE_N

        k_idx = k_offset + tl.arange(0, BLOCK_SIZE_K)
        n_idx = n_offset + tl.arange(0, BLOCK_SIZE_N)

        # Masks for bounds checking
        k_mask = k_idx < K
        n_mask = n_idx < N

        # Initialize gradient accumulation for B
        grad_b_block = tl.zeros([BLOCK_SIZE_K, BLOCK_SIZE_N], dtype=tl.float32)

        # Iterate over all M dimensions to compute the gradient contribution
        for m_offset in range(0, M, BLOCK_SIZE_M):
            m_idx = m_offset + tl.arange(0, BLOCK_SIZE_M)
            m_mask = m_idx < M

            # For each element in the current K,N block, accumulate gradient contributions from all M
            for m_i in range(min(BLOCK_SIZE_M, M - m_offset)):
                m = m_offset + m_i

                # For each k in the current block
                for k_i in range(BLOCK_SIZE_K):
                    if k_offset + k_i < K:
                        # For each n in the current block
                        for n_i in range(BLOCK_SIZE_N):
                            if n_offset + n_i < N:
                                # Load the gradient output value
                                grad_output_val = tl.load(
                                    grad_output_ptr
                                    + m * stride_grad_output_m
                                    + (n_offset + n_i) * stride_grad_output_n,
                                    mask=True,
                                    other=0.0,
                                )

                                # Load the output value C[m,n]
                                c_val = tl.load(
                                    c_ptr + m * stride_c_m + (n_offset + n_i) * stride_c_n,
                                    mask=True,
                                    other=neg_inf,
                                )

                                # Load A[m,k] and B[k,n]
                                a_val = tl.load(
                                    a_ptr + m * stride_a_m + (k_offset + k_i) * stride_a_k,
                                    mask=True,
                                    other=neg_inf,
                                )
                                b_val = tl.load(
                                    b_ptr
                                    + (k_offset + k_i) * stride_b_k
                                    + (n_offset + n_i) * stride_b_n,
                                    mask=True,
                                    other=neg_inf,
                                )

                                # Compute the softmax-like term: exp(A[m,k] + B[k,n] - C[m,n])
                                # This gives the gradient contribution
                                softmax_term = tl.exp(a_val + b_val - c_val)

                                # Accumulate gradient
                                grad_b_block[k_i, n_i] += grad_output_val * softmax_term

        # Write back the accumulated gradients for B
        grad_b_ptr_block = (
            grad_b_ptr + k_idx[:, None] * stride_grad_b_k + n_idx[None, :] * stride_grad_b_n
        )
        tl.store(grad_b_ptr_block, grad_b_block, mask=k_mask[:, None] & n_mask[None, :])


class LogSumExpMatMulFunction(torch.autograd.Function):
    """
    Autograd function for computing C = log(exp(A) @ exp(B)) in a numerically stable way.
    """

    @staticmethod
    def forward(ctx, A, B):
        # Check input dimensions
        assert A.dim() == 2 and B.dim() == 2, "Input matrices must be 2D"
        assert A.size(1) == B.size(0), f"Incompatible dimensions: {A.size()} and {B.size()}"

        # Move tensors to the same device if needed
        if A.device != B.device:
            raise ValueError("A and B must be on the same device")

        # Get dimensions
        M, K = A.shape
        K, N = B.shape

        # Initialize output tensor
        C = torch.empty((M, N), device=A.device, dtype=A.dtype)

        # Determine block sizes based on dimensions
        # These can be tuned for better performance
        BLOCK_SIZE_M = min(triton.next_power_of_2(M), 64)
        BLOCK_SIZE_N = min(triton.next_power_of_2(N), 64)
        BLOCK_SIZE_K = min(triton.next_power_of_2(K), 64)

        # Calculate grid dimensions
        grid = (triton.cdiv(M, BLOCK_SIZE_M), triton.cdiv(N, BLOCK_SIZE_N))

        # Launch the kernel
        _logsumexp_matmul_forward_kernel[grid](
            A,
            B,
            C,
            M,
            N,
            K,
            A.stride(0),
            A.stride(1),
            B.stride(0),
            B.stride(1),
            C.stride(0),
            C.stride(1),
            BLOCK_SIZE_M=BLOCK_SIZE_M,
            BLOCK_SIZE_N=BLOCK_SIZE_N,
            BLOCK_SIZE_K=BLOCK_SIZE_K,
        )

        # Save tensors for backward pass
        ctx.save_for_backward(A, B, C)

        return C

    @staticmethod
    def backward(ctx, grad_output):
        A, B, C = ctx.saved_tensors

        # Calculate gradients using PyTorch operations
        # This is more reliable than the Triton implementation for now

        # For grad_A
        grad_A = torch.zeros_like(A)
        for i in range(A.size(0)):  # Loop over M dimension
            for j in range(B.size(1)):  # Loop over N dimension
                # Calculate softmax-like terms
                softmax_terms = torch.exp(A[i, :] + B[:, j] - C[i, j])
                grad_A[i, :] += grad_output[i, j] * softmax_terms

        # For grad_B
        grad_B = torch.zeros_like(B)
        for i in range(A.size(0)):  # Loop over M dimension
            for j in range(B.size(1)):  # Loop over N dimension
                # Calculate softmax-like terms
                softmax_terms = torch.exp(A[i, :] + B[:, j] - C[i, j])
                grad_B[:, j] += grad_output[i, j] * softmax_terms

        return grad_A, grad_B


def logmmexp(A, B):
    """
    Computes C = log(exp(A) @ exp(B)) in a numerically stable way.

    Args:
        A: Matrix of shape (M, K)
        B: Matrix of shape (K, N)

    Returns:
        C: Matrix of shape (M, N) where C_ij = log(sum_k exp(A_ik + B_kj))
    """
    return LogSumExpMatMulFunction.apply(A, B)
