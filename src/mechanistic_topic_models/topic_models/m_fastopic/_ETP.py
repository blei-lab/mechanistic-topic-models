from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from .logging_utils import get_logger, log_sinkhorn_metrics

# Set up logger
logger = get_logger("MFASTopic.ETP", "WARNING")


class ETP(nn.Module):
    """
    Entropic Transport Plan (ETP) module.

    Implements Sinkhorn's algorithm to compute optimal transport plans between distributions
    with entropic regularization. This module finds the transport plan that minimizes the
    transport cost while maintaining the marginal constraints.

    The algorithm solves the following optimization problem:
    min_{P} <P, M> - (1/alpha) * H(P)
    s.t. P1 = a, P^T1 = b

    where:
    - M is the cost matrix (pairwise distances)
    - H(P) is the entropy of P
    - a and b are the source and target marginal distributions

    Args:
        sinkhorn_alpha (float): Regularization parameter for the Sinkhorn algorithm.
                               Higher values lead to sparser transport plans.
        init_a_dist (Optional[torch.Tensor]): Initial distribution for the source (a).
                                             Shape: (n, 1)
        init_b_dist (Optional[torch.Tensor]): Initial distribution for the target (b).
                                             Shape: (m, 1)
        OT_max_iter (int): Maximum number of iterations for Sinkhorn's algorithm.
        stopThr (float): Stopping threshold for convergence.
        epsilon (float): Small constant to prevent division by zero in Sinkhorn iterations.
    """

    def __init__(
        self,
        sinkhorn_alpha: float,
        init_a_dist: Optional[torch.Tensor] = None,
        init_b_dist: Optional[torch.Tensor] = None,
        OT_max_iter: int = 5000,
        stopThr: float = 1e-4,
        epsilon: float = 1e-16,
        log_metrics: bool = False,
        metric_prefix: str = "",
        num_elements_b_to_distribute: Optional[int] = None,
    ):
        super().__init__()
        self.sinkhorn_alpha = sinkhorn_alpha
        self.OT_max_iter = OT_max_iter
        self.stopThr = stopThr
        self.epsilon = epsilon  # Small constant to prevent division by zero
        self.init_a_dist = init_a_dist
        self.init_b_dist = init_b_dist
        self.log_metrics = log_metrics
        self.metric_prefix = metric_prefix
        self.num_elements_b_to_distribute = num_elements_b_to_distribute

        if init_a_dist is not None:
            self.a_dist = init_a_dist

        if init_b_dist is not None:
            self.b_dist = init_b_dist

    def forward_old(
        self, distance_matrix: torch.Tensor, training_step: Optional[int] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute optimal transport plan given a distance matrix.

        Implements Sinkhorn's algorithm to find the transport plan that minimizes
        the transport cost with entropic regularization. The algorithm iteratively
        updates scaling vectors u and v until the marginal constraints are satisfied
        within the specified tolerance.

        Args:
            distance_matrix (torch.Tensor): Pairwise distance matrix between source and target.
                                           Shape: (n, m) where n is the number of source points
                                           and m is the number of target points.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]:
                - loss_ETP: The transport cost (scalar)
                - transp: The transport plan matrix. Shape: (n, m)
                  This matrix P satisfies:
                  - P >= 0 (element-wise non-negativity)
                  - P1 ≈ a (row sum constraint)
                  - P^T1 ≈ b (column sum constraint)
        """
        # Sinkhorn's algorithm
        M = distance_matrix  # Shape: (n, m)
        device = M.device

        # Initialize marginal distributions if not provided
        if self.init_a_dist is None:
            # Uniform distribution over source points
            a = (torch.ones(M.shape[0]) / M.shape[0]).unsqueeze(1).to(device)  # Shape: (n, 1)
        else:
            a = F.softmax(self.a_dist, dim=0).to(device)  # Shape: (n, 1)

        if self.init_b_dist is None:
            # Uniform distribution over target points
            b = (torch.ones(M.shape[1]) / M.shape[1]).unsqueeze(1).to(device)  # Shape: (m, 1)
        else:
            b = F.softmax(self.b_dist, dim=0).to(device)  # Shape: (m, 1)
            if self.num_elements_b_to_distribute is not None:
                epsilon = self.num_elements_b_to_distribute / b.size()[0]
                # We distribute some weight to every topic uniformly to avoid dead topics
                b = b * (1 - epsilon) + epsilon / b.size()[0]  # Ensure b sums to 1

        # Initialize scaling vector u
        u = (torch.ones_like(a) / a.size()[0]).to(device)  # Shape: (n, 1)

        # Compute kernel matrix K = exp(-alpha * M)
        K = torch.exp(-M * self.sinkhorn_alpha)  # Shape: (n, m)

        # Sinkhorn iterations
        err = 1
        cpt = 0
        logger.debug(
            f"Starting Sinkhorn iterations with stopThr={self.stopThr}, max_iter={self.OT_max_iter}"
        )

        while err > self.stopThr and cpt < self.OT_max_iter:
            # Update v: v = b / (K^T u)
            v = torch.div(b, torch.matmul(K.t(), u) + self.epsilon)  # Shape: (m, 1)

            # Update u: u = a / (K v)
            u = torch.div(a, torch.matmul(K, v) + self.epsilon)  # Shape: (n, 1)

            cpt += 1

            # Check convergence every 50 iterations
            if cpt % 10 == 1:
                with torch.no_grad():
                    err = self.check_convergence(K, u, v, a, b)
                    # bb = torch.mul(v, torch.matmul(K.t(), u))  # Shape: (m, 1)
                    # err = torch.norm(torch.sum(torch.abs(bb - b), dim=0), p=float("inf"))
                    logger.debug(f"Sinkhorn iteration {cpt}, error: {err:.6f}")

        # Compute transport plan: P = diag(u) K diag(v)
        transp = u * (K * v.T)  # Shape: (n, m)

        print(f"Sinkhorn iterations completed: {cpt} iterations, final error: {err:.6f}")

        # Compute transport cost: <P, M>
        loss_ETP = torch.sum(transp * M)  # Scalar

        logger.debug(f"Sinkhorn completed after {cpt} iterations with final error {err:.6f}")
        logger.debug(f"Transport cost: {loss_ETP:.4f}")

        # Log comprehensive Sinkhorn metrics if enabled
        if self.log_metrics:
            log_sinkhorn_metrics(
                M,
                K,
                u,
                v,
                a,
                b,
                transp,
                err,
                self.metric_prefix,
                enabled=True,
                training_step=training_step,
            )

        return loss_ETP, transp

    def forward(
        self, distance_matrix: torch.Tensor, training_step: Optional[int] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute optimal transport plan given a distance matrix.

        Implements Sinkhorn's algorithm to find the transport plan that minimizes
        the transport cost with entropic regularization. The algorithm iteratively
        updates scaling vectors u and v until the marginal constraints are satisfied
        within the specified tolerance.

        Args:
            distance_matrix (torch.Tensor): Pairwise distance matrix between source and target.
                                        Shape: (n, m) where n is the number of source points
                                        and m is the number of target points.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]:
                - loss_ETP: The transport cost (scalar)
                - transp: The transport plan matrix. Shape: (n, m)
                This matrix P satisfies:
                - P >= 0 (element-wise non-negativity)
                - P1 ≈ a (row sum constraint)
                - P^T1 ≈ b (column sum constraint)
        """
        # Sinkhorn's algorithm
        M = distance_matrix  # Shape: (n, m)
        device = M.device

        # Initialize marginal distributions if not provided
        if self.init_a_dist is None:
            # Uniform distribution over source points
            a = (torch.ones(M.shape[0]) / M.shape[0]).unsqueeze(1).to(device)  # Shape: (n, 1)
        else:
            a = F.softmax(self.a_dist, dim=0).to(device)  # Shape: (n, 1)

        if self.init_b_dist is None:
            # Uniform distribution over target points
            b = (torch.ones(M.shape[1]) / M.shape[1]).unsqueeze(1).to(device)  # Shape: (m, 1)
        else:
            b = F.softmax(self.b_dist, dim=0).to(device)  # Shape: (m, 1)

        # LOG-DOMAIN STABILIZATION: Work in log-space to avoid extreme scaling values
        log_a = torch.log(a + 1e-30)  # Shape: (n, 1)
        log_b = torch.log(b + 1e-30)  # Shape: (m, 1)

        # Initialize log-domain scaling vectors
        log_u = torch.zeros_like(log_a)  # Shape: (n, 1)
        log_v = torch.zeros_like(log_b)  # Shape: (m, 1)

        # Pre-compute log-kernel matrix for efficiency
        log_K = -M * self.sinkhorn_alpha  # Shape: (n, m)

        # TEST
        # std_M = torch.std(M)
        # log_K = log_K / (std_M + 1e-30)  # Normalize by std to prevent overflow in log domain

        # Sinkhorn iterations in log-domain
        err = 1
        cpt = 0
        logger.debug(
            f"Starting Sinkhorn iterations with stopThr={self.stopThr}, max_iter={self.OT_max_iter}"
        )

        while err > self.stopThr and cpt < self.OT_max_iter:
            # LOG-DOMAIN UPDATE: log(v) = log(b) - logsumexp(log(K^T) + log(u), dim=0)
            # This is equivalent to: v = b / (K^T @ u) but numerically stable
            # log_K.T has shape (m, n), log_u has shape (n, 1)
            # We need to broadcast properly: log_K.T + log_u.T
            log_Ku = log_K.T + log_u.T  # Shape: (m, n)
            log_v = log_b - torch.logsumexp(log_Ku, dim=1).unsqueeze(1)  # Shape: (m, 1)

            # LOG-DOMAIN UPDATE: log(u) = log(a) - logsumexp(log(K) + log(v^T), dim=1)
            # This is equivalent to: u = a / (K @ v) but numerically stable
            # log_K has shape (n, m), log_v has shape (m, 1)
            # We need to broadcast properly: log_K + log_v.T
            log_Kv = log_K + log_v.T  # Shape: (n, m)
            log_u = log_a - torch.logsumexp(log_Kv, dim=1).unsqueeze(1)  # Shape: (n, 1)

            assert log_u.shape == (
                log_a.shape[0],
                1,
            ), f"Shape mismatch: log_u {log_u.shape}, log_a {log_a.shape}"
            assert log_v.shape == (
                log_b.shape[0],
                1,
            ), f"Shape mismatch: log_v {log_v.shape}, log_b {log_b.shape}"

            cpt += 1

            # Check convergence every 10 iterations

            if cpt % 10 == 1:
                # Absorb current scalings
                log_K = log_K + log_u + log_v.T
                # Reset scalings
                log_u = torch.zeros_like(log_a)
                log_v = torch.zeros_like(log_b)

                with torch.no_grad():
                    err = self.check_convergence(log_K, log_u, log_v, a, b)
                    logger.debug(f"Sinkhorn iteration {cpt}, error: {err:.6f}")

        # Convert final results back to linear domain for compatibility
        u = torch.exp(log_u)  # Shape: (n, 1)
        v = torch.exp(log_v)  # Shape: (m, 1)
        K = torch.exp(log_K)  # Shape: (n, m)

        # Compute transport plan: P = diag(u) K diag(v)
        transp = u * (K * v.T)  # Shape: (n, m)

        print(f"Sinkhorn iterations completed: {cpt} iterations, final error: {err:.6f}")

        # Compute transport cost: <P, M>
        loss_ETP = torch.sum(transp * M)  # Scalar

        logger.debug(f"Sinkhorn completed after {cpt} iterations with final error {err:.6f}")
        logger.debug(f"Transport cost: {loss_ETP:.4f}")

        # Log comprehensive Sinkhorn metrics if enabled
        if self.log_metrics:
            log_sinkhorn_metrics(
                M,
                K,
                u,
                v,
                a,
                b,
                transp,
                err,
                self.metric_prefix,
                enabled=True,
                training_step=training_step,
            )

        return loss_ETP, transp

    def check_convergence_old(self, K, u, v, a, b):
        """Check both marginal constraints efficiently."""
        # Row constraint: Ku*v should equal a
        row_sums = u * torch.matmul(K, v)  # Shape: (n, 1)
        row_err = torch.sum(torch.abs(row_sums - a))

        # Column constraint: K^T*u*v should equal b
        col_sums = v * torch.matmul(K.t(), u)  # Shape: (m, 1)
        col_err = torch.sum(torch.abs(col_sums - b))

        total_err = row_err + col_err
        return total_err.item()

    def check_convergence(self, log_K, log_u, log_v, a, b):
        """
        Check convergence by verifying the marginal constraints.
        The transport plan is P = diag(u) @ K @ diag(v)
        We need: P @ 1 = a and P^T @ 1 = b
        """
        with torch.no_grad():
            # Row constraint: (u ⊙ (K @ v)) should equal a
            # In log domain: log(u) + log(K @ v) should equal log(a)
            log_Kv = log_K + log_v.T  # Shape: (n, m)
            log_Kv_sum = torch.logsumexp(
                log_Kv, dim=1, keepdim=True
            )  # log(K @ v), Shape: (n, 1)
            log_row_sums = log_u + log_Kv_sum  # log(u ⊙ (K @ v)), Shape: (n, 1)

            # Column constraint: (v ⊙ (K^T @ u)) should equal b
            # In log domain: log(v) + log(K^T @ u) should equal log(b)
            log_Ku = log_K.T + log_u.T  # Shape: (m, n)
            log_Ku_sum = torch.logsumexp(
                log_Ku, dim=1, keepdim=True
            )  # log(K^T @ u), Shape: (m, 1)
            log_col_sums = log_v + log_Ku_sum  # log(v ⊙ (K^T @ u)), Shape: (m, 1)

            # Compute absolute errors
            row_sums = torch.exp(log_row_sums)  # Shape: (n, 1)
            col_sums = torch.exp(log_col_sums)  # Shape: (m, 1)

            row_abs_err = torch.abs(row_sums - a)
            max_row_err = torch.max(row_abs_err)

            col_abs_err = torch.abs(col_sums - b)
            max_col_err = torch.max(col_abs_err)

            return max(max_row_err.item(), max_col_err.item())
