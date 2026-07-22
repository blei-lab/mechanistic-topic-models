import gc
from typing import Literal

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.special import gammaln

EPSILON = 1e-10


def offload_from_gpu(obj):
    """
    Deletes the object and clears the cache to free up GPU space.

    Args:
        obj: The object to delete.

    Returns:
        None
    """
    del obj  # deleting the model

    gc.collect()
    torch.cuda.empty_cache()


def get_best_device() -> Literal["cpu", "cuda", "mps"]:
    """
    Get the best device to use while training
    """
    # check if cuda is available
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    else:
        return "cpu"


def generate_seed_from_rng(rng: np.random.Generator):
    """
    Generates a random seed from the given random number generator.

    Args:
        rng (np.random.Generator): The random number generator.

    Returns:
        int: A random seed.
    """
    return rng.integers(0, 2**32 - 1, dtype=np.int64)


def generalized_log_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Computes the matrix product of two tensors in the log domain, handling log probabilities
    efficiently with arbitrary batch dimensions by using the log-sum-exp trick to avoid
    underflow and overflow issues.

    In other words, this does efficiently and stably the operation
    `c = log(exp(a) @ exp(b))`.

    Parameters:
    -----------
    a : torch.Tensor
        A tensor with log probabilities, where arbitrary leading dimensions represent batch,
        followed by rows and columns.
    b : torch.Tensor
        A tensor with log probabilities, where arbitrary leading dimensions represent batch,
        followed by rows and columns. The second-to-last dimension of b should match
        the last dimension of a.

    Returns:
    --------
    torch.Tensor
        The result of the matrix multiplication in the log domain.

    Notes:
    ------
    This function uses the log-sum-exp trick for numerical stability. The main
    steps include shifting values by their maximums along appropriate dimensions,
    exponentiating, performing batched matrix multiplication, and then taking
    the log of the result while adding back the maximum shifts.
    """
    # Shift matrices by their max values for numerical stability
    max_a, _ = torch.max(a, dim=-1, keepdim=True)  # max along `k` dimension of `a`
    max_b, _ = torch.max(b, dim=-2, keepdim=True)  # max along `k` dimension of `b`

    # Shifted exponentiations
    exp_a = torch.exp(a - max_a)
    exp_b = torch.exp(b - max_b)

    # Generalized matrix multiplication for arbitrary batch sizes
    c = torch.matmul(exp_a, exp_b)

    # Log of the result, adjusting for the shifts
    c = torch.log(c + EPSILON)
    c += max_a + max_b  # Adding the max shifts back

    return c


def log_prob_dirichlet_from_log_probs(
    log_probs: torch.Tensor,
    alpha: torch.Tensor,
    for_diff: bool = False,
    clip_value: float = -10,
) -> torch.Tensor:
    """
    Computes the log probability of a Dirichlet distribution given logits,
    without converting them to probabilities and without expanding `alpha`.

    Parameters:
    -----------
    log_probs : torch.Tensor
        Tensor of probs with shape (..., num_classes).
        The probs can have any number of batch dimensions, as long as the last
        dimension is num_classes.

    alpha : torch.Tensor
        Concentration parameters of the Dirichlet distribution with shape (num_classes,).
        This function assumes `alpha` always has this shape and leverages broadcasting
        for efficient computation without expanding `alpha`.

    for_diff : bool, optional (default = False)
        If True, the function returns the log probability for differentiation.
        In particular it avoids computing constants that do not affect the gradient.

    clip_value : float, optional
        The value to clip the log probabilities to avoid numerical instability.
        This is applied before summing the log probabilities. A clip value of -10
        means that the smallest probability will be clipped to 1e-10.

    Returns:
    --------
    log_prob : torch.Tensor
        The log probability of the Dirichlet distribution with shape matching the
        batch dimensions of `logits`.

    Shape:
    ------
    - Input:
        - log_probs: (..., num_classes)
        - alpha: (num_classes,)
    - Output:
        - log_prob: (...)

    Example:
    --------
    >>> probs = torch.softmax(torch.randn(2, 3))  # Shape: (batch_size=2, num_classes=3)
    >>> alpha = torch.tensor([0.5, 0.5, 0.5])  # Shape: (num_classes=3)
    >>> log_prob = log_prob_dirichlet_from_logits_direct(logits, alpha)
    >>> print("Log probability:", log_prob)
    >>> print("Shape of log_prob:", log_prob.shape)
    # Output:
    # Log probability: tensor([-1.8379, -1.8379])
    # Shape of log_prob: torch.Size([2])
    """
    # Ensure that alpha has the correct shape
    if alpha.dim() != 1 or alpha.shape[0] != log_probs.shape[-1]:
        raise ValueError(
            "alpha must be a 1D tensor with shape (num_classes,) matching the last dimension of logits"
        )

    # Step 1: Compute sum over last dimension using broadcasting
    # alpha - 1: (num_classes,)
    # log_probs: (..., num_classes)
    # (alpha - 1) * log_probs: (..., num_classes)
    clipped_log_probs = torch.clamp(log_probs, min=clip_value)
    sum_alpha_log_probs = torch.sum(
        (alpha - 1) * clipped_log_probs, dim=-1
    )  # sum_alpha_log_probs: (...)
    log_prob = sum_alpha_log_probs

    # Step 2: Compute constants for Dirichlet log probability
    if not for_diff:
        alpha_sum = torch.sum(alpha)  # scalar
        log_gamma_sum_alpha = gammaln(alpha_sum)  # scalar
        sum_log_gamma_alpha = torch.sum(gammaln(alpha))  # scalar

        log_prob = log_prob - log_gamma_sum_alpha + sum_log_gamma_alpha

    return log_prob


def get_padded_and_mask(llm_activations: torch.Tensor):
    """
    Pad the activations with zeros and create a mask for padding.

    Args:
        llm_activations (torch.Tensor): The activations to pad.

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: The padded activations and the padding mask.
    """
    padding_mask = torch.zeros(
        len(llm_activations), max([llma.shape[0] for llma in llm_activations])
    )
    for i, seq in enumerate(llm_activations):
        padding_mask[i, : seq.shape[0]] = 1
    padded_sequences = pad_sequence(llm_activations, batch_first=True)
    return padded_sequences, padding_mask


def mean_with_padding(tensor: torch.Tensor, padding_mask: torch.Tensor, dim):
    """
    Computes the mean of `tensor` along the specified dimension, ignoring elements where `padding_mask` is zero.

    Args:
        tensor (torch.Tensor): The input tensor to compute the mean on.
        padding_mask (torch.Tensor): A mask with the same shape as `tensor` on the specified dimension.
                                     Values should be 1 for valid tokens and 0 for padding.
        dim (int): The dimension along which to compute the mean.

    Returns:
        torch.Tensor: The mean of `tensor` along `dim`, ignoring padded elements.
    """
    # Check if padding_mask has the correct shape for the specified dimension
    if padding_mask.ndim != tensor.ndim:
        raise ValueError(
            f"padding_mask has incorrect number of dimensions. Expected {tensor.ndim}, got {padding_mask.ndim}."
        )
    for i in range(tensor.ndim):
        if padding_mask.shape[i] != tensor.shape[i] and padding_mask.shape[i] != 1:
            raise ValueError(
                f"padding_mask has incorrect shape for dimension {i}. Expected {tensor.shape[i]} or 1, got {padding_mask.shape[i]}."
            )

    # Zero out padded positions in `tensor`
    masked_tensor = tensor * padding_mask
    # Compute the sum over the specified dimension, ignoring padded positions
    sum_tensor = masked_tensor.sum(dim=dim)
    # Count the number of valid (non-padded) elements along `dim`
    valid_counts = padding_mask.sum(dim=dim)
    # If the valid count is 0, set the mean_tensor to be 0 along that dimension
    mean_tensor = sum_tensor / valid_counts
    mean_tensor = torch.where(valid_counts > 0, mean_tensor, torch.zeros_like(mean_tensor))

    return mean_tensor


def compute_normalized_entropy(topic_proportions: torch.Tensor) -> float:
    """
    Compute the normalized entropy of topic proportions.

    This function calculates the entropy of the average topic distribution across documents,
    normalized by the maximum possible entropy (log of the number of topics).

    A value of 1.0 indicates perfectly uniform topic usage (all topics used equally),
    while a value of 0.0 indicates complete concentration (only one topic used).

    Args:
        topic_proportions (torch.Tensor): Document-topic proportion matrix [batch_size, num_topics]

    Returns:
        float: Normalized entropy value between 0 and 1
    """
    # Average topic proportions across documents
    avg_proportions = topic_proportions.mean(dim=0)

    # Avoid log(0) by adding a small epsilon
    eps = 1e-10
    avg_proportions = avg_proportions.clamp(min=eps)

    # Compute entropy: -sum(p * log(p))
    entropy = -torch.sum(avg_proportions * torch.log(avg_proportions))

    # Normalize by maximum possible entropy (log of the number of topics)
    num_topics = avg_proportions.shape[0]
    max_entropy = torch.log(torch.tensor(float(num_topics)))

    # Return normalized entropy
    return (entropy / max_entropy).item()


def compute_average_normalized_document_entropy(topic_proportions: torch.Tensor) -> float:
    """
    Compute the average normalized entropy of individual document topic distributions.

    Unlike compute_normalized_entropy which first averages topic proportions across documents
    and then computes entropy, this function:
    1. Computes the normalized entropy for each document's topic distribution individually
    2. Averages these normalized entropy values across all documents

    This measures how entropic individual document distributions are on average,
    rather than how entropic the average distribution is.

    A value of 1.0 indicates that documents tend to use all topics equally,
    while a value of 0.0 indicates that documents tend to focus on single topics.

    Args:
        topic_proportions (torch.Tensor): Document-topic proportion matrix [batch_size, num_topics]

    Returns:
        float: Average normalized document entropy value between 0 and 1
    """
    # Avoid log(0) by adding a small epsilon
    eps = 1e-10
    topic_proportions = topic_proportions.clamp(min=eps)

    # Compute entropy for each document: -sum(p * log(p)) for each row
    document_entropies = -torch.sum(topic_proportions * torch.log(topic_proportions), dim=1)

    # Normalize by maximum possible entropy (log of the number of topics)
    num_topics = topic_proportions.shape[1]
    max_entropy = torch.log(torch.tensor(float(num_topics)))
    normalized_document_entropies = document_entropies / max_entropy

    # Average the normalized entropies across all documents
    return normalized_document_entropies.mean().item()


def compute_topic_word_diversity(topic_feature_matrix: torch.Tensor, top_k: int = 25) -> float:
    """
    Compute the topic diversity as the percentage of unique words in the top k words of all topics.

    Diversity close to 0 indicates redundant topics; diversity close to 1 indicates more varied topics.

    Args:
        topic_feature_matrix (torch.Tensor): Topic-feature probability matrix [num_topics, num_features]
        top_k (int, optional): Number of top words to consider for each topic. Defaults to 25.

    Returns:
        float: Topic diversity value between 0 and 1
    """
    num_topics = topic_feature_matrix.shape[0]

    # Get the indices of the top k words for each topic
    _, top_indices = torch.topk(topic_feature_matrix, k=top_k, dim=1)

    # Convert to a set of unique indices
    unique_words = set()
    all_words = []

    for topic_idx in range(num_topics):
        topic_top_words = top_indices[topic_idx].tolist()
        unique_words.update(topic_top_words)
        all_words.extend(topic_top_words)

    # Calculate diversity as the ratio of unique words to total words
    total_words = num_topics * top_k
    diversity = len(unique_words) / total_words

    return diversity


def compute_topic_coherence(
    topic_word_matrix: torch.Tensor, counts_matrix: torch.Tensor, top_n: int = 10
) -> float:
    """
    Fully vectorized implementation of topic coherence calculation based on NPMI.

    Topic coherence measures how semantically related the top words in a topic are to each other.
    The formula is:
    TC = (1/K) * sum_{k=1}^K (1/45) * sum_{i=1}^10 sum_{j=i+1}^10 f(w_i^(k), w_j^(k))

    Where:
    - K is the number of topics
    - w_i^(k) are the top-10 most likely words in topic k
    - f(·,·) is the normalized pointwise mutual information

    Args:
        topic_word_matrix: Matrix of shape [num_topics, vocab_size] with topic-word distributions
        counts_matrix: Document-term count matrix of shape [num_docs, vocab_size]
        top_n: Number of top words to consider per topic (default: 10)

    Returns:
        float: Average topic coherence score
    """
    # Ensure all tensors are on the same device
    device = counts_matrix.device
    topic_word_matrix = topic_word_matrix.to(device)

    num_topics, vocab_size = topic_word_matrix.shape
    num_docs = counts_matrix.shape[0]

    # Convert counts matrix to binary occurrence matrix
    binary_doc_word = (counts_matrix > 0).float()

    # Get document frequencies for each word
    doc_word_freq = binary_doc_word.sum(dim=0)  # [vocab_size]

    # Get top N words for all topics at once
    top_words = torch.topk(topic_word_matrix, top_n, dim=1)[1]  # [num_topics, top_n]

    # Create all possible word pairs for NPMI calculation
    # We'll create indices for all pairs (i,j) where i < j
    pairs = torch.combinations(
        torch.arange(top_n, device=device), r=2
    )  # All pairs (i,j) where i < j

    # Initialize coherence scores tensor
    coherence_scores = torch.zeros(num_topics, device=device)

    # Process all topics in a vectorized way
    for topic_idx in range(num_topics):
        # Get the top words for this topic
        topic_top_words = top_words[topic_idx]  # [top_n]

        # Get word frequencies for these top words
        word_freqs = doc_word_freq[topic_top_words]  # [top_n]

        # Extract document-word matrix for just these top words
        # This gives us a binary matrix of shape [num_docs, top_n]
        # where each element [d, w] is 1 if document d contains word w
        topic_doc_word = binary_doc_word[:, topic_top_words]

        # Compute co-occurrence matrix for these top words
        # Shape: [top_n, top_n] where [i, j] contains the count of documents
        # that contain both word i and word j
        co_occur = torch.mm(topic_doc_word.t(), topic_doc_word)

        # Extract co-occurrence counts for all pairs
        pair_i = pairs[:, 0]
        pair_j = pairs[:, 1]
        co_occur_counts = co_occur[pair_i, pair_j]  # [num_pairs]

        # Get individual word frequencies for all pairs
        freq_i = word_freqs[pair_i]  # [num_pairs]
        freq_j = word_freqs[pair_j]  # [num_pairs]

        # Filter out pairs with zero co-occurrences
        mask = co_occur_counts > 0
        if not mask.any():
            continue

        co_occur_counts = co_occur_counts[mask]
        freq_i = freq_i[mask]
        freq_j = freq_j[mask]

        # Calculate PMI: log(P(i,j)/(P(i)*P(j)))
        pmi = torch.log(co_occur_counts * num_docs / (freq_i * freq_j))

        # Normalize by -log(P(i,j))
        npmi = pmi / (-torch.log(co_occur_counts / num_docs))

        # Average NPMI for this topic
        coherence_scores[topic_idx] = npmi.mean()

    # Average coherence across all topics with valid scores
    valid_scores = coherence_scores[coherence_scores > 0]
    return valid_scores.mean().item() if len(valid_scores) > 0 else 0.0


def compute_topic_diversity(topic_word_matrix: torch.Tensor, top_n: int = 25) -> float:
    """
    Efficiently compute topic diversity using PyTorch operations.

    Topic diversity measures the uniqueness of words across different topics.
    It's defined as the percentage of unique words in the top words (typically top 25) of all topics.

    - Diversity close to 0: Indicates redundant topics (many topics share the same words)
    - Diversity close to 1: Indicates varied topics (each topic has distinct words)

    Args:
        topic_word_matrix: Matrix of shape [num_topics, vocab_size] with topic-word distributions
        top_n: Number of top words to consider per topic (default: 25)

    Returns:
        float: Topic diversity score (0-1)
    """
    # Make sure topic_word_matrix is on CPU to avoid device issues
    if topic_word_matrix.is_cuda:
        topic_word_matrix = topic_word_matrix.cpu()

    num_topics = topic_word_matrix.shape[0]

    # Get top words for each topic (single operation)
    top_words_indices = torch.topk(topic_word_matrix, top_n, dim=1)[1]  # [num_topics, top_n]

    # Flatten and get unique count using PyTorch operations
    # This avoids converting to Python sets
    unique_words = torch.unique(top_words_indices.flatten())

    # Calculate diversity
    diversity = len(unique_words) / (num_topics * top_n)

    return diversity


def compute_topic_quality(
    topic_word_matrix: torch.Tensor,
    counts_matrix: torch.Tensor,
    coherence_top_n: int = 10,
    diversity_top_n: int = 25,
) -> float:
    """
    Compute topic quality as the product of coherence and diversity.

    This combined metric balances the semantic coherence of individual topics with
    the overall diversity across topics.

    Args:
        topic_word_matrix: Matrix of shape [num_topics, vocab_size] with topic-word distributions
        counts_matrix: Document-term count matrix of shape [num_docs, vocab_size]
        coherence_top_n: Number of top words to consider for coherence calculation (default: 10)
        diversity_top_n: Number of top words to consider for diversity calculation (default: 25)

    Returns:
        float: Topic quality score (coherence * diversity)
    """
    coherence = compute_topic_coherence(
        topic_word_matrix, counts_matrix, top_n=coherence_top_n
    )
    diversity = compute_topic_diversity(topic_word_matrix, top_n=diversity_top_n)

    return coherence * diversity


def compute_average_near_zero_thetas(
    topic_proportions: torch.Tensor, epsilon_factor: float = 10.0
) -> float:
    """
    Compute the average number of near-zero theta values per document.

    This function calculates how many theta values (topic proportions) per document
    are below the threshold of 1/(num_topics * epsilon_factor).

    Args:
        topic_proportions (torch.Tensor): Document-topic proportion matrix [batch_size, num_topics]
        epsilon_factor (float, optional): Factor to determine epsilon threshold. Defaults to 10.0.

    Returns:
        float: Average number of theta values below epsilon per document
    """
    num_topics = topic_proportions.shape[1]

    # Calculate epsilon threshold
    epsilon = 1.0 / (num_topics * epsilon_factor)

    # Count how many theta values are below the epsilon threshold for each document
    below_epsilon = (topic_proportions < epsilon).sum(dim=1).float()

    # Calculate the average across all documents
    avg_below_epsilon = below_epsilon.mean().item()

    return avg_below_epsilon
