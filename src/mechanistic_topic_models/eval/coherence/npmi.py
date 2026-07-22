from typing import Optional

import torch


def compute_npmi_coherence(
    topic_word_matrix: torch.Tensor,
    counts_matrix: torch.Tensor,
    top_k: int = 10,
    top_word_indices: Optional[torch.Tensor] = None,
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
        top_k: Number of top words to consider per topic (default: 10)
        top_word_indices: Optional tensor of shape [num_topics, top_k] containing indices of top words. If provided, used instead of topic_word_matrix (i.e., for BERTopic).

    Returns:
        float: Average topic coherence score
    """
    # Ensure all tensors are on the same device
    device = counts_matrix.device
    num_docs = counts_matrix.shape[0]

    # Convert counts matrix to binary occurrence matrix
    binary_doc_word = (counts_matrix > 0).float()

    # Get document frequencies for each word
    doc_word_freq = binary_doc_word.sum(dim=0)  # [vocab_size]

    if top_word_indices is None:
        topic_word_matrix = topic_word_matrix.to(device)
        num_topics, vocab_size = topic_word_matrix.shape

        # Get top N words for all topics at once
        top_words = torch.topk(topic_word_matrix, top_k, dim=1)[1]  # [num_topics, top_k]
    else:
        num_topics = top_word_indices.shape[0]
        top_words = top_word_indices.to(device)  # [num_topics, top_k]

    # Create all possible word pairs for NPMI calculation
    # We'll create indices for all pairs (i,j) where i < j
    pairs = torch.combinations(
        torch.arange(top_k, device=device), r=2
    )  # All pairs (i,j) where i < j

    # Initialize coherence scores tensor
    coherence_scores = torch.zeros(num_topics, device=device)

    # Process all topics in a vectorized way
    for topic_idx in range(num_topics):
        # Get the top words for this topic
        topic_top_words = top_words[topic_idx]  # [top_k]

        # Get word frequencies for these top words
        word_freqs = doc_word_freq[topic_top_words]  # [top_k]

        # Extract document-word matrix for just these top words
        # This gives us a binary matrix of shape [num_docs, top_k]
        # where each element [d, w] is 1 if document d contains word w
        topic_doc_word = binary_doc_word[:, topic_top_words]

        # Compute co-occurrence matrix for these top words
        # Shape: [top_k, top_k] where [i, j] contains the count of documents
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
