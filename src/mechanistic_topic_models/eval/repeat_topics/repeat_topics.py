from collections import defaultdict
from typing import Optional

import numpy as np


def compute_repeat_topics(
    topic_word_matrix: np.ndarray,
    top_k: int = 10,
    repeat_threshold: float = 0.7,
    topic_descriptions: Optional[list[list[str]]] = None,
) -> dict:
    """
    Identify repeated topics in a topic model using a vectorized approach.

    This function identifies groups of topics that have significant overlap in their top words,
    which indicates they may be representing the same underlying concept.

    Args:
        topic_word_matrix: Matrix of shape [n_topics, vocab_size] with topic-word weights
        top_k: Number of top words to consider for each topic
        repeat_threshold: Threshold for determining when topics are repeats (0.0-1.0)
        topic_descriptions: Optional list of topic descriptions. If provided, used instead of topic_word_matrix (i.e., for BERTopic).

    Returns:
        dict: Dictionary containing:
            - 'groups': List of groups of repeated topics
            - 'group_sizes': List of sizes for each group
            - 'num_non_unique_topics': Total number of non-unique topics
            - 'total_topics': Total number of topics analyzed
    """
    if topic_descriptions is None:
        # Get top indices for each topic using vectorized operations
        # This returns indices sorted from smallest to largest, so we take the last top_k
        top_indices = np.argsort(topic_word_matrix, axis=1)[:, -top_k:]
        num_topics = topic_word_matrix.shape[0]
    else:
        # If topic_descriptions are provided, use them to create sets
        if len(topic_descriptions[0]) < top_k:
            raise ValueError(
                f"Each topic must have at least {top_k} words. "
                f"Got {len(topic_descriptions[0])} words in the first topic."
            )
        num_topics = len(topic_descriptions)
        unique_words = set(word for topic in topic_descriptions for word in topic[:top_k])
        top_word_index = {word: i for i, word in enumerate(unique_words)}
        top_indices = [
            [top_word_index[word] for word in topic[:top_k]] for topic in topic_descriptions
        ]
        top_indices = np.array(top_indices)

    # Convert to sets for efficient intersection operations
    top_indices_sets = [set(top_indices[i].tolist()) for i in range(num_topics)]

    # Pre-compute threshold value
    overlap_threshold = int(top_k * repeat_threshold)

    # Enhanced Union-Find with path compression and union by rank
    parent = list(range(num_topics))
    rank = [0] * num_topics

    def find(x):
        if parent[x] != x:
            parent[x] = find(parent[x])  # Path compression
        return parent[x]

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            if rank[ra] < rank[rb]:  # Union by rank
                parent[ra] = rb
            elif rank[ra] > rank[rb]:
                parent[rb] = ra
            else:
                parent[rb] = ra
                rank[ra] += 1

    # Vectorized computation of pairwise overlaps would be ideal, but
    # the set intersection operation is not easily vectorizable
    # Instead, we optimize the loop structure
    for j in range(num_topics):
        j_set = top_indices_sets[j]
        for i in range(j):
            # Compute intersection size
            overlap = len(j_set & top_indices_sets[i])
            if overlap >= overlap_threshold:
                union(i, j)

    # Collect components by root with a single pass
    comps = defaultdict(list)
    for idx in range(num_topics):
        root = find(idx)  # Path compression ensures this is efficient
        comps[root].append(idx)

    # Filter for non-singleton components
    non_singleton_components = [
        sorted(members) for members in comps.values() if len(members) > 1
    ]

    # Calculate metrics
    sizes = [len(c) for c in non_singleton_components]
    total_size = sum(sizes)
    num_non_unique = total_size - len(non_singleton_components)

    # Return results as a dictionary
    return {
        "groups": non_singleton_components,
        "group_sizes": sizes,
        "num_non_unique_topics": num_non_unique,
        "total_topics": num_topics,
    }
