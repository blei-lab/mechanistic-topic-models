from typing import Tuple

import numpy as np
import torch
from jaxtyping import Float
from sklearn.cluster import KMeans
from sklearn.metrics.cluster import (
    adjusted_rand_score,
    completeness_score,
    contingency_matrix,
    fowlkes_mallows_score,
    homogeneity_score,
    normalized_mutual_info_score,
    v_measure_score,
)


def compute_topical_alignment_metrics(
    model: "TopicModelABC",
    labels: list[int],
    cluster_type="kmeans",
    num_trials: int = 1,
    reduce_outliers: bool = True,
) -> dict[str, Tuple[float]]:
    """Computes topical alignment metrics for a given topic model.

    This function evaluates how well the document clusters (as determined by the model)
    align with the ground truth labels using various clustering metrics.

    Args:
        model (TopicModelABC): The trained topic model to evaluate.
        labels (List[Any]): A list of ground truth labels for the documents.
        cluster_type (str, optional): The clustering strategy to use. Must be either "max_topic" or "kmeans". Defaults to "kmeans".
        num_trials (int, optional): The number of trials to run for k-means clustering. Defaults to 1.
        reduce_outliers (bool, optional): If True, outliers will be removed from the document distributions before clustering. Defaults to False. The model must be BERTopicModel or MBERTopicModel.
    Returns:
        Dict[str, Tuple[float]]: A dictionary of the average and standard deviation of each metric.
    """
    document_distributions = model.predict_topics().detach().cpu()

    # Hacky way to check if the model is a BERTopicModel or MBERTopicModel
    if reduce_outliers and hasattr(model, "bertopic"):
        document_distributions[:, -1] = 0

        # Renormalize the document distributions after setting the last topic to 0
        document_distributions = document_distributions / torch.sum(
            document_distributions, dim=1, keepdim=True
        )

    # Set num_clusters as the number of unique values in labels
    num_clusters = len(set(labels))
    all_metrics = []

    for i in range(num_trials):
        document_clusters = _get_document_clusters(
            document_distributions, cluster_type, num_clusters=num_clusters, seed=i
        )
        metrics = {
            "adjusted_rand_score": adjusted_rand_score(labels, document_clusters),
            "purity_score": _purity_score(labels, document_clusters),
            "normalized_mutual_info_score": normalized_mutual_info_score(
                labels, document_clusters
            ),
            "fowlkes_mallows_score": fowlkes_mallows_score(labels, document_clusters),
            "homogeneity_score": homogeneity_score(labels, document_clusters),
            "v_measure_score": v_measure_score(labels, document_clusters),
            "completeness_score": completeness_score(labels, document_clusters),
        }
        all_metrics.append(metrics)

    # Compute average and standard deviation of each metric
    metrics = {}

    for metric in all_metrics[0].keys():
        metric_values = [m[metric] for m in all_metrics]
        metrics[metric] = (np.mean(metric_values), np.std(metric_values))

    return metrics


def _purity_score(labels_true: list[int], labels_pred: list[int]) -> float:
    """Computes the purity score for a clustering assignment.

    The purity score takes the plurality of ground-truth labels in each predicted cluster and assigns a higher score to more homogeneous clusters.

    Args:
        labels_true (List[int]): The ground truth labels.
        labels_pred (List[int]): The predicted cluster labels.
    Returns:
        float: The purity score.
    """
    computed_matrix = contingency_matrix(labels_true, labels_pred)
    return np.sum(np.amax(computed_matrix, axis=0)) / np.sum(computed_matrix)


def _get_document_clusters(
    doc_logits_dists: Float[torch.Tensor, "num_docs num_topics"],
    cluster_type: str,
    num_clusters: int = None,
    seed: int = None,
) -> list[int]:
    """Determines document clusters based on document-topic distributions.

    This function assigns cluster labels to documents using one of two clustering strategies:
    - **"max_topic"**: The cluster label is determined by the topic with the maximum probability in the document's topic distribution.
    - **"kmeans"**: K-means clustering is applied to the document-topic distributions to determine cluster assignments.

    Args:
        doc_logits_dists (Float[torch.Tensor, "num_docs num_topics"]): A tensor containing the document-topic distributions.
        cluster_type (str): The labeling strategy to use. Must be either "max_topic" or "kmeans".
        num_clusters (int, optional): The number of clusters for k-means clustering. Required if `cluster_type` is "kmeans".

    Returns:
        List[int]: A list of cluster labels for each document.

    Raises:
        ValueError: If an invalid `cluster_type` is provided.
        ValueError: If `num_clusters` is not provided when `cluster_type` is "kmeans".
    """
    if cluster_type == "max_topic":
        return torch.argmax(doc_logits_dists, dim=1).flatten().tolist()
    elif cluster_type == "kmeans":
        # If num_clusters is not provided, throw an error
        if num_clusters is None:
            raise ValueError("You must provide num_clusters when using k-means clustering.")
        # Perform k-means clustering
        kmeans = KMeans(n_clusters=num_clusters, n_init=10, random_state=seed)
        kmeans.fit(doc_logits_dists)
        return list(kmeans.labels_)
    else:
        raise ValueError(
            "Invalid cluster_type. Please provide either 'max_topic' or 'kmeans'."
        )
