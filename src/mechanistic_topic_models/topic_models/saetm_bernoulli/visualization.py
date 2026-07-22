"""
Visualization utilities for the SAETMBernoulli topic model.

This file contains functions for creating visualizations of topic models,
including theta distributions and topic-feature matrices.
"""

import io
from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch

# Fixed seed for consistent sampling in visualizations
VIZ_SEED = 42


def create_theta_visualization(
    theta: torch.Tensor,
    max_docs: int = 20,
    max_topics: Optional[int] = None,
    title: str = "Document-Topic Distribution (Theta)",
    seed: int = VIZ_SEED,
    use_fixed_docs: bool = False,
) -> Tuple[plt.Figure, np.ndarray]:
    """
    Create a visualization of theta (document-topic) distributions.

    Args:
        theta: Tensor of shape [num_docs, num_topics] containing document-topic distributions
        max_docs: Maximum number of documents to include in the visualization
        max_topics: Maximum number of topics to include in the visualization
        title: Title for the visualization
        seed: Random seed for consistent sampling
        use_fixed_docs: If True, assumes theta already contains the fixed set of documents for visualization

    Returns:
        fig: Matplotlib figure object
        theta_np: Numpy array of the visualized theta values
    """
    # Convert to numpy for visualization
    theta_np = theta.detach().cpu().numpy()

    # Sample documents if there are too many and we're not using fixed docs
    num_docs = theta_np.shape[0]
    if not use_fixed_docs and max_docs is not None and num_docs > max_docs:
        # Use a local random state with fixed seed for consistent sampling
        rng = np.random.RandomState(seed)
        indices = rng.choice(num_docs, max_docs, replace=False)
        theta_np = theta_np[indices]

    # Limit number of topics if specified
    if max_topics is not None and theta_np.shape[1] > max_topics:
        theta_np = theta_np[:, :max_topics]

    # Create figure
    fig, ax = plt.subplots(figsize=(10, 8))

    # Create heatmap
    im = ax.imshow(theta_np, aspect="auto", cmap="viridis")

    # Add colorbar
    plt.colorbar(im, ax=ax, label="Probability")

    # Set labels and title
    ax.set_xlabel("Topics")
    ax.set_ylabel("Documents")
    ax.set_title(title)

    # Add grid lines
    ax.set_xticks(np.arange(theta_np.shape[1]))
    ax.set_yticks(np.arange(theta_np.shape[0]))

    # Rotate x-axis labels for better readability
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # Adjust layout
    plt.tight_layout()

    return fig, theta_np


def create_topic_visualization(
    topic_feature_matrix: torch.Tensor,
    max_topics: Optional[int] = None,
    max_features: int = 100,
    title: str = "Topic-Feature Matrix",
) -> Tuple[plt.Figure, np.ndarray]:
    """
    Create a visualization of the topic-feature matrix.

    Args:
        topic_feature_matrix: Tensor of shape [num_topics, num_features] containing topic-feature probabilities
        max_topics: Maximum number of topics to include in the visualization
        max_features: Maximum number of features to include in the visualization
        title: Title for the visualization

    Returns:
        fig: Matplotlib figure object
        matrix_np: Numpy array of the visualized matrix values
    """
    # Convert to numpy for visualization
    matrix_np = topic_feature_matrix.detach().cpu().numpy()

    # Limit number of topics if specified
    if max_topics is not None and matrix_np.shape[0] > max_topics:
        matrix_np = matrix_np[:max_topics]

    # Find top features per topic if max_features is specified
    if max_features is not None and matrix_np.shape[1] > max_features:
        # Get the top features across all topics
        feature_importance = matrix_np.sum(axis=0)
        top_feature_indices = np.argsort(feature_importance)[-max_features:]
        matrix_np = matrix_np[:, top_feature_indices]

    # Create figure
    fig, ax = plt.subplots(figsize=(12, 8))

    # Create heatmap
    im = ax.imshow(matrix_np, aspect="auto", cmap="viridis")

    # Add colorbar
    plt.colorbar(im, ax=ax, label="Probability")

    # Set labels and title
    ax.set_xlabel("Features")
    ax.set_ylabel("Topics")
    ax.set_title(title)

    # Add grid lines
    ax.set_xticks(np.arange(matrix_np.shape[1]))
    ax.set_yticks(np.arange(matrix_np.shape[0]))

    # Rotate x-axis labels for better readability
    plt.setp(ax.get_xticklabels(), rotation=90, ha="right", rotation_mode="anchor")

    # Adjust layout
    plt.tight_layout()

    return fig, matrix_np


def create_doc_topic_bar_visualization(
    theta: torch.Tensor,
    num_docs: int = 3,
    title: str = "Document-Topic Distribution (Bar Plot)",
    seed: int = VIZ_SEED,
    use_fixed_docs: bool = False,
    doc_indices: Optional[torch.Tensor] = None,
) -> Tuple[plt.Figure, np.ndarray]:
    """
    Create a bar plot visualization of topic distributions for a few documents.

    Args:
        theta: Tensor of shape [num_docs, num_topics] containing document-topic distributions
        num_docs: Number of documents to include in the visualization
        title: Title for the visualization
        seed: Random seed for consistent sampling
        use_fixed_docs: If True, assumes theta already contains the fixed set of documents for visualization
        doc_indices: Optional tensor of document indices for labeling when using fixed docs

    Returns:
        fig: Matplotlib figure object
        theta_np: Numpy array of the visualized theta values
    """
    # Convert to numpy for visualization
    theta_np = theta.detach().cpu().numpy()

    # Sample documents if there are too many and we're not using fixed docs
    total_docs = theta_np.shape[0]
    if not use_fixed_docs and total_docs > num_docs:
        # Use a local random state with fixed seed for consistent sampling
        rng = np.random.RandomState(seed)
        indices = rng.choice(total_docs, num_docs, replace=False)
        theta_np = theta_np[indices]
    else:
        # If we have fewer documents than requested or using fixed docs, use all of them
        num_docs = total_docs
        indices = doc_indices if doc_indices is not None else np.arange(total_docs)

    # Create figure with subplots for each document
    fig, axes = plt.subplots(num_docs, 1, figsize=(12, 4 * num_docs))

    # Handle the case where num_docs = 1
    if num_docs == 1:
        axes = [axes]

    # Create bar plots for each document
    for i, ax in enumerate(axes):
        # Get topic distribution for this document
        doc_topics = theta_np[i]

        # Create bar plot
        x = np.arange(len(doc_topics))
        ax.bar(x, doc_topics)

        # Get the document index for the title
        if use_fixed_docs and doc_indices is not None:
            # Use the actual document index from the validation set
            index = (
                doc_indices[i].item()
                if isinstance(doc_indices[i], torch.Tensor)
                else doc_indices[i]
            )
        else:
            # Use the sampled index or sequential index
            index = indices[i] if isinstance(indices, np.ndarray) else i

        # Set labels and title
        ax.set_xlabel("Topics")
        ax.set_ylabel("Probability")
        ax.set_title(f"Document {index} Topic Distribution")

        # Set x-ticks
        if len(doc_topics) <= 50:
            ax.set_xticks(x)
        else:
            # If there are too many topics, show fewer ticks
            step = len(doc_topics) // 20
            ax.set_xticks(x[::step])

    # Set overall title
    fig.suptitle(title, fontsize=16)

    # Adjust layout
    plt.tight_layout(rect=[0, 0, 1, 0.95])  # Make room for suptitle

    return fig, theta_np


def fig_to_image(fig):
    """
    Convert a matplotlib figure to an image that can be logged to wandb.

    Args:
        fig: Matplotlib figure object

    Returns:
        numpy.ndarray: Image data as a numpy array
    """
    # Save figure to a BytesIO object
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100)
    buf.seek(0)

    # Convert BytesIO to numpy array using PIL
    from PIL import Image

    image = Image.open(buf)
    image_array = np.array(image)

    # Close the figure and BytesIO
    plt.close(fig)
    buf.close()

    return image_array
