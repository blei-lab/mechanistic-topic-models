"""
Utility functions for the SAETMBernoulli topic model.

This file contains utility functions for training and evaluating the SAETMBernoulli topic model.
"""

from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import wandb
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from mechanistic_topic_models.topic_models.saetm_bernoulli.visualization import (
    create_doc_topic_bar_visualization,
    create_theta_visualization,
    fig_to_image,
)
from mechanistic_topic_models.utilities.utils import (
    compute_average_near_zero_thetas,
    compute_average_normalized_document_entropy,
    compute_normalized_entropy,
    compute_topic_word_diversity,
)


def train_model(
    model: "FeatureTopicModel",
    train_feature_counts: torch.Tensor,
    train_doc_lengths: torch.Tensor,
    val_feature_counts: Optional[torch.Tensor] = None,
    val_doc_lengths: Optional[torch.Tensor] = None,
    num_epochs: int = 50,
    batch_size: int = 256,
    learning_rate: float = 5e-2,
    weight_decay: float = 1e-5,
    device: str = "cuda",
    scheduler_type: Optional[str] = None,
    gradient_clip: float = 300,
    early_stopping_patience: Optional[int] = 10,
    return_best_model: bool = False,
    logger=None,
    seed: int = 42,  # Add seed parameter with default value
    track_images_every: int = 50,  # Track images every N epochs
    max_topics_to_track: Optional[
        int
    ] = 20,  # Maximum number of topics to include in visualizations
    viz_docs: Optional[
        torch.Tensor
    ] = None,  # Optional fixed set of documents for visualization
) -> Tuple[
    List[float],
    List[float],
    List[float],
    List[float],
    List[float],
    List[float],
    List[float],
    List[float],
    List[float],
    List[float],
    List[float],
    List[float],
    List[float],
    List[float],
    Optional[dict],
    int,
]:
    """
    Train the feature topic model using variational inference with validation.

    Args:
        model (FeatureTopicModel): The model to train
        train_feature_counts (torch.Tensor): Training document-feature count matrix [num_train_docs, num_features]
        train_doc_lengths (torch.Tensor): Training document lengths [num_train_docs]
        val_feature_counts (Optional[torch.Tensor], optional): Validation document-feature count matrix. Defaults to None.
        val_doc_lengths (Optional[torch.Tensor], optional): Validation document lengths. Defaults to None.
        num_epochs (int, optional): Number of training epochs. Defaults to 50.
        batch_size (int, optional): Batch size for training. Defaults to 256.
        learning_rate (float, optional): Learning rate for Adam. Defaults to 5e-2.
        weight_decay (float, optional): Weight decay for regularization. Defaults to 1e-5.
        device (str, optional): Device to train on ('cuda' or 'cpu'). Defaults to 'cuda'.
        gradient_clip (float, optional): Maximum gradient norm. Defaults to 0.5.
        early_stopping_patience (Optional[int], optional): Number of epochs to wait for improvement before stopping.
                                                          Set to None to disable early stopping. Defaults to 10.
        return_best_model (bool, optional): Whether to return the best model state. Defaults to False.

    Returns:
        Tuple[List[float], List[float], List[float], List[float], List[float], List[float], List[float], List[float], List[float], List[float], List[float], List[float], List[float], List[float], Optional[dict], int]:
            - train_losses: List of training loss values per epoch
            - train_log_likelihoods: List of training log likelihood values per epoch
            - train_kl_divergences: List of training KL divergence values per epoch
            - train_topic_diversities: List of training topic diversity values per epoch
            - train_doc_entropies: List of training document entropy values per epoch
            - train_word_diversities: List of training word diversity values per epoch
            - train_near_zero_thetas_10: List of average number of near-zero theta values (threshold: 1/(num_topics*10)) per epoch
            - train_near_zero_thetas_100: List of average number of near-zero theta values (threshold: 1/(num_topics*100)) per epoch
            - val_log_likelihoodes: List of validation loss values per epoch
            - val_log_likelihoods: List of validation log likelihood values per epoch
            - val_kl_divergences: List of validation KL divergence values per epoch
            - val_topic_diversities: List of validation topic diversity values per epoch
            - val_doc_entropies: List of validation document entropy values per epoch
            - val_word_diversities: List of validation word diversity values per epoch
            - best_model_state: State dict of the best model (if return_best_model is True)
            - epochs_used: Number of epochs actually used for training
    """
    # Move data to device
    train_feature_counts = train_feature_counts.to(device)
    train_doc_lengths = train_doc_lengths.to(device)
    model = model.to(device)

    # Move validation data to device if provided
    has_validation = val_feature_counts is not None and val_doc_lengths is not None
    if has_validation:
        val_feature_counts = val_feature_counts.to(device)
        val_doc_lengths = val_doc_lengths.to(device)

        # Reserve a fixed set of documents for visualization if not provided
        if viz_docs is None and track_images_every > 0:
            # Use a fixed seed for consistent document selection
            viz_rng = torch.Generator(device=device)
            viz_rng.manual_seed(42)  # Use a fixed seed for visualization docs

            # Select a small number of documents from validation set for visualization
            num_viz_docs = min(10, val_feature_counts.size(0))
            viz_indices = torch.randperm(
                val_feature_counts.size(0), generator=viz_rng, device=device
            )[:num_viz_docs]
            viz_docs = {
                "feature_counts": val_feature_counts[viz_indices],
                "doc_lengths": val_doc_lengths[viz_indices],
                "indices": viz_indices,
            }

    # Create DataLoader for efficient batching with fixed seed
    train_dataset = TensorDataset(train_feature_counts, train_doc_lengths)
    g = torch.Generator()
    g.manual_seed(seed)
    train_sampler = torch.utils.data.RandomSampler(train_dataset, generator=g)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=train_sampler)

    # Setup optimizer with a learning rate scheduler
    optimizer = torch.optim.Adam(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )

    # Use standard patience scheduler
    # scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    #    optimizer,
    #    mode="min",
    #    factor=0.8,
    #    patience=30,
    # )

    if scheduler_type == "cosine":
        scheduler = CosineAnnealingWarmRestarts(
            optimizer,
            T_0=2,  # Initial restart period (in epochs)
            T_mult=2,  # Multiplier for restart period after each restart
            eta_min=learning_rate / 100,  # Minimum learning rate
        )
    else:
        scheduler = None

    # Learning rate scheduler for gradual warmup
    # scheduler = torch.optim.lr_scheduler.OneCycleLR(
    #    optimizer,
    #    max_lr=learning_rate,
    #    total_steps=num_epochs * len(train_loader),
    #    pct_start=0.3,  # Warm up for 30% of training
    # )

    # Storage for tracking metrics
    train_losses: List[float] = []
    train_log_likelihoods: List[float] = []
    train_kl_divergences: List[float] = []
    train_topic_diversities: List[float] = []
    train_doc_entropies: List[float] = []
    train_word_diversities: List[float] = []
    train_near_zero_thetas_10: List[float] = []
    train_near_zero_thetas_100: List[float] = []

    val_log_likelihoodes: List[float] = []
    val_log_likelihoods: List[float] = []
    val_kl_divergences: List[float] = []
    val_topic_diversities: List[float] = []
    val_doc_entropies: List[float] = []
    val_word_diversities: List[float] = []

    # Early stopping variables
    best_val_log_likelihood = float("inf")
    patience_counter = 0
    best_model_state = None
    best_model_epoch = 0

    # Training loop
    for epoch in range(num_epochs):
        # Update scale factor if model supports it
        if hasattr(model, "update_scale_factor"):
            model.update_scale_factor(epoch)

        model.current_epoch = epoch

        # Training phase
        model.train()
        epoch_loss = 0.0
        epoch_ll = 0.0
        epoch_kl = 0.0
        epoch_entropy = 0.0
        epoch_sparsity = 0.0
        epoch_orthogonality = 0.0
        epoch_pre_clip_norm = 0.0
        epoch_post_clip_norm = 0.0
        num_batches = 0
        all_topic_proportions = []

        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
        for batch_counts, batch_lengths in progress_bar:
            # Reset gradients
            optimizer.zero_grad()

            # Forward pass
            (
                loss,
                log_likelihood,
                kl_divergence,
                theta_entropy,
                sparsity_penalty,
                orthogonality_penalty,
            ) = model(batch_counts, batch_lengths)

            # Check for NaNs
            if torch.isnan(loss).any() or torch.isinf(loss).any():
                print("NaN or Inf detected in loss - skipping batch")
                print(f"Log-likelihood: {log_likelihood.item()}, KL: {kl_divergence.item()}")
                continue  # Skip this batch

            # Backward pass
            loss.backward()

            # Calculate pre-clipping gradient norm
            pre_clip_grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), float("inf")
            )

            # Apply gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)

            # Calculate post-clipping gradient norm
            post_clip_grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), float("inf")
            )

            # Update parameters
            optimizer.step()

            # Update learning rate

            # Get topic proportions for diversity calculation
            with torch.no_grad():
                topic_proportions = model.get_topic_proportions(batch_counts, batch_lengths)
                all_topic_proportions.append(topic_proportions)

            # Track metrics
            current_loss = loss.item()
            current_ll = log_likelihood.item()
            current_kl = kl_divergence.item()
            current_entropy = theta_entropy.item()
            current_sparsity = sparsity_penalty.item()
            current_orthogonality = orthogonality_penalty.item()

            epoch_loss += current_loss
            epoch_ll += current_ll
            epoch_kl += current_kl
            epoch_entropy += current_entropy
            epoch_sparsity += current_sparsity
            epoch_orthogonality += current_orthogonality
            num_batches += 1

            # Track gradient norm metrics
            current_pre_clip_norm = pre_clip_grad_norm.item()
            current_post_clip_norm = post_clip_grad_norm.item()

            # Accumulate gradient norms for epoch average
            epoch_pre_clip_norm += current_pre_clip_norm
            epoch_post_clip_norm += current_post_clip_norm

            # Update progress bar
            progress_bar.set_postfix(
                {
                    "loss": current_loss,
                    "ll": current_ll,
                    "kl": current_kl,
                    "pre_norm": current_pre_clip_norm,
                    "post_norm": current_post_clip_norm,
                    "entropy": current_entropy,
                    "sparsity": current_sparsity,
                    "orthogonality": current_orthogonality,
                }
            )

        # Skip epoch statistics if no batches were processed
        if num_batches == 0:
            print(f"Epoch {epoch+1}/{num_epochs} skipped due to numerical instability")
            continue

        # Average metrics
        avg_loss = epoch_loss / num_batches
        avg_ll = epoch_ll / num_batches
        avg_kl = epoch_kl / num_batches
        avg_entropy = epoch_entropy / num_batches
        avg_sparsity = epoch_sparsity / num_batches
        avg_orthogonality = epoch_orthogonality / num_batches
        avg_pre_clip_norm = epoch_pre_clip_norm / num_batches
        avg_post_clip_norm = epoch_post_clip_norm / num_batches

        # Compute topic diversity and document entropy
        all_topic_proportions = torch.cat(all_topic_proportions, dim=0)
        topic_diversity = compute_normalized_entropy(all_topic_proportions)
        doc_entropy = compute_average_normalized_document_entropy(all_topic_proportions)

        # Compute word diversity based on topic-feature matrix
        with torch.no_grad():
            topic_feature_matrix = model.get_topic_feature_matrix()
            word_diversity = compute_topic_word_diversity(topic_feature_matrix)

            # Compute repeat topics metric
            repeat_topics_info = compute_repeat_topics(
                topic_feature_matrix.cpu().numpy(),
                top_k=10,  # Use top 10 words per topic
                repeat_threshold=0.7,  # 70% overlap threshold
            )
            num_non_unique_topics = repeat_topics_info["num_non_unique_topics"]

        # Compute near-zero theta metrics
        near_zero_thetas_10 = compute_average_near_zero_thetas(
            all_topic_proportions, epsilon_factor=10.0
        )
        near_zero_thetas_100 = compute_average_near_zero_thetas(
            all_topic_proportions, epsilon_factor=100.0
        )

        # Store training metrics
        train_losses.append(avg_loss)
        train_log_likelihoods.append(avg_ll)
        train_kl_divergences.append(avg_kl)
        train_topic_diversities.append(topic_diversity)
        train_doc_entropies.append(doc_entropy)
        train_word_diversities.append(word_diversity)
        train_near_zero_thetas_10.append(near_zero_thetas_10)
        train_near_zero_thetas_100.append(near_zero_thetas_100)

        # Validation phase
        if has_validation:
            # Use the same number of MC samples for evaluation as used in training
            (
                val_log_likelihood,
                val_ll,
                val_kl,
                val_diversity,
                val_doc_entropy,
                val_word_diversity,
                val_theta_entropy,
                val_topic_feature_matrix,
            ) = evaluate_model(
                model,
                val_feature_counts,
                val_doc_lengths,
                batch_size,
                device,
                num_eval_samples=model.num_mc_samples,
            )

            # Compute repeat topics metric for validation
            val_repeat_topics_info = compute_repeat_topics(
                val_topic_feature_matrix.cpu().numpy(),
                top_k=10,  # Use top 10 words per topic
                repeat_threshold=0.7,  # 70% overlap threshold
            )
            val_num_non_unique_topics = val_repeat_topics_info["num_non_unique_topics"]

            # Store validation metrics
            val_log_likelihoodes.append(val_log_likelihood)
            val_log_likelihoods.append(val_ll)
            val_kl_divergences.append(val_kl)
            val_topic_diversities.append(val_diversity)
            val_doc_entropies.append(val_doc_entropy)
            val_word_diversities.append(val_word_diversity)

            # Print progress with validation metrics
            print(
                f"Epoch {epoch+1}/{num_epochs} | Train Loss: {avg_loss:.2f} | "
                f"Train LL: {avg_ll:.2f} | Train KL: {avg_kl:.2f} | Train Diversity: {topic_diversity:.3f} | "
                f"Train Doc Entropy: {doc_entropy:.3f} | Train Word Diversity: {word_diversity:.3f} | "
                f"Train Theta Entropy: {avg_entropy:.3f} | "
                f"Val Loss: {val_log_likelihood:.2f} | Val LL: {val_ll:.2f} | Val KL: {val_kl:.2f} | "
                f"Val Diversity: {val_diversity:.3f} | Val Doc Entropy: {val_doc_entropy:.3f} | "
                f"Val Word Diversity: {val_word_diversity:.3f} | Val Theta Entropy: {val_theta_entropy:.3f}"
            )

            # Log metrics to wandb if logger is provided
            if logger is not None:
                logger.log_metrics(
                    {
                        "epoch": epoch,
                        "train/loss": avg_loss,
                        "train/log_likelihood": avg_ll,
                        "train/kl_divergence": avg_kl,
                        "train/topic_diversity": topic_diversity,
                        "train/doc_entropy": doc_entropy,
                        "train/word_diversity": word_diversity,
                        "train/theta_entropy": avg_entropy,
                        "train/beta_sparsity": avg_sparsity,
                        "train/orthogonality": avg_orthogonality,
                        "train/near_zero_thetas_10": near_zero_thetas_10,
                        "train/near_zero_thetas_100": near_zero_thetas_100,
                        "train/pre_clip_grad_norm": avg_pre_clip_norm,
                        "train/post_clip_grad_norm": avg_post_clip_norm,
                        "train/num_non_unique_topics": num_non_unique_topics,
                        "train/repeat_topic_groups": len(repeat_topics_info["groups"]),
                        "val/loss": val_log_likelihood,
                        "val/log_likelihood": val_ll,
                        "val/kl_divergence": val_kl,
                        "val/topic_diversity": val_diversity,
                        "val/doc_entropy": val_doc_entropy,
                        "val/word_diversity": val_word_diversity,
                        "val/theta_entropy": val_theta_entropy,
                        "val/num_non_unique_topics": val_num_non_unique_topics,
                        "val/repeat_topic_groups": len(val_repeat_topics_info["groups"]),
                    },
                    step=epoch,
                )

                # Track images of thetas and topics every track_images_every epochs
                if track_images_every > 0 and epoch % track_images_every == 0:
                    with torch.no_grad():
                        # Use the fixed set of documents for visualization
                        if viz_docs is not None:
                            # Get topic proportions for the fixed set of documents
                            viz_topic_proportions = model.get_topic_proportions(
                                viz_docs["feature_counts"], viz_docs["doc_lengths"]
                            )

                            # Create visualization with the fixed documents
                            theta_fig, _ = create_theta_visualization(
                                viz_topic_proportions,
                                max_docs=None,  # Use all viz docs
                                max_topics=None,  # Don't limit the number of topics
                                title=f"Document-Topic Distribution (Epoch {epoch})",
                                use_fixed_docs=True,  # Flag to indicate we're using fixed docs
                            )

                            # Log to wandb
                            logger.experiment.log(
                                {
                                    "visualizations/thetas": wandb.Image(
                                        fig_to_image(theta_fig)
                                    ),
                                    "epoch": epoch,
                                }
                            )

                            # Get topic-feature matrix
                            topic_feature_matrix = model.get_topic_feature_matrix()

                            # Create bar plot visualization for the fixed documents
                            num_viz_docs = min(3, viz_topic_proportions.size(0))
                            bar_fig, _ = create_doc_topic_bar_visualization(
                                viz_topic_proportions[
                                    :num_viz_docs
                                ],  # Only use the number of docs we want to visualize
                                num_docs=num_viz_docs,  # Show up to 3 documents
                                title=f"Document-Topic Bar Plot (Epoch {epoch})",
                                use_fixed_docs=True,  # Flag to indicate we're using fixed docs
                                doc_indices=viz_docs["indices"][
                                    :num_viz_docs
                                ],  # Pass the actual indices for labeling
                            )

                            # Log to wandb
                            logger.experiment.log(
                                {
                                    "visualizations/doc_topic_bars": wandb.Image(
                                        fig_to_image(bar_fig)
                                    ),
                                    "epoch": epoch,
                                }
                            )
                        else:
                            # Fallback to the original implementation if no fixed docs are provided
                            theta_fig, _ = create_theta_visualization(
                                all_topic_proportions,
                                max_docs=10,
                                max_topics=None,  # Don't limit the number of topics
                                title=f"Document-Topic Distribution (Epoch {epoch})",
                            )

                            # Log to wandb
                            logger.experiment.log(
                                {
                                    "visualizations/thetas": wandb.Image(
                                        fig_to_image(theta_fig)
                                    ),
                                    "epoch": epoch,
                                }
                            )

                            # Get topic-feature matrix
                            topic_feature_matrix = model.get_topic_feature_matrix()

                            # Create bar plot visualization for a few documents
                            bar_fig, _ = create_doc_topic_bar_visualization(
                                all_topic_proportions,
                                num_docs=3,  # Show 3 documents
                                title=f"Document-Topic Bar Plot (Epoch {epoch})",
                            )

                            # Log to wandb
                            logger.experiment.log(
                                {
                                    "visualizations/doc_topic_bars": wandb.Image(
                                        fig_to_image(bar_fig)
                                    ),
                                    "epoch": epoch,
                                }
                            )

            # Early stopping check
            if val_log_likelihood < best_val_log_likelihood:
                best_val_log_likelihood = val_log_likelihood
                best_model_epoch = epoch + 1
                patience_counter = 0
                # Save the best model state if requested
                if return_best_model:
                    best_model_state = {
                        k: v.cpu().clone() for k, v in model.state_dict().items()
                    }
            else:
                patience_counter += 1
                if (
                    early_stopping_patience is not None
                    and patience_counter >= early_stopping_patience
                ):
                    print(f"Early stopping triggered after {epoch+1} epochs")
                    break
        else:
            # Print progress without validation metrics
            print(
                f"Epoch {epoch+1}/{num_epochs} | Loss: {avg_loss:.2f} | "
                f"Log-likelihood: {avg_ll:.2f} | KL: {avg_kl:.2f} | "
                f"Topic Diversity: {topic_diversity:.3f} | Doc Entropy: {doc_entropy:.3f} | "
                f"Word Diversity: {word_diversity:.3f} | Theta Entropy: {avg_entropy:.3f}"
            )

            # Log metrics to wandb if logger is provided
            if logger is not None:
                logger.log_metrics(
                    {
                        "epoch": epoch,
                        "train/loss": avg_loss,
                        "train/log_likelihood": avg_ll,
                        "train/kl_divergence": avg_kl,
                        "train/topic_diversity": topic_diversity,
                        "train/doc_entropy": doc_entropy,
                        "train/word_diversity": word_diversity,
                        "train/theta_entropy": avg_entropy,
                        "train/beta_sparsity": avg_sparsity,
                        "train/orthogonality": avg_orthogonality,
                        "train/near_zero_thetas_10": near_zero_thetas_10,
                        "train/near_zero_thetas_100": near_zero_thetas_100,
                        "train/pre_clip_grad_norm": avg_pre_clip_norm,
                        "train/post_clip_grad_norm": avg_post_clip_norm,
                        "train/num_non_unique_topics": num_non_unique_topics,
                        "train/repeat_topic_groups": len(repeat_topics_info["groups"]),
                    },
                    step=epoch,
                )

                # Track images of thetas and topics every track_images_every epochs
                if track_images_every > 0 and epoch % track_images_every == 0:
                    with torch.no_grad():
                        # Use the fixed set of documents for visualization
                        if viz_docs is not None:
                            # Get topic proportions for the fixed set of documents
                            viz_topic_proportions = model.get_topic_proportions(
                                viz_docs["feature_counts"], viz_docs["doc_lengths"]
                            )

                            # Create visualization with the fixed documents
                            theta_fig, _ = create_theta_visualization(
                                viz_topic_proportions,
                                max_docs=None,  # Use all viz docs
                                max_topics=None,  # Don't limit the number of topics
                                title=f"Document-Topic Distribution (Epoch {epoch})",
                                use_fixed_docs=True,  # Flag to indicate we're using fixed docs
                            )

                            # Log to wandb
                            logger.experiment.log(
                                {
                                    "visualizations/thetas": wandb.Image(
                                        fig_to_image(theta_fig)
                                    ),
                                    "epoch": epoch,
                                }
                            )

                            # Get topic-feature matrix
                            topic_feature_matrix = model.get_topic_feature_matrix()

                            # Create bar plot visualization for the fixed documents
                            num_viz_docs = min(3, viz_topic_proportions.size(0))
                            bar_fig, _ = create_doc_topic_bar_visualization(
                                viz_topic_proportions[
                                    :num_viz_docs
                                ],  # Only use the number of docs we want to visualize
                                num_docs=num_viz_docs,  # Show up to 3 documents
                                title=f"Document-Topic Bar Plot (Epoch {epoch})",
                                use_fixed_docs=True,  # Flag to indicate we're using fixed docs
                                doc_indices=viz_docs["indices"][
                                    :num_viz_docs
                                ],  # Pass the actual indices for labeling
                            )

                            # Log to wandb
                            logger.experiment.log(
                                {
                                    "visualizations/doc_topic_bars": wandb.Image(
                                        fig_to_image(bar_fig)
                                    ),
                                    "epoch": epoch,
                                }
                            )
                        else:
                            # Fallback to the original implementation if no fixed docs are provided
                            theta_fig, _ = create_theta_visualization(
                                all_topic_proportions,
                                max_topics=None,  # Don't limit the number of topics
                                title=f"Document-Topic Distribution (Epoch {epoch})",
                            )

                            # Log to wandb
                            logger.experiment.log(
                                {
                                    "visualizations/thetas": wandb.Image(
                                        fig_to_image(theta_fig)
                                    ),
                                    "epoch": epoch,
                                }
                            )

                            # Get topic-feature matrix
                            topic_feature_matrix = model.get_topic_feature_matrix()

                            # Create bar plot visualization for a few documents
                            bar_fig, _ = create_doc_topic_bar_visualization(
                                all_topic_proportions,
                                num_docs=3,  # Show 3 documents
                                title=f"Document-Topic Bar Plot (Epoch {epoch})",
                            )

                            # Log to wandb
                            logger.experiment.log(
                                {
                                    "visualizations/doc_topic_bars": wandb.Image(
                                        fig_to_image(bar_fig)
                                    ),
                                    "epoch": epoch,
                                }
                            )

        if scheduler is not None:
            scheduler.step()

    # If we didn't save a best model state but return_best_model is True, save the final state
    if return_best_model and best_model_state is None:
        best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    return (
        train_losses,
        train_log_likelihoods,
        train_kl_divergences,
        train_topic_diversities,
        train_doc_entropies,
        train_word_diversities,
        train_near_zero_thetas_10,
        train_near_zero_thetas_100,
        val_log_likelihoodes,
        val_log_likelihoods,
        val_kl_divergences,
        val_topic_diversities,
        val_doc_entropies,
        val_word_diversities,
        best_model_state,
        best_model_epoch,
    )


def evaluate_model(
    model: "FeatureTopicModel",
    feature_counts: torch.Tensor,
    doc_lengths: torch.Tensor,
    batch_size: int = 256,
    device: str = "cuda",
    num_eval_samples: int = 0,
) -> Tuple[float, float, float, float, float, float, float, torch.Tensor]:
    """
    Evaluate the model on a dataset.

    Args:
        model (FeatureTopicModel): The model to evaluate
        feature_counts (torch.Tensor): Document-feature count matrix [num_docs, num_features]
        doc_lengths (torch.Tensor): Document lengths [num_docs]
        batch_size (int, optional): Batch size for evaluation. Defaults to 256.
        device (str, optional): Device to evaluate on ('cuda' or 'cpu'). Defaults to 'cuda'.
        num_eval_samples (int, optional): Number of Monte Carlo samples to use for evaluation. Defaults to 0.

    Returns:
        Tuple[float, float, float, float, float, float]:
            - loss: Average loss (negative ELBO)
            - log_likelihood: Average log likelihood
            - kl_divergence: Average KL divergence
            - topic_diversity: Normalized entropy of topic assignments
            - doc_entropy: Average normalized entropy of individual document topic distributions
            - word_diversity: Percentage of unique words in the top 25 words of all topics
    """
    # Move data to device
    feature_counts = feature_counts.to(device)
    doc_lengths = doc_lengths.to(device)
    model = model.to(device)

    # Create DataLoader for efficient batching with sequential sampler (no randomness needed for evaluation)
    dataset = TensorDataset(feature_counts, doc_lengths)
    val_sampler = torch.utils.data.SequentialSampler(dataset)
    data_loader = DataLoader(dataset, batch_size=batch_size, sampler=val_sampler)

    # Storage for metrics
    total_loss = 0.0
    total_ll = 0.0
    total_kl = 0.0
    total_entropy = 0.0
    all_topic_proportions = []

    # Evaluation loop
    model.eval()
    with torch.no_grad():
        for batch_counts, batch_lengths in data_loader:
            # Forward pass
            (
                loss,
                log_likelihood,
                kl_divergence,
                theta_entropy,
                sparsity_penalty,
                orthogonality_penalty,
            ) = model(batch_counts, batch_lengths)

            # Get topic proportions (use MC samples if specified)
            topic_proportions = model.get_topic_proportions(
                batch_counts, batch_lengths, num_samples=num_eval_samples
            )
            all_topic_proportions.append(topic_proportions)

            # Track metrics
            total_loss += loss.item() * batch_counts.size(0)
            total_ll += log_likelihood.item() * batch_counts.size(0)
            total_kl += kl_divergence.item() * batch_counts.size(0)
            total_entropy += theta_entropy.item() * batch_counts.size(0)

    # Compute average metrics
    num_docs = feature_counts.size(0)
    avg_loss = total_loss / num_docs
    avg_ll = total_ll / num_docs
    avg_kl = total_kl / num_docs
    avg_entropy = total_entropy / num_docs

    # Compute topic diversity and document entropy
    all_topic_proportions = torch.cat(all_topic_proportions, dim=0)
    topic_diversity = compute_normalized_entropy(all_topic_proportions)
    doc_entropy = compute_average_normalized_document_entropy(all_topic_proportions)

    # Compute word diversity based on topic-feature matrix
    with torch.no_grad():
        topic_feature_matrix = model.get_topic_feature_matrix()
        word_diversity = compute_topic_word_diversity(topic_feature_matrix)

    return (
        avg_loss,
        avg_ll,
        avg_kl,
        topic_diversity,
        doc_entropy,
        word_diversity,
        avg_entropy,
        topic_feature_matrix,
    )


class PositiveConstrainedBatchNorm1d(nn.Module):
    def __init__(
        self,
        num_features,
        eps=1e-5,
        momentum=0.1,
        track_running_stats=True,
        constraint_type="exp",
        use_bias=True,
        use_scaling=True,
        use_centering=True,
        use_standardization=True,
    ):
        """
        BatchNorm1d with gamma constrained to be positive and options to disable components

        Args:
            num_features: number of features
            eps: small constant for numerical stability
            momentum: momentum for running stats
            track_running_stats: if True, track running mean and variance
            constraint_type: method to constrain gamma ('exp', 'softplus', or 'abs')
            use_bias: if True, apply bias (beta) parameter
            use_scaling: if True, apply scaling (gamma) parameter
            use_centering: if True, center inputs by subtracting mean
            use_standardization: if True, standardize inputs by dividing by std
        """
        super(PositiveConstrainedBatchNorm1d, self).__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.track_running_stats = track_running_stats
        self.constraint_type = constraint_type
        self.use_bias = use_bias
        self.use_scaling = use_scaling
        self.use_centering = use_centering
        self.use_standardization = use_standardization

        # Initialize raw_gamma which will be transformed to ensure positivity
        if self.use_scaling:
            self.raw_gamma = nn.Parameter(torch.ones(num_features))
        else:
            self.register_parameter("raw_gamma", None)

        if self.use_bias:
            self.beta = nn.Parameter(torch.zeros(num_features))
        else:
            self.register_parameter("beta", None)

        if self.track_running_stats:
            self.register_buffer("running_mean", torch.zeros(num_features))
            self.register_buffer("running_var", torch.ones(num_features))
            self.register_buffer("num_batches_tracked", torch.tensor(0, dtype=torch.long))
        else:
            self.register_buffer("running_mean", None)
            self.register_buffer("running_var", None)
            self.register_buffer("num_batches_tracked", None)

        self.reset_parameters()

    def reset_parameters(self):
        if self.track_running_stats:
            self.running_mean.zero_()
            self.running_var.fill_(1)
            self.num_batches_tracked.zero_()

        if self.use_scaling and self.raw_gamma is not None:
            nn.init.ones_(self.raw_gamma)
        if self.use_bias and self.beta is not None:
            nn.init.zeros_(self.beta)

    @property
    def gamma(self):
        """Get positive gamma based on the constraint type"""
        if not self.use_scaling or self.raw_gamma is None:
            return torch.ones(self.num_features, device=self.running_mean.device)

        if self.constraint_type == "exp":
            return torch.exp(self.raw_gamma)
        elif self.constraint_type == "softplus":
            return F.softplus(self.raw_gamma)
        elif self.constraint_type == "abs":
            return torch.abs(self.raw_gamma)
        else:
            raise ValueError(f"Unknown constraint type: {self.constraint_type}")

    def forward(self, x):
        # Ensure input is 2D [batch_size, features]
        if x.dim() != 2:
            raise ValueError(f"expected 2D input (got {x.dim()}D input)")

        # Set up exponential average factor
        if self.training and self.track_running_stats:
            self.num_batches_tracked += 1
            if self.momentum is None:
                exponential_average_factor = 1.0 / float(self.num_batches_tracked)
            else:
                exponential_average_factor = self.momentum
        else:
            exponential_average_factor = 0.0

        # Compute batch statistics during training
        if self.training:
            mean = x.mean(0) if self.use_centering else torch.zeros_like(x[0])
            var = (
                x.var(0, unbiased=False) if self.use_standardization else torch.ones_like(x[0])
            )

            # Update running stats
            if self.track_running_stats:
                self.running_mean = (
                    1 - exponential_average_factor
                ) * self.running_mean + exponential_average_factor * mean
                self.running_var = (
                    1 - exponential_average_factor
                ) * self.running_var + exponential_average_factor * var
        else:
            # Use running statistics during evaluation
            mean = (
                self.running_mean
                if self.use_centering
                else torch.zeros_like(self.running_mean)
            )
            var = (
                self.running_var
                if self.use_standardization
                else torch.ones_like(self.running_var)
            )

        # Apply normalization based on options
        if self.use_centering:
            x = x - mean[None, :]

        if self.use_standardization:
            x = x / torch.sqrt(var[None, :] + self.eps)

        # Scale and shift with constrained positive gamma if options enabled
        if self.use_scaling:
            x = x * self.gamma[None, :]

        if self.use_bias and self.beta is not None:
            x = x + self.beta[None, :]

        return x

    def extra_repr(self):
        return (
            f"{self.num_features}, eps={self.eps}, momentum={self.momentum}, "
            f"track_running_stats={self.track_running_stats}, "
            f"constraint_type={self.constraint_type}, use_bias={self.use_bias}, "
            f"use_scaling={self.use_scaling}, use_centering={self.use_centering}, "
            f"use_standardization={self.use_standardization}"
        )


def compute_repeat_topics(
    topic_word_matrix: np.ndarray, top_k: int = 10, repeat_threshold: float = 0.7
) -> Dict:
    """
    Identify repeated topics in a topic model using a vectorized approach.

    This function identifies groups of topics that have significant overlap in their top words,
    which indicates they may be representing the same underlying concept.

    Args:
        topic_word_matrix: Matrix of shape [n_topics, vocab_size] with topic-word weights
        top_k: Number of top words to consider for each topic
        repeat_threshold: Threshold for determining when topics are repeats (0.0-1.0)

    Returns:
        dict: Dictionary containing:
            - 'groups': List of groups of repeated topics
            - 'group_sizes': List of sizes for each group
            - 'num_non_unique_topics': Total number of non-unique topics
            - 'total_topics': Total number of topics analyzed
    """
    # Get top indices for each topic using vectorized operations
    # This returns indices sorted from smallest to largest, so we take the last top_k
    top_indices = np.argsort(topic_word_matrix, axis=1)[:, -top_k:]

    # Convert to sets for efficient intersection operations
    num_topics = topic_word_matrix.shape[0]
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


def logmm(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """
    Computes log(exp(A) @ exp(B)) in a numerically stable way. Not the best possible way but decent
    """

    A_row_max = A.max(dim=1, keepdim=True)[0]
    B_col_max = B.max(dim=0, keepdim=True)[0]

    A_stable = A - A_row_max
    B_stable = B - B_col_max

    C = torch.log(torch.exp(A_stable) @ torch.exp(B_stable))
    C += A_row_max + B_col_max

    return C
