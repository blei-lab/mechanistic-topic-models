"""
Training utilities for MFASTopic model.

This module contains functions for training the MFASTopic model.
"""

import torch
import wandb
from torch.utils.data import DataLoader
from tqdm import tqdm

from mechanistic_topic_models.topic_models.m_fastopic._utils import FastopicDataset
from mechanistic_topic_models.topic_models.m_fastopic.logging_utils import get_logger

# Set up logger
logger = get_logger("MFASTopic.train", "WARNING")


def make_optimizer(model, learning_rate: float) -> torch.optim.Optimizer:
    """
    Create an optimizer for training the model.

    Args:
        model: The model to optimize
        learning_rate (float): Learning rate for the optimizer

    Returns:
        torch.optim.Optimizer: Adam optimizer for the model parameters
    """
    args_dict = {
        "params": model.parameters(),
        "lr": learning_rate,
    }

    optimizer = torch.optim.Adam(**args_dict)
    return optimizer


def train_model(
    model,
    feature_counts: torch.Tensor,
    doc_embeddings: torch.Tensor,
    num_steps: int = 10000,
    batch_size: int = 64,
    learning_rate: float = 0.002,
    device: str = "cuda",
    use_wandb: bool = False,
    log_interval: int = 10,
    verbose: bool = False,
    log_sinkhorn_metrics: bool = False,
):
    """
    Train the MFASTopic model.

    Args:
        model: The MFASTopic model to train
        feature_counts (torch.Tensor): Document-feature count matrix
        doc_embeddings (torch.Tensor): Document embeddings
        num_steps (int): Number of training steps
        batch_size (int): Batch size for training
        learning_rate (float): Learning rate for optimization
        device (str): Device to run the model on ('cpu' or 'cuda')
        use_wandb (bool): Whether to use Weights & Biases for logging
        log_interval (int): Interval for logging during training
        verbose (bool): Whether to show progress and log detailed information

    Returns:
        tuple: Tuple containing (beta, train_theta)
    """
    # Set logger level
    from mechanistic_topic_models.topic_models.m_fastopic.logging_utils import set_level

    if verbose:
        set_level(logger, "DEBUG")
    else:
        set_level(logger, "WARNING")

    # Initialize model parameters
    vocab_size = feature_counts.shape[1]
    embed_dim = doc_embeddings.shape[1]
    logger.debug(f"Initializing model with vocab_size={vocab_size}, embed_dim={embed_dim}")
    model.init(vocab_size, embed_dim, log_sinkhorn_metrics=log_sinkhorn_metrics and use_wandb)
    model = model.to(device)

    # Create optimizer
    optimizer = make_optimizer(model, learning_rate)
    logger.debug(f"Created optimizer with learning_rate={learning_rate}")

    # Keep data on CPU and only move to device during training
    dataset = FastopicDataset(feature_counts, doc_embeddings)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    logger.info(f"Created dataset with {len(dataset)} samples and batch_size={batch_size}")

    # Start training
    logger.info(f"Starting training for {num_steps} steps")
    model.train()

    # Initialize step counter and create progress bar
    step = 0
    pbar = tqdm(total=num_steps, desc="Training MFASTopic")

    # Continue training until we reach the desired number of steps
    while step < num_steps:
        # Iterate through batches
        for batch_idx, (batch_features, batch_embeddings) in enumerate(dataloader):
            if step >= num_steps:
                break

            # Move batch data to device for computation
            batch_features = batch_features.to(device)
            batch_embeddings = batch_embeddings.to(device)

            # Forward pass
            result_dict = model(batch_features, batch_embeddings, training_step=step)
            batch_loss = result_dict["loss"]

            # Backward pass and optimization
            optimizer.zero_grad()
            batch_loss.backward()
            optimizer.step()

            # Log to wandb at every step if enabled
            if use_wandb:
                # Log all values from result_dict
                log_dict = {key: value.item() for key, value in result_dict.items()}
                wandb.log(log_dict, step=step)

            # Log to console at intervals
            if step % log_interval == 0:
                output_log = f"Step: {step:05d}"
                for key, value in result_dict.items():
                    if not key.startswith(
                        "time_"
                    ):  # Only include loss values in console output
                        output_log += f" {key}: {value.item():.3f}"
                logger.info(output_log)

            # Update progress bar
            pbar.update(1)
            step += 1

    # Close progress bar
    pbar.close()

    # Get model outputs
    logger.info("Training complete, extracting model outputs")
    beta = model.get_beta().detach().cpu()

    # Get document-topic distributions
    logger.info("Computing document-topic distributions")
    with torch.no_grad():
        model.eval()

        # Process document embeddings in batches to avoid memory issues
        all_thetas = []
        for i in range(0, len(doc_embeddings), batch_size):
            batch_embeddings = doc_embeddings[i : i + batch_size].to(device)
            batch_theta = model.get_theta(batch_embeddings, batch_embeddings)
            all_thetas.append(batch_theta.detach().cpu())

        train_theta = torch.cat(all_thetas, dim=0).numpy()

    logger.info(
        f"Model outputs extracted: beta shape={beta.shape}, train_theta shape={train_theta.shape}"
    )
    return beta, train_theta
