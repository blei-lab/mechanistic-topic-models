"""
Simple logging utilities for MFASTopic.

This module provides a minimal, centralized logging configuration for the MFASTopic model.
"""

import logging
import sys
from typing import Optional


def get_logger(name: str, level: Optional[str] = None) -> logging.Logger:
    """
    Get a logger with the specified name and level.

    Args:
        name (str): Name for the logger
        level (Optional[str]): Logging level ('DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL')
                              If None, uses the root logger's level.

    Returns:
        logging.Logger: Configured logger
    """
    logger = logging.getLogger(name)

    # Set level if provided
    if level is not None:
        set_level(logger, level)

    # Add handler if the logger doesn't have any
    if not logger.handlers and not logger.parent.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger


def set_level(logger: logging.Logger, level: str) -> None:
    """
    Set the logging level for a logger.

    Args:
        logger (logging.Logger): Logger to configure
        level (str): Logging level ('DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL')
    """
    level_map = {
        "DEBUG": logging.DEBUG,
        "INFO": logging.INFO,
        "WARNING": logging.WARNING,
        "ERROR": logging.ERROR,
        "CRITICAL": logging.CRITICAL,
    }

    if level in level_map:
        logger.setLevel(level_map[level])


def log_sinkhorn_metrics(
    M, K, u, v, a, b, transp, error, prefix="", enabled=True, training_step=None
):
    """
    Log comprehensive Sinkhorn metrics to wandb if enabled.

    This function computes and logs various metrics about the Sinkhorn algorithm's
    performance and the properties of the distance matrices, kernel matrices,
    and transport plans. These metrics help diagnose convergence issues.

    Args:
        M (torch.Tensor): Distance matrix. Shape: (n, m)
        K (torch.Tensor): Kernel matrix (exp(-alpha * M)). Shape: (n, m)
        u (torch.Tensor): Left scaling vector. Shape: (n, 1)
        v (torch.Tensor): Right scaling vector. Shape: (m, 1)
        a (torch.Tensor): Source marginal distribution. Shape: (n, 1)
        b (torch.Tensor): Target marginal distribution. Shape: (m, 1)
        transp (torch.Tensor): Transport plan matrix. Shape: (n, m)
        error (float): Final convergence error
        prefix (str): Prefix for metric names (e.g., "DT/" or "TW/")
        enabled (bool): Whether to actually log the metrics
        training_step (int, optional): Current training step for wandb logging.
                                      If None, wandb will auto-increment steps.
    """
    if not enabled:
        return

    try:
        import torch
        import wandb

        metrics = {}

        # Distance matrix properties
        metrics[f"{prefix}distance/mean"] = M.mean().item()
        metrics[f"{prefix}distance/std"] = M.std().item()
        metrics[f"{prefix}distance/min"] = M.min().item()
        metrics[f"{prefix}distance/max"] = M.max().item()

        # Compute condition number (ratio of max to min eigenvalue)
        try:
            # Use SVD for numerical stability
            U, S, V = torch.svd(M)
            condition_number = (S.max() / (S.min() + 1e-12)).item()
            metrics[f"{prefix}distance/condition_number"] = condition_number
        except:  # noqa: E722
            pass  # noqa: E722

        # Distance matrix sparsity (fraction of very small distances)
        sparsity = (M < 1e-6).float().mean().item()
        metrics[f"{prefix}distance/sparsity"] = sparsity

        # Kernel matrix properties
        metrics[f"{prefix}kernel/mean"] = K.mean().item()
        metrics[f"{prefix}kernel/std"] = K.std().item()
        metrics[f"{prefix}kernel/min"] = K.min().item()
        metrics[f"{prefix}kernel/max"] = K.max().item()

        # Kernel matrix entropy (measure of how spread out the kernel is)
        K_safe = K + 1e-12  # Add small epsilon to avoid log(0)
        kernel_entropy = -(K_safe * K_safe.log()).sum().item()
        metrics[f"{prefix}kernel/entropy"] = kernel_entropy

        # Effective rank of kernel matrix (number of significant singular values)
        try:
            _, S_k, _ = torch.svd(K)
            # Normalize singular values
            S_k_norm = S_k / S_k.sum()
            # Compute effective rank using entropy
            effective_rank = torch.exp(-(S_k_norm * S_k_norm.log()).sum()).item()
            metrics[f"{prefix}kernel/effective_rank"] = effective_rank
        except:  # noqa: E722
            pass  # noqa: E722

        # Marginal distribution properties
        metrics[f"{prefix}marginals/source_entropy"] = -(a * a.log()).sum().item()
        metrics[f"{prefix}marginals/target_entropy"] = -(b * b.log()).sum().item()

        # Measure how uniform the marginals are (closer to 1 = more uniform)
        source_uniformity = torch.exp(-(a * a.log()).sum()).item() / a.shape[0]
        target_uniformity = torch.exp(-(b * b.log()).sum()).item() / b.shape[0]
        metrics[f"{prefix}marginals/source_uniformity"] = source_uniformity
        metrics[f"{prefix}marginals/target_uniformity"] = target_uniformity

        # Convergence metrics
        metrics[f"{prefix}sinkhorn/convergence_error"] = error

        # Transport plan properties
        transp_safe = transp + 1e-12
        transport_entropy = -(transp_safe * transp_safe.log()).sum().item()
        metrics[f"{prefix}transport/entropy"] = transport_entropy

        # Transport plan sparsity (fraction of very small values)
        transport_sparsity = (transp < 1e-6).float().mean().item()
        metrics[f"{prefix}transport/sparsity"] = transport_sparsity

        # Transport plan statistics
        metrics[f"{prefix}transport/mean"] = transp.mean().item()
        metrics[f"{prefix}transport/std"] = transp.std().item()
        metrics[f"{prefix}transport/max"] = transp.max().item()

        # Numerical stability indicators
        metrics[f"{prefix}numerical/u_vector_norm"] = u.norm().item()
        metrics[f"{prefix}numerical/v_vector_norm"] = v.norm().item()
        metrics[f"{prefix}numerical/u_vector_max"] = u.max().item()
        metrics[f"{prefix}numerical/v_vector_max"] = v.max().item()
        metrics[f"{prefix}numerical/u_vector_min"] = u.min().item()
        metrics[f"{prefix}numerical/v_vector_min"] = v.min().item()

        # Log the min and max and number of dead entries in marginals (less than 100 times less than uniform)
        metrics[f"{prefix}marginals/a_min"] = a.min().item()
        metrics[f"{prefix}marginals/a_max"] = a.max().item()
        metrics[f"{prefix}marginals/b_min"] = b.min().item()
        metrics[f"{prefix}marginals/b_max"] = b.max().item()
        metrics[f"{prefix}marginals/a_dead_entries"] = (
            (a < a.shape[0] * 1e-2).sum().item()
        )  # Less than 1% of max
        metrics[f"{prefix}marginals/b_dead_entries"] = (
            (b < b.shape[0] * 1e-2).sum().item()
        )  # Less than 1% of max
        # Log the number of dead entries in transport plan (less than 100 times less than uniform)

        # Regularization effect indicators
        # The ratio of transport plan entropy to kernel entropy indicates regularization strength
        if kernel_entropy > 0:
            regularization_ratio = transport_entropy / kernel_entropy
            metrics[f"{prefix}regularization/entropy_ratio"] = regularization_ratio

        # Log all metrics to wandb with proper step alignment
        if training_step is not None:
            wandb.log(metrics, step=training_step)
        else:
            wandb.log(metrics)

    except Exception as e:
        # If wandb is not available or there's an error, fail silently
        logger = get_logger("MFASTopic.sinkhorn_metrics", "WARNING")
        logger.warning(f"Failed to log Sinkhorn metrics: {e}")
