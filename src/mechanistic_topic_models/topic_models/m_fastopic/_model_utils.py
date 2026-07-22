import torch
from torch import Tensor


def pairwise_euclidean_distance(x: Tensor, y: Tensor) -> Tensor:
    """
    Compute pairwise squared Euclidean distance between two sets of vectors.

    Uses the formula ||x_i - y_j||^2 = ||x_i||^2 + ||y_j||^2 - 2 * <x_i, y_j>
    to efficiently compute distances without explicit vector subtraction.

    Args:
        x (Tensor): First tensor of shape (n, d) where n is number of vectors
        y (Tensor): Second tensor of shape (m, d) where d is vector dimension

    Returns:
        Tensor: Pairwise distance matrix of shape (n, m)
    """
    cost = (
        torch.sum(x**2, axis=1, keepdim=True)
        + torch.sum(y**2, dim=1)
        - 2 * torch.matmul(x, y.t())
    )
    return cost
