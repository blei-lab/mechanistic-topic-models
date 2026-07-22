"""
Probabilistic model for the SAETMBernoulli topic model.

This file contains the core model components for the SAETMBernoulli topic model,
which uses a product of Bernoulli distributions to model feature occurrences.
"""

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

EFFECTIVE_NUM_OBS = 1000.0


def logmm_highprec(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    # Convert to higher precision for the computation
    A_double = A  # .to(torch.float64)
    B_double = B  # .to(torch.float64)

    A_row_max = A_double.max(dim=1, keepdim=True)[0]
    B_col_max = B_double.max(dim=0, keepdim=True)[0]

    A_stable = A_double - A_row_max
    B_stable = B_double - B_col_max

    C_double = torch.log(torch.exp(A_stable) @ torch.exp(B_stable))
    C_double += A_row_max + B_col_max

    # Convert back to original precision
    return C_double  # .to(A.dtype)


def orthogonality_regularizer(beta_matrix, lambda_reg=0.1, margin=0.0):
    """
    Efficient orthogonality regularization for topic model in PyTorch with margin.

    Args:
        beta_matrix: Tensor of shape [n_topics, vocab_size] containing topic vectors
        lambda_reg: Regularization strength
        margin: Similarity margin below which no penalty is applied

    Returns:
        Scalar tensor containing the regularization loss
    """
    # Normalize each topic vector to unit length (L2 norm)
    beta_normalized = F.normalize(beta_matrix, p=2, dim=1)

    # Compute all pairwise similarities in one batch operation
    # This gives us a [n_topics, n_topics] matrix of cosine similarities
    similarity_matrix = torch.mm(beta_normalized, beta_normalized.transpose(0, 1))

    # Zero out diagonal elements (self-similarity)
    identity_mask = torch.eye(similarity_matrix.shape[0], device=similarity_matrix.device)
    similarity_matrix = similarity_matrix * (1 - identity_mask)

    # Apply margin: only penalize similarities above the margin
    # max(cosine_similarity - margin, 0)
    margin_matrix = torch.clamp(similarity_matrix - margin, min=0.0)

    # Sum all pairwise similarities and multiply by lambda
    penalty = torch.sum(margin_matrix) * lambda_reg

    return penalty


class NormalizedMeanEncoder(nn.Module):
    """
    Module that normalizes a mean vector to the unit sphere and applies a scaling factor.

    This module takes a mean vector, normalizes it to have unit length, and then
    scales it by a temperature parameter. The temperature parameter controls the
    concentration of the resulting distribution.

    Args:
        num_topics (int): Number of topics (dimensionality of the mean vector)
        min_annealing_scale (float, optional): Minimum value for the annealing scale. Defaults to 0.1.
        max_annealing_scale (float, optional): Maximum value for the annealing scale. Defaults to 5.0.
        scale_annealing_epochs (int, optional): Number of epochs to perform annealing. Defaults to 100.
    """

    def __init__(
        self,
        num_topics: int,
        min_annealing_scale: float = 0.1,
        max_annealing_scale: float = 5.0,
        scale_annealing_epochs: int = 100,
    ):
        super().__init__()
        # Register scale as a buffer (non-learnable parameter)
        self.register_buffer("scale", torch.tensor(min_annealing_scale))
        self.min_annealing_scale = min_annealing_scale
        self.max_annealing_scale = max_annealing_scale
        self.scale_annealing_epochs = scale_annealing_epochs
        self.current_epoch = 0

    def update_scale_factor(self, epoch: int) -> None:
        """
        Update the scale parameter based on the current epoch.

        This method implements linear annealing of the scale parameter from
        min_annealing_scale to max_annealing_scale over scale_annealing_epochs.
        After scale_annealing_epochs, the scale parameter remains at max_annealing_scale.

        Args:
            epoch (int): Current epoch
        """
        # If we've passed the annealing period, use the max scale
        if epoch >= self.scale_annealing_epochs:
            current_scale = self.max_annealing_scale
        else:
            # Linear annealing from min_scale to max_scale
            progress = epoch / self.scale_annealing_epochs
            current_scale = self.min_annealing_scale + progress * (
                self.max_annealing_scale - self.min_annealing_scale
            )

        # Update the scale parameter
        self.scale.fill_(current_scale)

    def forward(self, mean: torch.Tensor) -> torch.Tensor:
        """
        Normalize the mean vector to the unit sphere and apply scaling.

        Args:
            mean (torch.Tensor): Mean vector [batch_size, num_topics]

        Returns:
            torch.Tensor: Normalized and scaled mean vector [batch_size, num_topics]
        """
        # Calculate the norm of each mean vector (along topic dimension)
        norm = torch.norm(mean, p=2, dim=1, keepdim=True)

        # Normalize to unit sphere (avoid division by zero)
        normalized_mean = mean / (norm + 1e-10)

        # Apply scaling factor (controlled by annealing)
        scaled_mean = normalized_mean * self.scale

        return scaled_mean


def weighted_binary_cross_entropy(log_probs, counts, lengths):
    """
    Computes a weighted binary cross-entropy for each document-feature pair.

    The function computes:
    c_{d,f} * log(p_{d,f}) + (l_f - c_{d,f}) * log(1 - p_{d,f})

    where p_{d,f} is the probability of feature f being active in document d.

    Args:
        log_probs (torch.Tensor): Matrix of shape [documents, features] containing log probabilities
        counts (torch.Tensor): Matrix of shape [documents, features] containing counts
        lengths (torch.Tensor): Matrix of shape [documents] containing document lengths

    Returns:
        torch.Tensor: Matrix of shape [documents, features] with the computed values

    Note:
        This implementation ensures numerical stability by working directly in log space.
    """
    # Input validation
    assert log_probs.shape == counts.shape, "log_probs and counts must have the same shape"
    assert (
        lengths.shape[0] == log_probs.shape[0]
    ), "lengths dimension must match documents dimension"

    # Expand lengths to match the shape of log_probs for broadcasting
    # [documents] -> [documents, 1] -> [documents, features]
    lengths_expanded = lengths.unsqueeze(1).expand_as(log_probs)

    # Compute log(1-p) from log(p) using a numerically stable
    # implementation of log(1-exp(x)), valid for x <= 0.
    log_one_minus_probs = torch.where(
        log_probs < -math.log(2.0),
        torch.log1p(-torch.exp(log_probs)),
        torch.log(-torch.expm1(log_probs)),
    )

    # Compute the weighted sum
    # c_{d,f} * log(p_{d,f}) + (l_f - c_{d,f}) * log(1 - p_{d,f})
    result = counts * log_probs + (lengths_expanded - counts) * log_one_minus_probs

    return result


class FeatureTopicEncoder(nn.Module):
    """
    Encoder network mapping document feature counts to topic distribution parameters.

    This network implements the neural variational inference component that maps from
    observed feature counts to parameters of a distribution over topic proportions.
    The distribution type depends on the prior_method:
    - "normal": Logistic-normal distribution (default)
    - "dirichlet": Dirichlet distribution

    Args:
        num_features (int): Number of features in the vocabulary
        num_topics (int): Number of topics to model
        hidden_dim (int, optional): Dimension of hidden layers. Defaults to 100.
        dropout (float, optional): Dropout rate for regularization. Defaults to 0.2.
        prior_method (str, optional): Method for prior and variational family.
                                     Options: "normal", "dirichlet". Defaults to "normal".
        use_mean_normalization (bool, optional): Whether to normalize the mean to the unit sphere. Defaults to False.
        min_annealing_scale (float, optional): Minimum value for the annealing scale. Defaults to 0.1.
        max_annealing_scale (float, optional): Maximum value for the annealing scale. Defaults to 5.0.
        scale_annealing_epochs (int, optional): Number of epochs to perform annealing. Defaults to 100.
        use_dirichlet_hyper_prior (bool, optional): Whether to use an improper hyper-prior for Dirichlet alpha. Defaults to False.
    """

    def __init__(
        self,
        num_features: int,
        num_topics: int,
        hidden_dim: int = 100,
        dropout: float = 0.2,
        prior_method: str = "normal",
        use_mean_normalization: bool = False,
        min_annealing_scale: float = 0.1,
        max_annealing_scale: float = 5.0,
        scale_annealing_epochs: int = 100,
        use_dvae_bn: bool = False,
        use_dirichlet_hyper_prior: bool = False,
    ):
        super().__init__()
        self.num_topics = num_topics
        self.prior_method = prior_method
        self.use_mean_normalization = use_mean_normalization

        self.use_dirichlet_hyper_prior = use_dirichlet_hyper_prior

        # Set Dirichlet concentration parameter to 1/num_topics
        self.dirichlet_concentration = 1.0 / num_topics

        # If using hyper-prior for Dirichlet, create learnable alpha parameters
        if prior_method == "dirichlet" and use_dirichlet_hyper_prior:
            # Initialize with 1/num_topics and make it learnable
            self.alpha_params = nn.Parameter(
                torch.ones(num_topics) * self.dirichlet_concentration
            )

        # Shared feature processing layers
        self.bn_init = nn.BatchNorm1d(num_features, affine=True)

        # Layers with softplus activation for mean parameters
        self.fc1_mean = nn.Linear(num_features, hidden_dim)
        self.fc2_mean = nn.Linear(hidden_dim, hidden_dim)
        self.mean_layer = nn.Linear(hidden_dim, num_topics)

        if use_dvae_bn:
            self.bn_mean = nn.BatchNorm1d(num_topics, eps=0.001, momentum=0.001, affine=True)
            self.bn_mean.weight.data.fill_(1.0)
            self.bn_mean.weight.requires_grad = False
        else:
            self.bn_mean = nn.BatchNorm1d(num_topics, affine=True)

        # Mean normalization module (optional)
        if use_mean_normalization:
            self.mean_normalizer = NormalizedMeanEncoder(
                num_topics, min_annealing_scale, max_annealing_scale, scale_annealing_epochs
            )

        # Layers for variance/concentration parameters
        self.fc1_param2 = nn.Linear(num_features, hidden_dim)
        self.fc2_param2 = nn.Linear(hidden_dim, hidden_dim)
        self.param2_layer = nn.Linear(hidden_dim, num_topics)

        if use_dvae_bn:
            self.bn_param2 = nn.BatchNorm1d(num_topics, eps=0.001, momentum=0.001, affine=True)
            self.bn_param2.weight.data.fill_(1.0)
            self.bn_param2.weight.requires_grad = False
        else:
            self.bn_param2 = nn.BatchNorm1d(num_topics, affine=True)

        # Dropout for regularization
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, feature_counts: torch.Tensor, doc_lengths: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass of the encoder network.

        Args:
            feature_counts (torch.Tensor): Document-feature count matrix [batch_size, num_features]
            doc_lengths (torch.Tensor): Document lengths [batch_size]

        Returns:
            Tuple[torch.Tensor, torch.Tensor]:
                - param1: First parameter for the distribution (mean for normal,
                          concentration for dirichlet) [batch_size, num_topics]
                - param2: Second parameter for the distribution (logvar for normal,
                          not used for dirichlet) [batch_size, num_topics]
        """
        # Safe normalization to prevent division by zero
        safe_doc_lengths = doc_lengths.float().clamp(min=1.0)
        normalized_counts = feature_counts / safe_doc_lengths.unsqueeze(1)
        normalized_counts = self.bn_init(normalized_counts)
        normalized_counts = self.dropout(normalized_counts)

        # Compute first parameter (mean for normal, concentration for dirichlet)
        h_mean = F.softplus(self.fc1_mean(normalized_counts))
        h_mean = F.softplus(self.fc2_mean(h_mean))
        h_mean = self.dropout(h_mean)
        h_param1 = self.mean_layer(h_mean)
        param1 = self.bn_mean(h_param1)

        # Apply mean normalization if enabled
        if self.use_mean_normalization:
            param1 = self.mean_normalizer(param1)

        # Compute second parameter (logvar for normal, not used for dirichlet)
        h_param2 = F.softplus(self.fc1_param2(normalized_counts))
        h_param2 = F.softplus(self.fc2_param2(h_param2))
        h_param2 = self.dropout(h_param2)
        param2 = self.bn_param2(self.param2_layer(h_param2))

        # For Dirichlet, we need positive concentration parameters
        if self.prior_method == "dirichlet":
            param1 = F.softplus(param1) + 1e-6  # Add small epsilon for numerical stability

        # For normal, param2 is logvar which we clamp for stability
        if self.prior_method == "normal":
            param2 = torch.clamp(param2, min=-30.0, max=30.0)

        return param1, param2

    def get_thetas(
        self,
        param1: torch.Tensor,
        param2: torch.Tensor,
        sample: bool = False,
        num_samples: int = 1,
    ) -> torch.Tensor:
        """
        Get theta values (topic proportions), either by sampling or using the mean directly.

        This function computes theta values based on the distribution parameters.

        Args:
            param1 (torch.Tensor): First parameter for the distribution (mean for normal,
                                  concentration for dirichlet) [batch_size, num_topics]
            param2 (torch.Tensor): Second parameter for the distribution (logvar for normal)
                                  [batch_size, num_topics]
            sample (bool, optional): Whether to sample theta or use the mean. Defaults to False.
            num_samples (int, optional): Number of samples to draw if sample=True. Defaults to 1.

        Returns:
            If return_params is False:
                torch.Tensor: Theta values (topic proportions)
                             If num_samples > 1: [batch_size, num_samples, num_topics]
                             If num_samples = 1: [batch_size, num_topics]
        """
        batch_size = param1.shape[0]

        if self.prior_method == "dirichlet":
            # For Dirichlet, param1 is the concentration parameter
            concentration = param1

            if sample:
                # Create a Dirichlet distribution
                dirichlet = torch.distributions.Dirichlet(concentration)

                if num_samples > 1:
                    # Sample multiple times: [num_samples, batch_size, num_topics]
                    theta = dirichlet.rsample(torch.Size([num_samples]))
                    # Transpose to get [batch_size, num_samples, num_topics]
                    theta = theta.transpose(0, 1)
                else:
                    # Single sample: [batch_size, num_topics]
                    theta = dirichlet.rsample()
            else:
                # Use expected value: E[Dir(α)] = α / sum(α)
                theta = concentration / torch.sum(concentration, dim=1, keepdim=True)
        else:
            # For normal, param1 is mean, param2 is logvar
            mean, logvar = param1, param2

            # Use softplus to ensure positive std
            std = F.softplus(logvar)

            if sample:
                if num_samples > 1:
                    # Expand dimensions for samples
                    mean_expanded = mean.unsqueeze(1).expand(
                        batch_size, num_samples, self.num_topics
                    )
                    std_expanded = std.unsqueeze(1).expand(
                        batch_size, num_samples, self.num_topics
                    )

                    # Sample using reparameterization trick
                    eps = torch.randn_like(std_expanded).clamp(-5.0, 5.0)
                    logits = mean_expanded + eps * std_expanded

                    # Apply softmax to get theta
                    theta = F.softmax(logits, dim=2)
                else:
                    # Sample using reparameterization trick
                    eps = torch.randn_like(std).clamp(-10.0, 10.0)
                    logits = mean + eps * std
                    # Apply softmax to get theta
                    theta = F.softmax(logits, dim=1)
            else:
                # Use mean directly
                logits = mean
                # Apply softmax to get theta
                theta = F.softmax(logits, dim=1)

        return theta

    def compute_kl_divergence(
        self, param1: torch.Tensor, param2: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute the KL divergence between the variational posterior and the prior.

        Args:
            param1 (torch.Tensor): First parameter from encoder (mean for normal,
                                  concentration for dirichlet) [batch_size, num_topics]
            param2 (torch.Tensor): Second parameter from encoder (logvar for normal)
                                  [batch_size, num_topics]

        Returns:
            torch.Tensor: KL divergence term (scalar)
        """
        batch_size = param1.shape[0]

        if self.prior_method == "normal":
            # For normal, param1 is mean, param2 is logvar
            mean, logvar = param1, param2

            # Use softplus to ensure positive std
            std = F.softplus(logvar)

            # Create distribution objects
            posterior = torch.distributions.Normal(mean, std)
            prior = torch.distributions.Normal(torch.zeros_like(mean), torch.ones_like(std))

            # Compute KL divergence using PyTorch's distribution method
            kl_divergence = torch.distributions.kl_divergence(posterior, prior)
            kl_divergence = kl_divergence.sum(-1).mean()

        elif self.prior_method == "dirichlet":
            # Dirichlet prior with Dirichlet variational family

            # Variational posterior parameters (alpha)
            alpha_q = param1  # concentration parameters from encoder

            if self.use_dirichlet_hyper_prior:
                # Apply softplus to ensure alpha parameters are positive
                alpha_params = F.softplus(self.alpha_params) + 1e-6

                # Expand alpha_params to match batch size
                alpha_p = alpha_params.unsqueeze(0).expand(batch_size, -1)
            else:
                # Use fixed concentration parameter
                alpha_p = torch.full(
                    (batch_size, self.num_topics),
                    self.dirichlet_concentration,
                    device=param1.device,
                )

            # Create distribution objects
            posterior = torch.distributions.Dirichlet(alpha_q)
            prior = torch.distributions.Dirichlet(alpha_p)

            # Compute KL divergence using PyTorch's distribution method
            kl_divergence = torch.distributions.kl_divergence(posterior, prior).mean()

        else:
            raise ValueError(f"Unknown prior_method: {self.prior_method}")

        if torch.isnan(kl_divergence):
            print("NaN detected in KL divergence - replacing with 0")
            kl_divergence = torch.tensor(0.0, device=param1.device)

        return kl_divergence


class Decoder(nn.Module):
    """
    Decoder network mapping topic distributions to feature logits.

    This network implements the decoder component that maps from
    topic distributions to feature logits, which can then be passed
    through sigmoid to get feature probabilities.

    In this implementation, beta is treated as a random variable with
    mean and log variance parameters. During forward pass, beta can either
    be sampled using the reparameterization trick or use the mean directly.

    There are two methods for parameterizing the beta values:
    1. Direct: The beta_logit_mean and beta_logit_logvar parameters are used directly
    2. SAE-based: The parameters are first passed through the encoder of an SAE (without final non-linearity)

    Args:
        num_features (int): Number of features in the vocabulary
        num_topics (int): Number of topics to model
        dropout (float, optional): Dropout rate for regularization. Defaults to 0.2.
        beta_prior_std (float, optional): Standard deviation of the prior distribution for beta. Defaults to 1.0.
        use_sae_encoder (bool, optional): Whether to use the SAE encoder for parameterizing beta. Defaults to False.
        subset_sae (Optional[SubsetSAE], optional): The subset SAE to use for encoding. Required if use_sae_encoder is True.
    """

    def __init__(
        self,
        num_features: int,
        num_topics: int,
        dropout: float = 0.2,
        beta_prior_std: float = 1.0,
        use_sae_encoder: bool = False,
        subset_sae=None,
        use_xavier_init: bool = False,
        use_bn: bool = True,
        use_post_sae_scale: bool = True,
    ):
        super().__init__()
        # Store SAE-related parameters
        self.use_sae_encoder = use_sae_encoder
        self.subset_sae = subset_sae
        # disable gradient tracking for the SAE encoder
        if use_sae_encoder:
            for param in subset_sae.parameters():
                param.requires_grad = False

        # Validate that subset_sae is provided if use_sae_encoder is True
        if use_sae_encoder and subset_sae is None:
            raise ValueError("subset_sae must be provided when use_sae_encoder is True")

        # Parameters for the distribution over beta
        latent_dim = subset_sae.d_model if use_sae_encoder else num_features

        if use_xavier_init:
            # Xavier-uniform initialization for beta_logit_mean
            self.beta_logit_mean = nn.Parameter(torch.empty(num_topics, latent_dim))
            fan_in, fan_out = num_topics, num_features
            bound = math.sqrt(6.0 / (fan_in + fan_out))

            with torch.no_grad():
                self.beta_logit_mean.uniform_(-bound, bound)
        else:
            self.beta_logit_mean = nn.Parameter(torch.randn(num_topics, latent_dim))

        self.beta_logit_logvar = nn.Parameter(torch.zeros(num_topics, latent_dim))

        # Learnable logit base parameter
        self.logit_base = nn.Parameter(torch.tensor(0.0))

        # Batch normalization for beta logit mean
        self.use_bn = use_bn

        if use_bn:
            self.bn = nn.BatchNorm1d(latent_dim, affine=True)
            self.log_var_bn = nn.BatchNorm1d(latent_dim, affine=True)

        self.drop = nn.Dropout(dropout)

        # For SAE
        self.post_sae_scale = nn.Parameter(torch.ones(1, num_features))
        self.post_sae_bias = nn.Parameter(torch.zeros(1, num_features))
        self.use_post_sae_scale = use_post_sae_scale

        # Prior standard deviation
        self.beta_prior_std = beta_prior_std

        # Initialize beta_logit_mean with small values
        # self.beta_logit_mean.data.normal_(0, 0.05)

    def _get_normal_parameters(self):
        """
        Get the normalized mean and standard deviation parameters for beta.

        This method applies batch normalization to the mean and log variance parameters
        and computes the standard deviation from the log variance.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]:
                - beta_logit_mean_normalized: Normalized mean of shape [num_topics, num_features]
                - beta_logit_std: Standard deviation of shape [num_topics, num_features]
        """
        if self.use_bn:
            # Apply batch normalization
            beta_logit_mean = self.bn(self.beta_logit_mean)
            beta_logit_log_var = self.log_var_bn(self.beta_logit_logvar)
        else:
            beta_logit_mean = self.beta_logit_mean
            beta_logit_log_var = self.beta_logit_logvar

        # clip log_var to avoid numerical issues
        beta_logit_log_var = torch.clamp(beta_logit_log_var, min=-30.0, max=20.0)
        beta_logit_std = F.softplus(beta_logit_log_var)

        return beta_logit_mean, beta_logit_std

    def _get_logit_params(self, sample: bool = False):
        """
        Get the logit parameters for beta, either by sampling or using the mean directly.

        This method handles the logic for getting the beta logit parameters, including:
        1. Getting the normal parameters (mean and std)
        2. Sampling if requested
        3. Applying the SAE encoder if use_sae_encoder is True
        4. Adding the logit base

        Args:
            sample (bool, optional): Whether to sample using the reparameterization trick. Defaults to False.

        Returns:
            torch.Tensor: Beta logit parameters of shape [num_topics, num_features]
        """
        # Get the normal parameters
        beta_logit_mean_normalized, beta_logit_std = self._get_normal_parameters()

        # Sample if requested
        if sample:
            # Sample using reparameterization trick
            eps = torch.randn_like(beta_logit_std).clamp(-10.0, 10.0)
            beta_vector = beta_logit_mean_normalized + eps * beta_logit_std
        else:
            # Use mean directly
            beta_vector = beta_logit_mean_normalized

        # Apply SAE encoder if requested
        if self.use_sae_encoder:
            # Pass through SAE encoder without final normalization
            beta_logit = self.subset_sae.encode_without_normalization(beta_vector)
            if self.use_post_sae_scale:
                beta_logit = beta_logit * self.post_sae_scale
            beta_logit = beta_logit + self.post_sae_bias
        else:
            # Use the beta vector directly as logits
            beta_logit = beta_vector

        # Add the logit base
        beta_logit = beta_logit + self.logit_base

        return beta_logit

    def get_beta(self, sample: bool = False, return_log: bool = False) -> torch.Tensor:
        """
        Get beta values, either by sampling or using the mean directly.
        Beta logit values are passed through sigmoid to constrain them between 0 and 1.

        If use_sae_encoder is True, the beta_logit values are first passed through the
        encoder of the SAE (without the final non-linearity) before being used as logits.

        Args:
            sample (bool, optional): Whether to sample beta or use the mean. Defaults to False.
            return_log (bool, optional): Whether to return log(sigmoid(beta_logit)) directly. Defaults to False.

        Returns:
            torch.Tensor: Beta values of shape [num_topics, num_features].
                         If return_log is True, returns log(sigmoid(beta_logit)) using -softplus(-beta_logit).
        """
        # Get the logit parameters
        beta_logit = self._get_logit_params(sample)

        # Return log probabilities or probabilities
        if return_log:
            # Return log(sigmoid(beta_logit)) using the identity log(sigmoid(x)) = -softplus(-x)
            # This is more numerically stable than sigmoid(beta_logit).log()
            log_beta = -F.softplus(-beta_logit)
            return log_beta
        else:
            # Apply sigmoid to constrain beta between 0 and 1
            beta = torch.sigmoid(beta_logit)
            return beta

    def compute_kl_divergence(self) -> torch.Tensor:
        """
        Compute KL divergence between the variational distribution over beta and the prior.

        The prior is assumed to be a normal distribution with mean 0 and standard deviation beta_prior_std.
        Uses PyTorch's distribution classes for computation.

        Returns:
            torch.Tensor: KL divergence term (scalar)
        """
        # Get the normal parameters
        mean, std = self._get_normal_parameters()
        # Create distribution objects
        posterior = torch.distributions.Normal(mean, std)
        prior = torch.distributions.Normal(
            torch.zeros_like(mean), torch.full_like(std, self.beta_prior_std)
        )

        # Compute KL divergence using PyTorch's distribution method
        kl_divergence = torch.distributions.kl_divergence(posterior, prior).sum()

        return kl_divergence

    def compute_beta_sparsity(self) -> torch.Tensor:
        """
        Compute the sparsity of beta values using L1 regularization.

        This encourages many beta values to be close to zero, resulting in sparse
        topic-feature relationships.

        Returns:
            torch.Tensor: Sparsity penalty term (scalar)
        """
        # Get beta values using the get_beta method (which uses _get_logit_params)
        beta = self.get_beta(sample=False, return_log=False)

        # Calculate L1 norm (sum of absolute values)
        # Since beta is already positive, we can just sum it
        sparsity_penalty = torch.sum(beta)

        return sparsity_penalty

    def forward(
        self, inputs: torch.Tensor, sample: bool = False, return_log: bool = False
    ) -> torch.Tensor:
        """
        Forward pass of the decoder network.

        Args:
            inputs (torch.Tensor): Topic distribution [batch_size, num_topics]
            sample (bool, optional): Whether to sample beta or use the mean. Defaults to False.
            return_log (bool, optional): Whether to return log probabilities. Defaults to False.

        Returns:
            torch.Tensor: Feature logits [batch_size, num_features] if return_log is False,
                         or log probabilities if return_log is True.
        """
        # Work in log space for numerical stability
        inputs = self.drop(inputs)
        log_inputs = torch.log(inputs + 1e-10)  # Add small epsilon to avoid log(0)
        log_beta = self.get_beta(sample=sample, return_log=True)

        # This computes (log(exp(A) @ exp(B))) in a numerically stable way
        # log_probs = torch_semiring_einsum.log_einsum(EQUATION, log_inputs, log_beta)
        # log_probs = torch.log(inputs @ torch.exp(log_beta))
        # from logmmexp_cuda import logmmexp
        log_probs = logmm_highprec(log_inputs, log_beta)

        if return_log:
            return log_probs
        else:
            # Apply sigmoid to get probabilities
            probs = torch.exp(log_probs)
            return probs


class FeatureTopicModel(nn.Module):
    """
    Main model class implementing a feature-based topic model with ProdLDA-inspired techniques.

    This model combines a neural encoder that maps document-feature counts to a
    logistic-normal distribution over topic proportions, with a topic-feature matrix.
    Each topic is represented as a vector of unconstrained weights that, when passed
    through sigmoid, produce feature probabilities.

    Args:
        num_features (int): Number of features in the vocabulary
        num_topics (int): Number of topics to model
        hidden_dim (int, optional): Dimension of hidden layers in encoder. Defaults to 100.
        dropout (float, optional): Dropout rate for regularization in the encoder. Defaults to 0.2.
        decoder_dropout (float, optional): Dropout rate for regularization in the decoder. Defaults to 0.0.
        kl_weight (float, optional): Weight for the KL divergence term in the loss. Defaults to 0.005.
        num_mc_samples (int, optional): Number of Monte Carlo samples for the encoder. Defaults to 1.
        prior_method (str, optional): Method for prior and variational family.
                                     Options: "normal", "dirichlet". Defaults to "normal".
        entropy_penalty_weight (float, optional): Weight for the entropy penalty term. Defaults to 0.0.
        sparsity_penalty_weight (float, optional): Weight for the sparsity penalty term. Defaults to 0.0.
        orthogonality_penalty_weight (float, optional): Weight for the orthogonality penalty term. Defaults to 0.0.
        orthogonality_margin (float, optional): Margin for the orthogonality penalty. Defaults to 0.0.
        sample_beta (bool, optional): Whether to sample beta during training and inference. Defaults to True.
        sample_theta (bool, optional): Whether to sample theta during training and inference. Defaults to True.
        beta_prior_std (float, optional): Standard deviation of the prior distribution for beta. Defaults to 1.0.
        use_mean_normalization (bool, optional): Whether to normalize the mean to the unit sphere. Defaults to False.
        use_sae_encoder (bool, optional): Whether to use the SAE encoder for parameterizing beta. Defaults to False.
        min_annealing_scale (float, optional): Minimum value for the annealing scale. Defaults to 0.1.
        max_annealing_scale (float, optional): Maximum value for the annealing scale. Defaults to 5.0.
        scale_annealing_epochs (int, optional): Number of epochs to perform annealing. Defaults to 100.
        use_dirichlet_hyper_prior (bool, optional): Whether to use an improper hyper-prior for Dirichlet alpha. Defaults to False.
        subset_sae: The subset SAE to use for encoding. Required if use_sae_encoder is True.
    """

    def __init__(
        self,
        num_features: int,
        num_topics: int,
        hidden_dim: int = 50,
        dropout: float = 0.2,
        decoder_dropout: float = 0.0,
        kl_weight: float = 0.005,
        kl_warmup_period: int = 1,
        num_mc_samples: int = 1,
        prior_method: str = "normal",
        entropy_penalty_weight: float = 0.0,
        sparsity_penalty_weight: float = 0.0,
        orthogonality_penalty_weight: float = 0.0,
        orthogonality_margin: float = 0.0,
        sample_beta: bool = True,
        sample_theta: bool = True,
        beta_prior_std: float = 1.0,
        use_mean_normalization: bool = False,
        use_sae_encoder: bool = False,
        min_annealing_scale: float = 0.1,
        max_annealing_scale: float = 5.0,
        scale_annealing_epochs: int = 100,
        use_xavier_init: bool = False,
        use_dvae_encoder_bn: bool = False,
        use_decoder_bn: bool = True,
        use_map_estimate_beta: bool = False,
        use_dirichlet_hyper_prior: bool = False,
        use_post_sae_scale: bool = True,
        subset_sae=None,
    ):
        super().__init__()
        self.num_features = num_features
        self.num_topics = num_topics
        self.kl_weight = kl_weight
        self.num_mc_samples = num_mc_samples
        self.entropy_penalty_weight = entropy_penalty_weight
        self.sparsity_penalty_weight = sparsity_penalty_weight
        self.orthogonality_penalty_weight = orthogonality_penalty_weight
        self.orthogonality_margin = orthogonality_margin
        self.sample_beta = sample_beta
        self.sample_theta = sample_theta

        # Mean normalization parameters
        self.use_mean_normalization = use_mean_normalization
        self.min_annealing_scale = min_annealing_scale
        self.max_annealing_scale = max_annealing_scale
        self.scale_annealing_epochs = scale_annealing_epochs

        # Caro-added parameters
        self.kl_warmup_period = kl_warmup_period
        self.use_xavier_init = use_xavier_init
        self.use_dvae_encoder_bn = use_dvae_encoder_bn
        self.use_decoder_bn = use_decoder_bn
        self.use_map_estimate_beta = use_map_estimate_beta

        # Keep track of the current epoch for annealing
        self.current_epoch = 0

        # Validate prior_method parameter
        valid_methods = ["normal", "dirichlet"]
        if prior_method not in valid_methods:
            raise ValueError(
                f"prior_method must be one of {valid_methods}, got {prior_method}"
            )
        self.prior_method = prior_method

        # Set Dirichlet concentration parameter to 1/num_topics
        self.dirichlet_concentration = 1.0 / (num_topics)

        # Encoder network with prior_method and mean normalization
        self.encoder = FeatureTopicEncoder(
            num_features,
            num_topics,
            hidden_dim,
            dropout,
            prior_method,
            use_mean_normalization=use_mean_normalization,
            min_annealing_scale=min_annealing_scale,
            max_annealing_scale=max_annealing_scale,
            scale_annealing_epochs=scale_annealing_epochs,
            use_dvae_bn=use_dvae_encoder_bn,
            use_dirichlet_hyper_prior=use_dirichlet_hyper_prior,
        )

        # Store the subset_sae for use in the model
        self.subset_sae = subset_sae

        # Store whether to use SAE encoder
        self.use_sae_encoder = use_sae_encoder

        # Decoder network (replaces direct beta parameter)
        self.decoder = Decoder(
            num_features,
            num_topics,
            decoder_dropout,  # Use decoder_dropout for the decoder
            beta_prior_std,
            use_sae_encoder=use_sae_encoder,
            subset_sae=subset_sae,
            use_xavier_init=use_xavier_init,
            use_bn=use_decoder_bn,
            use_post_sae_scale=use_post_sae_scale,
        )

    def update_scale_factor(self, epoch: int) -> None:
        """
        Update the scale factor in the encoder's mean normalizer based on the current epoch.

        This method is called during training to implement the annealing process.

        Args:
            epoch (int): Current epoch
        """
        if self.use_mean_normalization:
            self.encoder.mean_normalizer.update_scale_factor(epoch)

    def sample_from_variational_distribution(
        self, param1: torch.Tensor, param2: torch.Tensor, batch_size: int, num_samples: int = 1
    ) -> torch.Tensor:
        """
        Sample from the variational distribution based on the prior method.

        Args:
            param1 (torch.Tensor): First parameter from encoder (mean for normal,
                                  concentration for dirichlet)
            param2 (torch.Tensor): Second parameter from encoder (logvar for normal)
            batch_size (int): Batch size
            num_samples (int, optional): Number of samples to draw. Defaults to 1.

        Returns:
            torch.Tensor: Samples from the variational distribution
                         If num_samples > 1: [batch_size, num_samples, num_topics]
                         If num_samples = 1: [batch_size, num_topics]
        """
        if self.prior_method == "dirichlet":
            # For Dirichlet, param1 is the concentration parameter
            concentration = param1

            # Create a Dirichlet distribution
            dirichlet = torch.distributions.Dirichlet(concentration)

            if num_samples > 1:
                # Sample multiple times: [num_samples, batch_size, num_topics]
                theta = dirichlet.rsample(torch.Size([num_samples]))
                # Transpose to get [batch_size, num_samples, num_topics]
                theta = theta.transpose(0, 1)
            else:
                # Single sample: [batch_size, num_topics]
                theta = concentration / torch.sum(concentration, dim=1, keepdim=True)
        else:
            # For normal, param1 is mean, param2 is logvar
            mean, logvar = param1, param2

            # Use softplus to ensure positive std
            std = F.softplus(logvar)

            if num_samples > 1:
                # Expand dimensions for samples
                mean_expanded = mean.unsqueeze(1).expand(
                    batch_size, num_samples, self.num_topics
                )
                std_expanded = std.unsqueeze(1).expand(
                    batch_size, num_samples, self.num_topics
                )

                # Sample using reparameterization trick
                eps = torch.randn_like(std_expanded).clamp(-5.0, 5.0)
                logits = mean_expanded + eps * std_expanded

                # Apply softmax to get theta
                theta = F.softmax(logits, dim=2)
            else:
                # Single sample case just use mean
                logits = mean
                # Apply softmax to get theta
                theta = F.softmax(logits, dim=1)

        return theta

    def compute_log_likelihood(
        self,
        theta: torch.Tensor,
        feature_counts: torch.Tensor,
        doc_lengths: torch.Tensor,
        num_samples: int = 1,
        sample_beta: bool = True,
    ) -> torch.Tensor:
        """
        Compute the log likelihood term of the ELBO.

        Args:
            theta (torch.Tensor): Topic proportions
                                 If num_samples > 1: [batch_size, num_samples, num_topics]
                                 If num_samples = 1: [batch_size, num_topics]
            feature_counts (torch.Tensor): Document-feature count matrix [batch_size, num_features]
            doc_lengths (torch.Tensor): Document lengths [batch_size]
            num_samples (int, optional): Number of samples used. Defaults to 1.
            sample_beta (bool, optional): Whether to sample beta or use the mean. Defaults to True.

        Returns:
            torch.Tensor: Log likelihood term (scalar)
        """
        batch_size = feature_counts.shape[0]

        # Safe document lengths
        safe_doc_lengths = doc_lengths.float().clamp(min=1.0)

        if num_samples > 1:
            # Reshape theta for batch processing: [batch_size * num_samples, num_topics]
            theta_reshaped = theta.reshape(batch_size * num_samples, self.num_topics)

            # Expand feature_counts and doc_lengths for each sample
            feature_counts_expanded = (
                feature_counts.unsqueeze(1)
                .expand(batch_size, num_samples, self.num_features)
                .reshape(batch_size * num_samples, self.num_features)
            )

            safe_doc_lengths_expanded = (
                safe_doc_lengths.unsqueeze(1)
                .expand(batch_size, num_samples)
                .reshape(batch_size * num_samples)
            )

            # Compute log probabilities directly using the decoder with return_log=True
            log_probs = self.decoder(theta_reshaped, sample=sample_beta, return_log=True)

            # Compute log likelihood for all samples using weighted binary cross entropy
            weighted_log_probs = weighted_binary_cross_entropy(
                log_probs, feature_counts_expanded, safe_doc_lengths_expanded
            )

            # Reshape weighted_log_probs back to [batch_size, num_samples, num_features]
            weighted_log_probs = weighted_log_probs.reshape(
                batch_size, num_samples, self.num_features
            )

            # Sum over features and average over samples
            log_likelihood = torch.sum(weighted_log_probs, dim=2).mean(dim=1).mean()
        else:
            # Compute log probabilities directly using the decoder with return_log=True
            log_probs = self.decoder(theta, sample=sample_beta, return_log=True)

            # Compute log likelihood using weighted binary cross entropy
            weighted_log_probs = weighted_binary_cross_entropy(
                log_probs, feature_counts, safe_doc_lengths
            )

            # Sum over features and average over documents
            log_likelihood = torch.sum(weighted_log_probs, dim=1).mean()

        return log_likelihood

    def compute_theta_entropy(self, theta: torch.Tensor) -> torch.Tensor:
        """
        Compute the normalized entropy of the topic proportions (theta values).

        This calculates the entropy of each document's distribution over topics,
        normalized by the maximum possible entropy (log of the number of topics).
        Lower entropy means more concentrated (sparse) topic assignments.

        Args:
            theta (torch.Tensor): Topic proportions
                                 If num_samples > 1: [batch_size, num_samples, num_topics]
                                 If num_samples = 1: [batch_size, num_topics]

        Returns:
            torch.Tensor: Average normalized entropy across all documents [scalar]
        """
        # Avoid log(0) by adding a small epsilon
        eps = 1e-10

        # Maximum possible entropy (log of the number of topics)
        max_entropy = torch.log(torch.tensor(float(self.num_topics), device=theta.device))

        if theta.dim() == 3:  # Multiple samples case [batch_size, num_samples, num_topics]
            # Clamp theta for numerical stability
            theta_safe = theta.clamp(min=eps)

            # Compute entropy for each document and sample: -sum(p * log(p)) for each distribution
            # Shape: [batch_size, num_samples]
            sample_entropies = -torch.sum(theta_safe * torch.log(theta_safe), dim=2)

            # Normalize by maximum possible entropy
            # Shape: [batch_size, num_samples]
            normalized_entropies = sample_entropies / max_entropy

            # Average over samples for each document, then average over documents
            # Shape: scalar
            avg_entropy = normalized_entropies.mean()

        else:  # Single sample case [batch_size, num_topics]
            # Clamp theta for numerical stability
            theta_safe = theta.clamp(min=eps)

            # Compute entropy for each document: -sum(p * log(p)) for each row
            # Shape: [batch_size]
            doc_entropies = -torch.sum(theta_safe * torch.log(theta_safe), dim=1)

            # Normalize by maximum possible entropy
            # Shape: [batch_size]
            normalized_entropies = doc_entropies / max_entropy

            # Average entropy across all documents
            # Shape: scalar
            avg_entropy = torch.mean(normalized_entropies)

        return avg_entropy

    def forward(
        self, feature_counts: torch.Tensor, doc_lengths: torch.Tensor
    ) -> Tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
    ]:
        """
        Forward pass computing ELBO loss for variational inference with vectorized Monte Carlo sampling.

        Args:
            feature_counts (torch.Tensor): Document-feature count matrix [batch_size, num_features]
            doc_lengths (torch.Tensor): Document lengths [batch_size]

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                - loss: Total loss (negative ELBO) [scalar]
                - log_likelihood: Log likelihood term [scalar]
                - kl_divergence: KL divergence term [scalar]
                - entropy_penalty: Entropy penalty term [scalar]
                - sparsity_penalty: Sparsity penalty term [scalar]
                - orthogonality_penalty: Orthogonality penalty term [scalar]
        """
        # Get the distribution parameters for KL divergence calculation
        param1, param2 = self.encoder(feature_counts, doc_lengths)

        # Sample from the variational distribution using the encoder's get_thetas function
        # with the distribution parameters and num_samples
        theta = self.encoder.get_thetas(
            param1, param2, sample=self.sample_theta, num_samples=self.num_mc_samples
        )

        # Compute log likelihood with beta sampling
        log_likelihood = self.compute_log_likelihood(
            theta,
            feature_counts,
            doc_lengths,
            self.num_mc_samples,
            sample_beta=self.sample_beta,
        )

        # Compute KL divergence for theta using the encoder's compute_kl_divergence method
        theta_kl_divergence = self.encoder.compute_kl_divergence(param1, param2)

        if self.use_map_estimate_beta:  # Now represents use_map_estimate_beta
            beta_kl_divergence = torch.tensor(0.0, device=feature_counts.device)
        else:
            # Compute KL divergence for beta
            beta_kl_divergence = self.decoder.compute_kl_divergence()

        # Total KL divergence (theta + beta)
        warmup_coef = min(1.0, (self.current_epoch + 1) / self.kl_warmup_period)
        kl_divergence = (
            (theta_kl_divergence + beta_kl_divergence * (1.0 / EFFECTIVE_NUM_OBS))
            * self.kl_weight
            * warmup_coef
        )

        # Calculate entropy penalty
        entropy = self.compute_theta_entropy(theta)
        entropy_penalty = torch.tensor(0.0, device=feature_counts.device)
        if self.entropy_penalty_weight > 0:
            entropy_penalty = entropy * self.entropy_penalty_weight

        # Calculate sparsity penalty
        sparsity_penalty = torch.tensor(0.0, device=feature_counts.device)
        if self.sparsity_penalty_weight > 0:
            sparsity_penalty = (
                self.decoder.compute_beta_sparsity() * self.sparsity_penalty_weight * 0.001
            )

        # Calculate orthogonality penalty
        orthogonality_penalty = torch.tensor(0.0, device=feature_counts.device)
        if self.orthogonality_penalty_weight > 0:
            # Get the beta matrix (topic-feature matrix)
            beta = self.decoder.get_beta(sample=False, return_log=False)
            # Calculate orthogonality penalty
            orthogonality_penalty = orthogonality_regularizer(
                beta, self.orthogonality_penalty_weight, self.orthogonality_margin
            )

        # Total loss (negative ELBO + entropy penalty + sparsity penalty + orthogonality penalty)
        loss = (
            -log_likelihood
            + kl_divergence
            + entropy_penalty
            + sparsity_penalty
            + orthogonality_penalty
        )

        return (
            loss,
            log_likelihood,
            kl_divergence,
            entropy_penalty,
            sparsity_penalty,
            orthogonality_penalty,
        )

    def get_topic_feature_matrix(self) -> torch.Tensor:
        """
        Returns the topic-feature matrix with probabilities.

        Args:
            sample_beta (bool, optional): Whether to sample beta or use the mean. Defaults to False.

        Returns:
            torch.Tensor: Topic-feature probability matrix [num_topics, num_features]
        """
        # Set model to evaluation mode
        was_training = self.training
        self.eval()

        # Create an identity matrix for each topic
        identity = torch.eye(self.num_topics, device=next(self.parameters()).device)

        # Pass through decoder to get the topic-feature matrix
        with torch.no_grad():
            # Get log probabilities directly
            log_probs = self.decoder(identity, sample=False, return_log=True)

            # Convert to probabilities using exp
            result = torch.exp(log_probs)

        # Restore original training mode
        if was_training:
            self.train()

        return result

    def get_topic_proportions(
        self, feature_counts: torch.Tensor, doc_lengths: torch.Tensor, num_samples: int = 0
    ) -> torch.Tensor:
        """
        Estimate topic proportions for documents using the encoder network.

        Args:
            feature_counts (torch.Tensor): Document-feature count matrix [batch_size, num_features]
            doc_lengths (torch.Tensor): Document lengths [batch_size]
            num_samples (int, optional): Number of samples to use for estimation. If 0, uses mean directly.
                                         If > 0, performs Monte Carlo sampling. Defaults to 0.

        Returns:
            torch.Tensor: Document-topic proportion matrix [batch_size, num_topics]
        """
        # Set model to evaluation mode
        was_training = self.training
        self.eval()

        with torch.no_grad():
            # Get distribution parameters from encoder
            param1, param2 = self.encoder(feature_counts, doc_lengths)

            if num_samples <= 0:
                # Use the encoder's get_thetas function with sample=False
                result = self.encoder.get_thetas(param1, param2, sample=False)
            else:
                # Use the encoder's get_thetas function with sample=True and num_samples
                result = self.encoder.get_thetas(
                    param1, param2, sample=True, num_samples=num_samples
                )

                # If multiple samples, average over them
                if result.dim() == 3:  # [batch_size, num_samples, num_topics]
                    result = result.mean(dim=1)  # [batch_size, num_topics]

        # Restore original training mode
        if was_training:
            self.train()

        return result

    def predict_feature_probs(
        self, feature_counts: torch.Tensor, doc_lengths: torch.Tensor, num_samples: int = 0
    ) -> torch.Tensor:
        """
        Predict feature probabilities for documents.

        Args:
            feature_counts (torch.Tensor): Document-feature count matrix [batch_size, num_features]
            doc_lengths (torch.Tensor): Document lengths [batch_size]
            num_samples (int, optional): Number of samples to use for estimation. If 0, uses mean directly.
                                         If > 0, performs Monte Carlo sampling. Defaults to 0.

        Returns:
            torch.Tensor: Document-feature probability matrix [batch_size, num_features]
        """
        # Set model to evaluation mode
        was_training = self.training
        self.eval()

        with torch.no_grad():
            # Get distribution parameters from encoder
            param1, param2 = self.encoder(feature_counts, doc_lengths)

            if num_samples <= 0:
                # Use the encoder's get_thetas function with sample=False
                theta = self.encoder.get_thetas(param1, param2, sample=False)
            else:
                # Use the encoder's get_thetas function with sample=True and num_samples
                theta = self.encoder.get_thetas(
                    param1, param2, sample=True, num_samples=num_samples
                )

                # If multiple samples, average over them
                if theta.dim() == 3:  # [batch_size, num_samples, num_topics]
                    theta = theta.mean(dim=1)  # [batch_size, num_topics]

            # Use sample_beta=True if num_samples > 0, otherwise use the mean
            sample_beta = num_samples > 0

            # Get log probabilities directly
            log_probs = self.decoder(theta, sample=sample_beta, return_log=True)

            # Convert to probabilities using exp
            result = torch.exp(log_probs)

        # Restore original training mode
        if was_training:
            self.train()

        return result
