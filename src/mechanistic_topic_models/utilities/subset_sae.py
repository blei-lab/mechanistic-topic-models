"""Subset SAE implementation.

This module provides a class for creating a subset of a Sparse Autoencoder (SAE)
that only uses filtered features. The resulting SAE has a latent dimension equal
to the number of filtered features.
"""

from typing import List, Set, Union

import torch

from mechanistic_topic_models.utilities.sae_utilities import JumpReLUSAE


class SubsetSAE(JumpReLUSAE):
    """
    A class that creates a subset of a Sparse Autoencoder (SAE) using only filtered features.

    This class takes an original SAE and a list of filtered feature IDs, and creates a new SAE
    with dimensions matching only the filtered features. The resulting SAE has a latent dimension
    equal to the number of filtered features.

    Args:
        sae (JumpReLUSAE): The original SAE model.
        feature_ids (Union[List[int], Set[int]]): The IDs of the features to keep.
    """

    def __init__(self, sae: JumpReLUSAE, feature_ids: Union[List[int], Set[int]]):
        # Convert feature_ids to a sorted list if it's a set
        if isinstance(feature_ids, set):
            feature_ids = sorted(list(feature_ids))

        # Get dimensions
        d_model = sae.W_enc.shape[0]  # Input dimension
        d_sae_subset = len(feature_ids)  # Number of filtered features

        # Get the device from the original SAE
        device = sae.W_enc.device

        # Initialize the parent class with the new dimensions
        super().__init__(d_model, d_sae_subset)

        # Move the model to the same device as the original SAE
        self.to(device)

        # Store the feature IDs for reference
        self.feature_ids = feature_ids
        self.original_d_sae = sae.d_sae
        self.d_model = d_model

        # Copy the weights and biases for the filtered features
        with torch.no_grad():
            # Encoder weights: select columns corresponding to filtered features
            self.W_enc.copy_(sae.W_enc[:, feature_ids])

            # Decoder weights: select rows corresponding to filtered features
            self.W_dec.copy_(sae.W_dec[feature_ids, :])

            # Encoder bias: select elements corresponding to filtered features
            self.b_enc.copy_(sae.b_enc[feature_ids])

            # Decoder bias: copy as is (same dimension)
            self.b_dec.copy_(sae.b_dec)

            # Threshold: select elements corresponding to filtered features
            self.threshold.copy_(sae.threshold[feature_ids])

    def encode_without_bias(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode input tensor using the encoder weights and biases without applying the final ReLU activation.

        This method is specifically designed for use in the ETM-like approach where we want to use
        the SAE encoder to transform topic vectors without the final non-linearity.

        Args:
            x (torch.Tensor): Input tensor to encode

        Returns:
            torch.Tensor: Encoded tensor without final activation
        """
        # Ensure x is on the same device as W_enc
        device = self.W_enc.device
        x = x.to(device)

        # Apply encoder weights and bias without the final ReLU activation
        encoded = torch.matmul(x, self.W_enc)  # + self.b_enc

        return encoded

    def decode_without_bias(self, z: torch.Tensor) -> torch.Tensor:
        """
        Decode the encoded tensor using the decoder weights and biases without applying the final ReLU activation.

        This method is specifically designed for use in the ETM-like approach where we want to use
        the SAE decoder to transform topic vectors without the final non-linearity.

        Args:
            z (torch.Tensor): Encoded tensor to decode

        Returns:
            torch.Tensor: Decoded tensor without final activation
        """
        # Ensure z is on the same device as W_dec
        device = self.W_dec.device
        z = z.to(device)

        # Apply decoder weights and bias without the final ReLU activation
        decoded = torch.matmul(z, self.W_dec)

        return decoded

    @property
    def d_sae(self):
        """
        Returns the latent dimension of the subset SAE.

        Returns:
            int: The latent dimension (number of filtered features).
        """
        return len(self.feature_ids)
