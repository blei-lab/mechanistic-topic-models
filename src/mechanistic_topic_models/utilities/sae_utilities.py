"""Handles loading the sparse autoencoder from huggingface hub.

Typical usage example:

# Load the sparse autoencoder model
sae = load_sparse_autoencoder()

# Use the sparse autoencoder model to encode and decode activations
sae_acts = sae.encode(llm_activations)
recon = sae.decode(sae_acts)
"""

import numpy as np
import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download

from mechanistic_topic_models.utilities.utils import get_best_device


class JumpReLUSAE(nn.Module):
    """
    Jump ReLU Sparse Autoencoder model.

    Args:
        d_model (int): The number of input features.
        d_sae (int): The number of output features.

    """

    def __init__(self, d_model: int, d_sae: int):
        # Note that we initialise these to zeros because we're loading in pre-trained weights.
        # If you want to train your own SAEs then we recommend using blah
        super().__init__()
        self.W_enc = nn.Parameter(torch.zeros(d_model, d_sae))
        self.W_dec = nn.Parameter(torch.zeros(d_sae, d_model))
        self.threshold = nn.Parameter(torch.zeros(d_sae))
        self.b_enc = nn.Parameter(torch.zeros(d_sae))
        self.b_dec = nn.Parameter(torch.zeros(d_model))

    @property
    def d_sae(self):
        return self.W_enc.shape[1]

    def encode(self, input_acts):
        pre_acts = input_acts @ self.W_enc + self.b_enc
        mask = pre_acts > self.threshold
        acts = mask * torch.nn.functional.relu(pre_acts)
        return acts

    def decode(self, acts, with_bias=True):
        if with_bias:
            return acts @ self.W_dec + self.b_dec
        else:
            return acts @ self.W_dec

    def forward(self, acts):
        acts = self.encode(acts)
        recon = self.decode(acts)
        return recon


def load_sparse_autoencoder(repo_id: str, filename: str) -> JumpReLUSAE:
    """
    Load the sparse autoencoder from the Hugging Face Hub.

    Args:
        repo_id (str): The Hugging Face Hub repo ID.
        filename (str): The filename of the model.

    Returns:
        JumpReLUSAE: The sparse autoencoder model.
    """
    device = get_best_device()
    path_to_params = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        force_download=False,
    )
    params = np.load(path_to_params)
    pt_params = {k: torch.from_numpy(v).to(device) for k, v in params.items()}
    sae = JumpReLUSAE(params["W_enc"].shape[0], params["W_enc"].shape[1]).half()
    sae.load_state_dict(pt_params)
    sae.to(device)
    return sae
