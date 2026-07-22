"""
Configuration class for SAETMBernoulliModel.

This module defines the configuration class for the SAETMBernoulliModel,
which encapsulates all model parameters and provides serialization/deserialization.
"""

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional


@dataclass
class SAETMBernoulliConfig:
    """Configuration class for SAETMBernoulliModel."""

    # Required parameters
    num_topics: int

    # Optional parameters with defaults
    num_features: Optional[int] = None
    hidden_dim: int = 100
    dropout: float = 0.2
    decoder_dropout: float = 0.0
    kl_weight: float = 0.005
    kl_warmup_period: int = 1
    num_mc_samples: int = 1
    num_documents: Optional[int] = None
    prior_method: str = "normal"
    entropy_penalty_weight: float = 0.0
    sparsity_penalty_weight: float = 0.0
    orthogonality_penalty_weight: float = 0.0
    orthogonality_margin: float = 0.0
    sample_beta: bool = True
    sample_theta: bool = True
    beta_prior_std: float = 1.0
    use_mean_normalization: bool = False
    use_sae_encoder: bool = False  # Whether to use the SAE encoder for parameterizing beta
    min_annealing_scale: float = 0.1
    max_annealing_scale: float = 5.0
    scale_annealing_epochs: int = 100
    use_xavier_init: bool = False
    use_dvae_encoder_bn: bool = False
    use_decoder_bn: bool = True
    use_map_estimate_beta: bool = False

    # Dirichlet hyper-prior parameters
    use_dirichlet_hyper_prior: bool = (
        False  # Whether to use an improper hyper-prior for Dirichlet alpha
    )

    # SAE parameters
    use_post_sae_scale: bool = True  # Whether to use the scale value in the SAE decoder

    # Validation parameters
    use_validation: bool = True  # Whether to use validation for early stopping

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary for saving."""
        return asdict(self)

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "SAETMBernoulliConfig":
        """Create config from dictionary."""
        return cls(**config_dict)
