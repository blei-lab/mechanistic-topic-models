"""
SAETM Bernoulli Topic Model.

This module implements a topic model using a product of Bernoulli distributions
to model feature occurrences. It uses a neural variational inference approach
similar to ProdLDA but with Bernoulli distributions instead of multinomials.
"""

import shutil
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple, Union

import numpy as np
import torch
import wandb
from lightning.pytorch.loggers import WandbLogger
from names_generator import generate_name
from typing_extensions import override

from mechanistic_topic_models.dataset import CorpusDataset
from mechanistic_topic_models.features.sae_activations_sum_discrete import (
    SAEActivationsSumDiscrete,
)
from mechanistic_topic_models.features.sae_filtered_feature_ids import (
    SAEFilteredFeatureIds,
    SAEFilteredFeatureIdsByCorpus,
)
from mechanistic_topic_models.topic_interpreters.detailed_interpreter import (
    DetailedTopicInterpreter,
)
from mechanistic_topic_models.topic_models.saetm_bernoulli._probabilistic_model import (
    FeatureTopicModel,
)
from mechanistic_topic_models.topic_models.saetm_bernoulli.config import SAETMBernoulliConfig
from mechanistic_topic_models.topic_models.saetm_bernoulli.subset_sae import SubsetSAE
from mechanistic_topic_models.topic_models.saetm_bernoulli.utils import train_model
from mechanistic_topic_models.topic_models.topic_model_abc import TopicModelABC
from mechanistic_topic_models.utilities import get_best_device
from mechanistic_topic_models.utilities.model_utilities import (
    get_activations_kwargs,
    get_vocab_path,
    load_feature_ids,
    log_feature_ids_and_config,
    save_feature_ids,
    save_topics,
)
from mechanistic_topic_models.utilities.sae_utilities import load_sparse_autoencoder
from mechanistic_topic_models.utilities.utils import (
    compute_topic_coherence,
    compute_topic_diversity,
)


class ValidationData(NamedTuple):
    """Container for validation data and related information."""

    feature_counts: Optional[torch.Tensor]
    doc_lengths: Optional[torch.Tensor]
    has_validation: bool


def _prepare_validation_data(
    train_feature_counts: torch.Tensor,
    train_doc_lengths: torch.Tensor,
    corpus_valid_dataset: Optional[CorpusDataset],
    use_validation: bool,
    feature_key: str,
    feature_ids: List[int],
    discrete_quantile: float,
    activations_kwargs: Dict[str, Any],
    device: str,
    seed: Optional[int] = None,
) -> Tuple[ValidationData, torch.Tensor, torch.Tensor]:
    """
    Prepare validation data based on configuration.

    This function handles three cases:
    1. If corpus_valid_dataset is provided, use it for validation
    2. If use_validation is True but no corpus_valid_dataset, create validation set from training data
    3. If use_validation is False, don't use validation

    Args:
        train_feature_counts: Training document-feature count matrix
        train_doc_lengths: Training document lengths
        corpus_valid_dataset: Optional validation dataset
        use_validation: Whether to use validation for early stopping
        feature_key: Key for the feature in the dataset
        feature_ids: List of feature IDs to use
        discrete_quantile: Quantile threshold for discrete activations
        activations_kwargs: Keyword arguments for activations
        device: Device to use for tensors
        seed: Random seed for reproducibility

    Returns:
        Tuple containing:
        - ValidationData object with validation data and flag
        - Updated train_feature_counts (may be reduced if validation set is created from it)
        - Updated train_doc_lengths (may be reduced if validation set is created from it)
    """
    # Case 1: Validation dataset is provided
    if corpus_valid_dataset is not None:
        print("Using provided validation dataset...")
        valid_sae_activations = SAEActivationsSumDiscrete(
            quantile=discrete_quantile,
            device=device,
            return_lengths=True,
            **activations_kwargs,
        )
        valid_dataset_with_features = corpus_valid_dataset.with_feature(
            feature_key, valid_sae_activations
        )
        valid_dataset_with_features.precompute_features()

        # Get all valid document features and lengths
        all_valid_features = []
        all_valid_lengths = []

        for i in range(len(valid_dataset_with_features)):
            # This should return a 2D tuple with (sum_sae_activations, lengths)
            data = valid_dataset_with_features[i][feature_key]
            features, length = (
                data if isinstance(data, tuple) else (data, torch.tensor(data.shape[0]))
            )

            # If we have filtered feature IDs, select only those
            if feature_ids is not None:
                features = features[feature_ids]

            all_valid_features.append(features)
            all_valid_lengths.append(length)

        val_feature_counts = torch.stack(all_valid_features)
        val_doc_lengths = torch.stack(all_valid_lengths)

        return (
            ValidationData(
                feature_counts=val_feature_counts,
                doc_lengths=val_doc_lengths,
                has_validation=True,
            ),
            train_feature_counts,
            train_doc_lengths,
        )

    # Case 2: Create validation set from training data
    elif use_validation:
        print("Creating validation set from 10% of training data...")

        # Set a fixed seed for reproducibility
        val_split_rng = torch.Generator()
        val_split_rng.manual_seed(42 if seed is None else seed)

        # Get the number of documents for validation (10% of training data)
        num_train_docs = train_feature_counts.size(0)
        num_val_docs = max(1, int(0.1 * num_train_docs))

        # Generate random indices for validation
        indices = torch.randperm(num_train_docs, generator=val_split_rng)
        val_indices = indices[:num_val_docs]
        train_indices = indices[num_val_docs:]

        # Split the data
        val_feature_counts = train_feature_counts[val_indices]
        val_doc_lengths = train_doc_lengths[val_indices]

        # Update training data to exclude validation data
        updated_train_feature_counts = train_feature_counts[train_indices]
        updated_train_doc_lengths = train_doc_lengths[train_indices]

        print(
            f"Split {num_val_docs} documents for validation, {len(train_indices)} for training"
        )

        return (
            ValidationData(
                feature_counts=val_feature_counts,
                doc_lengths=val_doc_lengths,
                has_validation=True,
            ),
            updated_train_feature_counts,
            updated_train_doc_lengths,
        )

    # Case 3: No validation
    else:
        print("Running without validation (no early stopping)...")
        return (
            ValidationData(feature_counts=None, doc_lengths=None, has_validation=False),
            train_feature_counts,
            train_doc_lengths,
        )


class SAETMBernoulliModel(TopicModelABC):
    """
    Topic model using a product of Bernoulli distributions with SAETM.

    This model uses a neural variational inference approach to learn topic distributions
    over binary features. Each topic is represented as a vector of probabilities for
    feature occurrences, and documents are modeled as mixtures of these topics.

    Attributes:
        num_topics (int): Number of topics to model.
        num_features (int): Number of features in the vocabulary.
        hidden_dim (int): Dimension of hidden layers in the encoder network.
        dropout (float): Dropout rate for regularization.
        kl_weight (float): Weight for the KL divergence term in the loss.
        num_mc_samples (int): Number of Monte Carlo samples for the encoder.
        model (FeatureTopicModel): The underlying probabilistic model.
        vocabulary_path (Path): Path to the vocabulary file.
        feature_ids (list): List of feature IDs used by the model.
    """

    def __init__(
        self,
        num_topics: int,
        num_features: Optional[int] = None,
        hidden_dim: int = 128,
        dropout: float = 0.1,
        decoder_dropout: float = 0.0,
        kl_weight: float = 0.001,
        kl_warmup_period: int = 1,
        num_mc_samples: int = 10,
        num_documents: Optional[int] = None,
        prior_method: str = "normal",
        entropy_penalty_weight: float = 0.0,
        sparsity_penalty_weight: float = 0.0,
        orthogonality_penalty_weight: float = 0.0,
        orthogonality_margin: float = 0.0,
        sample_beta: bool = True,
        sample_theta: bool = True,
        beta_prior_std: float = 100.0,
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
        use_validation: bool = True,
    ):
        """
        Initialize the SAETMBernoulli topic model.

        Args:
            num_topics (int): Number of topics to model.
            num_features (int, optional): Number of features in the vocabulary. Defaults to None.
            hidden_dim (int, optional): Dimension of hidden layers in the encoder. Defaults to 100.
            dropout (float, optional): Dropout rate for regularization. Defaults to 0.2.
            kl_weight (float, optional): Weight for the KL divergence term in the loss. Defaults to 0.005.
            num_mc_samples (int, optional): Number of Monte Carlo samples for the encoder. Defaults to 1.
            num_documents (Optional[int], optional): Number of documents. Defaults to None.
            prior_method (str, optional): Method for prior and variational family.
                                         Options: "normal", "dirichlet". Defaults to "normal".
            entropy_penalty_weight (float, optional): Weight for the entropy penalty term to encourage
                                                     sparsity in topic distributions. Defaults to 0.0.
            sample_beta (bool, optional): Whether to sample beta during training and inference. Defaults to True.
            beta_prior_std (float, optional): Standard deviation of the prior distribution for beta. Defaults to 1.0.
            use_mean_normalization (bool, optional): Whether to normalize the mean to the unit sphere. Defaults to False.
            min_annealing_scale (float, optional): Minimum value for the annealing scale. Defaults to 0.1.
            max_annealing_scale (float, optional): Maximum value for the annealing scale. Defaults to 5.0.
            scale_annealing_epochs (int, optional): Number of epochs to perform annealing. Defaults to 100.
            use_xavier_init (bool, optional): Whether to use Xavier uniform initialization for the topic embedding matrix. Defaults to False.
            use_dvae_encoder_bn (bool, optional): Whether to use DVAE's batch normalization in the encoder (otherwise, use the default batchnorm). Defaults to False.
            use_decoder_bn (bool, optional): Whether to use batch normalization in the decoder. Defaults to True.
            use_map_estimate_beta (bool, optional): Whether to use MAP estimate for beta. Defaults to False.
        """
        # Create a config object from the parameters
        self.config = SAETMBernoulliConfig(
            num_topics=num_topics,
            num_features=num_features,
            hidden_dim=hidden_dim,
            dropout=dropout,
            decoder_dropout=decoder_dropout,
            kl_weight=kl_weight,
            kl_warmup_period=kl_warmup_period,
            num_mc_samples=num_mc_samples,
            num_documents=num_documents,
            prior_method=prior_method,
            entropy_penalty_weight=entropy_penalty_weight,
            sparsity_penalty_weight=sparsity_penalty_weight,
            orthogonality_penalty_weight=orthogonality_penalty_weight,
            orthogonality_margin=orthogonality_margin,
            sample_beta=sample_beta,
            sample_theta=sample_theta,
            beta_prior_std=beta_prior_std,
            use_mean_normalization=use_mean_normalization,
            use_sae_encoder=use_sae_encoder,
            min_annealing_scale=min_annealing_scale,
            max_annealing_scale=max_annealing_scale,
            scale_annealing_epochs=scale_annealing_epochs,
            use_xavier_init=use_xavier_init,
            use_dvae_encoder_bn=use_dvae_encoder_bn,
            use_decoder_bn=use_decoder_bn,
            use_map_estimate_beta=use_map_estimate_beta,
            use_dirichlet_hyper_prior=use_dirichlet_hyper_prior,
            use_post_sae_scale=use_post_sae_scale,
            use_validation=use_validation,
        )

        # Initialize model state
        self.model = None
        self.vocabulary_path = None
        self.feature_ids = None
        self._topic_summaries = None
        self._doc_topic_distributions = (
            None  # Document-topic distributions computed during fit
        )

        self._counts = None  # (num_docs, num_features) # document-feature count matrix
        self._lengths = None  # (num_docs,) # number of tokens in each document

    def serialize(self) -> Dict[str, Any]:
        """
        Serialize the model to a dictionary.

        Returns:
            Dict[str, Any]: Serialized model.
        """
        return {
            "config": self.config.to_dict(),
            "state_dict": self.model.state_dict() if self.model else None,
            "feature_ids": self.feature_ids,
            "vocabulary_path": str(self.vocabulary_path) if self.vocabulary_path else None,
            "topic_summaries": self._topic_summaries,
            "doc_topic_distributions": self._doc_topic_distributions,
            "activations_config": getattr(
                self, "activations_config", None
            ),  # Save activations config for SAE loading
        }

    @classmethod
    def deserialize(
        cls, data: Dict[str, Any], map_location: Optional[Union[str, torch.device]] = None
    ) -> "SAETMBernoulliModel":
        """
        Deserialize the model from a dictionary.

        Args:
            data (Dict[str, Any]): Serialized model.
            map_location (Optional[Union[str, torch.device]], optional): Device to map the model to. Defaults to None.

        Returns:
            SAETMBernoulliModel: Model instance.
        """
        config = SAETMBernoulliConfig.from_dict(data["config"])
        instance = cls(
            num_topics=config.num_topics,
            num_features=config.num_features,
            hidden_dim=config.hidden_dim,
            dropout=config.dropout,
            decoder_dropout=config.decoder_dropout
            if hasattr(config, "decoder_dropout")
            else 0.0,
            kl_weight=config.kl_weight,
            kl_warmup_period=config.kl_warmup_period,
            num_mc_samples=config.num_mc_samples,
            num_documents=config.num_documents,
            prior_method=config.prior_method,
            entropy_penalty_weight=config.entropy_penalty_weight,
            sparsity_penalty_weight=config.sparsity_penalty_weight,
            orthogonality_penalty_weight=config.orthogonality_penalty_weight,
            orthogonality_margin=config.orthogonality_margin,
            sample_beta=config.sample_beta,
            sample_theta=config.sample_theta,
            beta_prior_std=config.beta_prior_std,
            use_mean_normalization=config.use_mean_normalization,
            use_sae_encoder=config.use_sae_encoder,
            min_annealing_scale=config.min_annealing_scale,
            max_annealing_scale=config.max_annealing_scale,
            scale_annealing_epochs=config.scale_annealing_epochs,
            use_xavier_init=config.use_xavier_init,
            use_dvae_encoder_bn=config.use_dvae_encoder_bn,
            use_decoder_bn=config.use_decoder_bn,
            use_map_estimate_beta=config.use_map_estimate_beta,
            use_dirichlet_hyper_prior=config.use_dirichlet_hyper_prior,
            use_post_sae_scale=config.use_post_sae_scale,
            use_validation=config.use_validation,
        )

        instance.feature_ids = data["feature_ids"]
        instance.vocabulary_path = (
            Path(data["vocabulary_path"]) if data["vocabulary_path"] else None
        )
        instance._topic_summaries = data["topic_summaries"]
        instance._doc_topic_distributions = data.get("doc_topic_distributions", None)

        if data["state_dict"]:
            # Load the original SAE if activations_config is available
            if "activations_config" in data and data["activations_config"] is not None:
                activations_config = data["activations_config"]
                instance.activations_config = activations_config

                # Load the original SAE
                original_sae = load_sparse_autoencoder(
                    activations_config["hf_repo_id"], activations_config["hf_filename"]
                )

                # Create a subset SAE that only uses the filtered features
                subset_sae = SubsetSAE(original_sae, instance.feature_ids)
            else:
                subset_sae = None

            instance.model = FeatureTopicModel(
                num_features=instance.config.num_features,
                num_topics=instance.config.num_topics,
                hidden_dim=instance.config.hidden_dim,
                dropout=instance.config.dropout,
                decoder_dropout=instance.config.decoder_dropout,
                kl_weight=instance.config.kl_weight,
                num_mc_samples=instance.config.num_mc_samples,
                prior_method=instance.config.prior_method,
                entropy_penalty_weight=instance.config.entropy_penalty_weight,
                sparsity_penalty_weight=instance.config.sparsity_penalty_weight,
                orthogonality_penalty_weight=instance.config.orthogonality_penalty_weight,
                orthogonality_margin=instance.config.orthogonality_margin,
                sample_beta=instance.config.sample_beta,
                sample_theta=instance.config.sample_theta,
                beta_prior_std=instance.config.beta_prior_std,
                use_mean_normalization=instance.config.use_mean_normalization,
                use_sae_encoder=instance.config.use_sae_encoder,
                min_annealing_scale=instance.config.min_annealing_scale,
                max_annealing_scale=instance.config.max_annealing_scale,
                scale_annealing_epochs=instance.config.scale_annealing_epochs,
                use_xavier_init=instance.config.use_xavier_init,
                use_dvae_encoder_bn=instance.config.use_dvae_encoder_bn,
                use_decoder_bn=instance.config.use_decoder_bn,
                use_map_estimate_beta=instance.config.use_map_estimate_beta,
                use_dirichlet_hyper_prior=instance.config.use_dirichlet_hyper_prior,
                subset_sae=subset_sae,  # Pass the subset_sae to the model
            )
            instance.model.load_state_dict(data["state_dict"])

        return instance

    @override
    def fit(
        self,
        corpus_dataset: CorpusDataset,
        corpus_valid_dataset: Optional[CorpusDataset] = None,
        num_epochs: int = 100,
        batch_size: int = 256,
        learning_rate: float = 0.01,
        filtered_feature_ids_dict: Optional[dict[str, SAEFilteredFeatureIds]] = None,
        activations_config: Optional[dict[str, Any]] = None,
        weight_decay: float = 1e-5,
        checkpoint_dir: Optional[Union[str, Path]] = None,
        use_wandb: bool = False,
        wandb_project: str = "mtm_saetm_bernoulli",
        run_name: Optional[str] = None,
        scheduler_type: Optional[str] = None,
        early_stopping_patience: int = 10,
        gradient_clip: float = 0.5,
        seed: Optional[int] = 123,
        feature_key: str = "sae_activations",
        discrete_quantile: float = 0.9,
        two_phase_training: bool = False,
        track_images_every: int = 20,  # Track images every 20 epochs
        max_topics_to_track: int = 20,  # Maximum number of topics to include in visualizations
        verbose: bool = True,
        soup_nuts_dir: Optional[Union[str, Path]] = None,
    ):
        """
        Train the topic model on the given dataset.

        Args:
            corpus_dataset (CorpusDataset): The dataset to train the model on.
            corpus_valid_dataset (CorpusDataset): The validation dataset for early stopping.
            num_epochs (int): Number of training epochs.
            batch_size (int): Batch size for training.
            learning_rate (float): Learning rate for optimization.
            filtered_feature_ids_dict (Optional[dict[str, SAEFilteredFeatureIds]], optional): Dictionary of filtered feature IDs. Defaults to None.
            activations_config (Optional[dict[str, Any]], optional): Configuration for activations. Defaults to None.
            weight_decay (float, optional): Weight decay for regularization. Defaults to 1e-5.
            checkpoint_dir (Optional[Union[str, Path]], optional): Directory to save checkpoints. Defaults to None.
            use_wandb (bool, optional): Whether to use Weights & Biases for logging. Defaults to False.
            wandb_project (str, optional): W&B project name. Defaults to "mtm_saetm_bernoulli".
            run_name (Optional[str], optional): Name for the training run. Defaults to None.
            scheduler_type (Optional[str], optional): Type of learning rate scheduler. Defaults to None.
            early_stopping_patience (int, optional): Patience for early stopping. Defaults to 10.
            gradient_clip (float, optional): Maximum gradient norm. Defaults to 0.5.
            seed (Optional[int], optional): Random seed for reproducibility. Defaults to None.
            feature_key (str, optional): Key for the feature in the dataset. Defaults to "sae_activations".
            discrete_quantile (float, optional): Quantile threshold for discrete activations. Defaults to 0.9.
            two_phase_training (bool, optional): Whether to use two-phase training. Defaults to True.
        """
        # Set random seed if provided
        if seed is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        # Get device
        device = get_best_device()

        # Always use sae_activations_sum_discrete
        feature_key = "sae_activations_sum_discrete"

        # Store the activations_config for later use when deserializing the model
        self.activations_config = activations_config

        activations_kwargs = get_activations_kwargs(activations_config, feature_key)
        self.sae_activations = SAEActivationsSumDiscrete(
            quantile=discrete_quantile,
            device=device,
            return_lengths=True,
            **activations_kwargs,
        )

        dataset_with_features = corpus_dataset.with_feature(feature_key, self.sae_activations)

        if filtered_feature_ids_dict is not None:
            for key, feature in filtered_feature_ids_dict.items():
                if isinstance(feature, SAEFilteredFeatureIdsByCorpus):
                    feature.set_sae_activations(self.sae_activations)

                dataset_with_features = dataset_with_features.with_feature(
                    f"filtered_ids/{key}", feature
                )

        dataset_with_features.precompute_features()

        # Get first sample to determine dimensions
        sample_data = dataset_with_features[0][feature_key]
        # SAEActivationsSumDiscrete returns a tuple (features, length)
        features, _ = sample_data if isinstance(sample_data, tuple) else (sample_data, None)
        dim_activations = features.shape[0]

        feature_ids = set(range(dim_activations))

        if filtered_feature_ids_dict is not None:
            for feature in filtered_feature_ids_dict.values():
                feature_ids &= set(feature.feature_ids)

        self.config.num_features = len(feature_ids)
        self.vocabulary_path = get_vocab_path(activations_config)
        self.feature_ids = list(sorted(feature_ids))

        # Load the original SAE
        original_sae = load_sparse_autoencoder(
            activations_config["hf_repo_id"], activations_config["hf_filename"]
        )

        # Create a subset SAE that only uses the filtered features
        subset_sae = SubsetSAE(original_sae, self.feature_ids)

        # Get all train document features and lengths
        all_features = []
        all_lengths = []

        for i in range(len(dataset_with_features)):
            # This should return a 2D tuple with (sum_sae_activations, lengths)
            data = dataset_with_features[i][feature_key]
            features, length = (
                data if isinstance(data, tuple) else (data, torch.tensor(data.shape[0]))
            )

            # If we have filtered feature IDs, select only those
            if self.feature_ids is not None:
                features = features[self.feature_ids]

            all_features.append(features)
            all_lengths.append(length)

        train_feature_counts = torch.stack(all_features)
        train_doc_lengths = torch.stack(all_lengths)

        # Store the full dataset for later use in predict_topics and metrics computation
        self._counts = train_feature_counts.clone()
        self._lengths = train_doc_lengths.clone()

        # Prepare validation data based on configuration
        validation_data, train_feature_counts_subset, train_doc_lengths_subset = (
            _prepare_validation_data(
                train_feature_counts=train_feature_counts,
                train_doc_lengths=train_doc_lengths,
                corpus_valid_dataset=corpus_valid_dataset,
                use_validation=self.config.use_validation,
                feature_key=feature_key,
                feature_ids=self.feature_ids,
                discrete_quantile=discrete_quantile,
                activations_kwargs=activations_kwargs,
                device=device,
                seed=seed,
            )
        )

        # Use the subset for training, but keep the full dataset in self._counts and self._lengths
        train_feature_counts = train_feature_counts_subset
        train_doc_lengths = train_doc_lengths_subset

        # Print shapes for debugging
        print("Train feature counts shape:", train_feature_counts.shape)
        if validation_data.has_validation:
            print("Valid feature counts shape:", validation_data.feature_counts.shape)

        # Reserve a fixed set of documents for visualization
        viz_docs = None
        if track_images_every > 0 and validation_data.has_validation:
            # Use a fixed seed for consistent document selection
            viz_rng = torch.Generator()
            viz_rng.manual_seed(42)  # Use a fixed seed for visualization docs

            # Select a small number of documents from validation set for visualization
            num_viz_docs = min(10, validation_data.feature_counts.size(0))
            viz_indices = torch.randperm(
                validation_data.feature_counts.size(0), generator=viz_rng
            )[:num_viz_docs]

            # Make sure all tensors are on CPU for indexing, then move to device
            viz_docs = {
                "feature_counts": validation_data.feature_counts[viz_indices].to(device),
                "doc_lengths": validation_data.doc_lengths[viz_indices].to(device),
                "indices": viz_indices,  # Keep indices on CPU
            }

        # Initialize the model using config and pass the subset_sae
        self.model = FeatureTopicModel(
            num_features=self.config.num_features,
            num_topics=self.config.num_topics,
            hidden_dim=self.config.hidden_dim,
            dropout=self.config.dropout,
            decoder_dropout=self.config.decoder_dropout,
            kl_weight=self.config.kl_weight,
            kl_warmup_period=self.config.kl_warmup_period,
            num_mc_samples=self.config.num_mc_samples,
            prior_method=self.config.prior_method,
            entropy_penalty_weight=self.config.entropy_penalty_weight,
            sparsity_penalty_weight=self.config.sparsity_penalty_weight,
            orthogonality_penalty_weight=self.config.orthogonality_penalty_weight,
            orthogonality_margin=self.config.orthogonality_margin,
            sample_beta=self.config.sample_beta,
            sample_theta=self.config.sample_theta,
            beta_prior_std=self.config.beta_prior_std,
            use_mean_normalization=self.config.use_mean_normalization,
            use_sae_encoder=self.config.use_sae_encoder,
            min_annealing_scale=self.config.min_annealing_scale,
            max_annealing_scale=self.config.max_annealing_scale,
            scale_annealing_epochs=self.config.scale_annealing_epochs,
            use_xavier_init=self.config.use_xavier_init,
            use_dvae_encoder_bn=self.config.use_dvae_encoder_bn,
            use_decoder_bn=self.config.use_decoder_bn,
            use_map_estimate_beta=self.config.use_map_estimate_beta,
            use_dirichlet_hyper_prior=self.config.use_dirichlet_hyper_prior,
            use_post_sae_scale=self.config.use_post_sae_scale,
            subset_sae=subset_sae,  # Pass the subset_sae to the model
        )

        # Set up W&B logging if requested
        if use_wandb:
            if wandb.run is not None:
                wandb.finish()

            if run_name is None:
                run_name = generate_name()

            logger = WandbLogger(project=wandb_project, name=run_name)
            # Log all hyperparameters to wandb
            logger.log_hyperparams(
                {
                    # Model configuration parameters
                    "num_topics": self.config.num_topics,
                    "num_features": self.config.num_features,
                    "hidden_dim": self.config.hidden_dim,
                    "dropout": self.config.dropout,
                    "decoder_dropout": self.config.decoder_dropout,
                    "kl_weight": self.config.kl_weight,
                    "kl_warmup_period": self.config.kl_warmup_period,
                    "num_mc_samples": self.config.num_mc_samples,
                    "use_xavier_init": self.config.use_xavier_init,
                    "use_dvae_encoder_bn": self.config.use_dvae_encoder_bn,
                    "use_decoder_bn": self.config.use_decoder_bn,
                    "use_map_estimate_beta": self.config.use_map_estimate_beta,
                    "prior_method": self.config.prior_method,
                    "entropy_penalty_weight": self.config.entropy_penalty_weight,
                    "sparsity_penalty_weight": self.config.sparsity_penalty_weight,
                    "orthogonality_penalty_weight": self.config.orthogonality_penalty_weight,
                    "orthogonality_margin": self.config.orthogonality_margin,
                    "sample_beta": self.config.sample_beta,
                    "sample_theta": self.config.sample_theta,
                    "beta_prior_std": self.config.beta_prior_std,
                    "use_mean_normalization": self.config.use_mean_normalization,
                    "use_sae_encoder": self.config.use_sae_encoder,
                    "min_annealing_scale": self.config.min_annealing_scale,
                    "max_annealing_scale": self.config.max_annealing_scale,
                    "scale_annealing_epochs": self.config.scale_annealing_epochs,
                    "use_dirichlet_hyper_prior": self.config.use_dirichlet_hyper_prior,
                    # Training parameters
                    "num_epochs": num_epochs,
                    "batch_size": batch_size,
                    "learning_rate": learning_rate,
                    "weight_decay": weight_decay,
                    "scheduler_type": scheduler_type,
                    "early_stopping_patience": early_stopping_patience,
                    "gradient_clip": gradient_clip,
                    "seed": seed,
                    "discrete_quantile": discrete_quantile,
                    "two_phase_training": two_phase_training,
                    "track_images_every": track_images_every,
                    "max_topics_to_track": max_topics_to_track,
                }
            )

            # Save code to wandb for reproducibility
            wandb.run.log_code("src", include_fn=lambda path: path.endswith(".py"))

            if filtered_feature_ids_dict is not None:
                log_feature_ids_and_config(logger, self.feature_ids, filtered_feature_ids_dict)

        if two_phase_training:
            init_state = deepcopy(self.model.state_dict())
        else:
            init_state = None

        # Phase 1: Train the model with validation set for early stopping
        print("Phase 1: Training with validation set for early stopping...")
        (
            train_losses,
            train_log_likelihoods,
            train_kl_divergences,
            train_topic_diversities,
            train_doc_entropies,
            train_word_diversities,
            train_near_zero_thetas_10,
            train_near_zero_thetas_100,
            val_losses,
            val_log_likelihoods,
            val_kl_divergences,
            val_topic_diversities,
            val_doc_entropies,
            val_word_diversities,
            best_model_state,
            best_model_epoch,
        ) = train_model(
            model=self.model,
            train_feature_counts=train_feature_counts,
            train_doc_lengths=train_doc_lengths,
            val_feature_counts=validation_data.feature_counts,
            val_doc_lengths=validation_data.doc_lengths,
            num_epochs=num_epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            device=device,
            scheduler_type=scheduler_type,
            gradient_clip=gradient_clip,
            early_stopping_patience=early_stopping_patience
            if validation_data.has_validation
            else None,
            return_best_model=not two_phase_training,
            logger=logger if (use_wandb and not two_phase_training) else None,
            seed=seed,  # Pass the seed parameter to train_model
            track_images_every=track_images_every,  # Track images every N epochs
            max_topics_to_track=max_topics_to_track,  # Maximum number of topics to include in visualizations
            viz_docs=viz_docs,  # Pass the fixed set of documents for visualization
        )

        # Phase 2: Train on full dataset if two_phase_training is enabled
        if two_phase_training and best_model_epoch > 0:
            # Calculate number of epochs for phase 2 (1.1 times the epochs used in phase 1)
            phase2_epochs = int(best_model_epoch * 1.1)
            print(f"Phase 2: Training on full dataset for {phase2_epochs} epochs...")

            # Re-initialize the model from the initial state
            self.model.load_state_dict(init_state)

            # Combine training and validation data
            full_feature_counts = self._counts
            full_doc_lengths = self._lengths
            print("Full feature counts shape:", full_feature_counts.shape)

            # Train on full dataset without validation
            (
                phase2_train_losses,
                phase2_train_log_likelihoods,
                phase2_train_kl_divergences,
                phase2_train_topic_diversities,
                phase2_train_doc_entropies,
                phase2_train_word_diversities,
                phase2_train_near_zero_thetas_10,
                phase2_train_near_zero_thetas_100,
                _,  # No validation losses
                _,  # No validation log likelihoods
                _,  # No validation KL divergences
                _,  # No validation topic diversities
                _,  # No validation doc entropies
                _,  # No validation word diversities
                best_model_state,
                phase2_best_model_epoch,
            ) = train_model(
                model=self.model,
                train_feature_counts=full_feature_counts,
                train_doc_lengths=full_doc_lengths,
                val_feature_counts=None,  # No validation in phase 2
                val_doc_lengths=None,  # No validation in phase 2
                num_epochs=phase2_epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                weight_decay=weight_decay,
                device=device,
                scheduler_type=scheduler_type,
                gradient_clip=gradient_clip,
                early_stopping_patience=None,  # No early stopping in phase 2
                return_best_model=True,
                logger=logger if use_wandb else None,
                seed=seed,  # Pass the seed parameter to train_model
                track_images_every=track_images_every,  # Track images every N epochs
                max_topics_to_track=max_topics_to_track,  # Maximum number of topics to include in visualizations
                viz_docs=viz_docs,  # Pass the fixed set of documents for visualization
            )

            # Append phase 2 metrics to the training metrics
            train_losses.extend(phase2_train_losses)
            train_log_likelihoods.extend(phase2_train_log_likelihoods)
            train_kl_divergences.extend(phase2_train_kl_divergences)
            train_topic_diversities.extend(phase2_train_topic_diversities)
            train_doc_entropies.extend(phase2_train_doc_entropies)
            train_word_diversities.extend(phase2_train_word_diversities)
            train_near_zero_thetas_10.extend(phase2_train_near_zero_thetas_10)
            train_near_zero_thetas_100.extend(phase2_train_near_zero_thetas_100)

        # Metrics are now logged in real-time during training, so we don't need to log them again here
        # Load the best model state from either phase 1 or phase 2
        self.model.load_state_dict(best_model_state)

        # Calculate and log topic quality metrics at the end of training if wandb is enabled
        if use_wandb:
            # Get the topic-word matrix for metrics calculation
            topic_word_matrix = self.predict_topic_vocab_distributions()

            # Compute topic coherence
            topic_coherence = compute_topic_coherence(topic_word_matrix, self._counts)
            wandb.log({"final_topic_coherence": topic_coherence})

            # Compute topic diversity
            topic_diversity = compute_topic_diversity(topic_word_matrix)
            wandb.log({"final_topic_diversity": topic_diversity})

            # Compute combined topic quality score
            topic_quality = topic_coherence * topic_diversity
            wandb.log({"final_topic_quality": topic_quality})

            print(f"Final topic coherence: {topic_coherence:.4f}")
            print(f"Final topic diversity: {topic_diversity:.4f}")
            print(f"Final topic quality: {topic_quality:.4f}")

        # Print the learned alpha parameters if using Dirichlet prior with hyper-prior
        self.print_dirichlet_alpha_params()

        # Save checkpoint if requested
        if checkpoint_dir is not None:
            if isinstance(checkpoint_dir, str):
                checkpoint_dir = Path(checkpoint_dir)

            if run_name is None:
                run_name = generate_name()

            run_dir = checkpoint_dir / run_name
            run_dir.mkdir(parents=True, exist_ok=True)

            # Save model state
            torch.save(self.model.state_dict(), run_dir / "model.pt")

            # Save vocabulary if available
            if self.vocabulary_path is not None:
                shutil.copy(self.vocabulary_path, run_dir / "vocabulary.json")

            # Save feature IDs
            if self.feature_ids is not None:
                save_feature_ids(self.feature_ids, run_dir)

            # Save model configuration with all hyperparameters
            config_dict = self.config.to_dict()
            # Add discrete_quantile which is not part of the config
            config_dict["discrete_quantile"] = discrete_quantile
            torch.save(config_dict, run_dir / "config.pt")

            # Save activations_config for SAE loading
            if hasattr(self, "activations_config") and self.activations_config is not None:
                torch.save(self.activations_config, run_dir / "activations_config.pt")

            # Compute and save document-topic distributions for the FULL dataset
            # This ensures that when predict_topics() is called later, it returns distributions
            # for all documents, not just the training subset
            doc_topic_distributions = (
                self.get_topic_proportions(self._counts, self._lengths).detach().cpu().numpy()
            )
            self._doc_topic_distributions = doc_topic_distributions
            np.save(run_dir / "doc_topic_distributions.npy", doc_topic_distributions)

            # Save topics
            save_topics(self, run_dir)

    @classmethod
    @override
    def load_checkpointed_model(
        cls,
        checkpoint_dir: Union[str, Path],
        run_name: str,
        map_location: Optional[Union[str, torch.device]] = None,
    ) -> "SAETMBernoulliModel":
        """
        Load a trained model from a checkpoint.

        Args:
            checkpoint_dir (Union[str, Path]): Directory containing the checkpoint.
            run_name (str): Name of the run to load.
            map_location (Optional[Union[str, torch.device]], optional): Device to map the model to. Defaults to None.

        Returns:
            SAETMBernoulliModel: The loaded model.
        """
        if isinstance(checkpoint_dir, str):
            checkpoint_dir = Path(checkpoint_dir)

        run_dir = checkpoint_dir / run_name

        # Load model configuration
        config = torch.load(run_dir / "config.pt", map_location=map_location)

        # Create model instance with all hyperparameters from config
        instance = cls(
            num_topics=config["num_topics"],
            num_features=config["num_features"],
            hidden_dim=config["hidden_dim"],
            dropout=config["dropout"],
            decoder_dropout=config.get("decoder_dropout", 0.0),
            kl_weight=config["kl_weight"],
            num_mc_samples=config["num_mc_samples"],
            prior_method=config.get(
                "prior_method", "normal"
            ),  # Default to "normal" for backward compatibility
            entropy_penalty_weight=config.get("entropy_penalty_weight", 0.0),
            sparsity_penalty_weight=config.get("sparsity_penalty_weight", 0.0),
            orthogonality_penalty_weight=config.get("orthogonality_penalty_weight", 0.0),
            orthogonality_margin=config.get("orthogonality_margin", 0.0),
            sample_beta=config.get("sample_beta", True),
            sample_theta=config.get("sample_theta", True),
            beta_prior_std=config.get("beta_prior_std", 1.0),
            use_mean_normalization=config.get("use_mean_normalization", False),
            use_sae_encoder=config.get("use_sae_encoder", False),
            min_annealing_scale=config.get("min_annealing_scale", 0.1),
            max_annealing_scale=config.get("max_annealing_scale", 5.0),
            scale_annealing_epochs=config.get("scale_annealing_epochs", 100),
            use_xavier_init=config.get("use_xavier_init", False),
            use_dvae_encoder_bn=config.get("use_dvae_encoder_bn", False),
            use_decoder_bn=config.get("use_decoder_bn", True),
            use_map_estimate_beta=config.get("use_map_estimate_beta", False),
            use_dirichlet_hyper_prior=config.get("use_dirichlet_hyper_prior", False),
            use_validation=config.get("use_validation", True),
        )

        # Load feature IDs
        instance.feature_ids = load_feature_ids(run_dir)
        instance.run_dir = run_dir

        # Load vocabulary path
        instance.vocabulary_path = run_dir / "vocabulary.json"

        # Load activations config
        activations_config = torch.load(
            run_dir / "activations_config.pt", map_location=map_location
        )
        instance.activations_config = activations_config

        # Load the original SAE
        original_sae = load_sparse_autoencoder(
            activations_config["hf_repo_id"], activations_config["hf_filename"]
        )

        # Create a subset SAE that only uses the filtered features
        subset_sae = SubsetSAE(original_sae, instance.feature_ids)

        # Initialize and load model state using config
        instance.model = FeatureTopicModel(
            num_features=instance.config.num_features,
            num_topics=instance.config.num_topics,
            hidden_dim=instance.config.hidden_dim,
            dropout=instance.config.dropout,
            decoder_dropout=instance.config.decoder_dropout,
            kl_weight=instance.config.kl_weight,
            num_mc_samples=instance.config.num_mc_samples,
            prior_method=instance.config.prior_method,
            entropy_penalty_weight=instance.config.entropy_penalty_weight,
            sparsity_penalty_weight=instance.config.sparsity_penalty_weight,
            orthogonality_penalty_weight=instance.config.orthogonality_penalty_weight,
            orthogonality_margin=instance.config.orthogonality_margin,
            sample_beta=instance.config.sample_beta,
            sample_theta=instance.config.sample_theta,
            beta_prior_std=instance.config.beta_prior_std,
            use_mean_normalization=instance.config.use_mean_normalization,
            use_sae_encoder=instance.config.use_sae_encoder,
            min_annealing_scale=instance.config.min_annealing_scale,
            max_annealing_scale=instance.config.max_annealing_scale,
            scale_annealing_epochs=instance.config.scale_annealing_epochs,
            use_xavier_init=instance.config.use_xavier_init,
            use_dvae_encoder_bn=instance.config.use_dvae_encoder_bn,
            use_decoder_bn=instance.config.use_decoder_bn,
            use_map_estimate_beta=instance.config.use_map_estimate_beta,
            use_dirichlet_hyper_prior=instance.config.use_dirichlet_hyper_prior,
            use_post_sae_scale=instance.config.use_post_sae_scale,
            subset_sae=subset_sae,  # Pass the subset_sae to the model
        )
        instance.model.load_state_dict(
            torch.load(run_dir / "model.pt", map_location=map_location)
        )

        # Load document-topic distributions if available
        if (run_dir / "doc_topic_distributions.npy").exists():
            instance._doc_topic_distributions = np.load(
                run_dir / "doc_topic_distributions.npy"
            )

        # Print the learned alpha parameters if using Dirichlet prior with hyper-prior
        # instance.print_dirichlet_alpha_params()
        print(f"Model loaded successfully from {run_dir}")

        return instance

    @override
    def predict_topic_vocab_distributions(
        self,
    ) -> torch.Tensor:
        """
        Predict the vocabulary distribution for each topic.

        Returns:
            torch.Tensor: Topic-feature probability matrix [num_topics, num_features].
        """
        if self.model is None:
            raise ValueError("Model not trained yet. Please call `fit` first.")

        return self.model.get_topic_feature_matrix()

    @override
    def predict_topics(
        self,
        rescale_by_contribution: bool = True,
    ) -> torch.Tensor:
        """
        Predict the topic distribution for each document.

        Returns:
            torch.Tensor: Document-topic proportion matrix [num_docs, num_topics].
        """
        if self.model is None:
            raise ValueError("Model not trained yet. Please call `fit` first.")

        # If we have pre-computed document-topic distributions, return them
        if self._doc_topic_distributions is not None:
            doc_topic_distributions = torch.tensor(self._doc_topic_distributions)

        # Otherwise, compute them from the document features
        elif self._counts is None or self._lengths is None:
            raise ValueError("No document features available. Please call `fit` first.")

        else:
            doc_topic_distributions = self.get_topic_proportions(
                self._counts, self._lengths
            ).cpu()

        if rescale_by_contribution:
            topic_vocab_distributions = self.predict_topic_vocab_distributions().cpu()
            doc_feature_probabilities = (
                doc_topic_distributions @ topic_vocab_distributions
            )  # [num_docs, num_features]
            rescaled_doc_topic_distributions = (
                doc_topic_distributions
                * topic_vocab_distributions.sum(dim=1)
                / doc_feature_probabilities.sum(dim=1, keepdim=True)
            )  # [num_docs, num_topics]

            return rescaled_doc_topic_distributions
        else:
            return doc_topic_distributions

    def print_dirichlet_alpha_params(self) -> None:
        """
        Print the learned alpha parameters for the Dirichlet prior if using a hyper-prior.

        This method checks if the model is using a Dirichlet prior with a hyper-prior,
        and if so, prints the learned alpha parameters (passed through softmax)
        sorted from largest to smallest.
        """
        if self.model is None:
            print("Model not trained yet. Please call `fit` first.")
            return

        # Check if using Dirichlet prior with hyper-prior
        if (
            hasattr(self.model.encoder, "prior_method")
            and self.model.encoder.prior_method == "dirichlet"
            and hasattr(self.model.encoder, "use_dirichlet_hyper_prior")
            and self.model.encoder.use_dirichlet_hyper_prior
        ):
            # Get the alpha parameters
            if hasattr(self.model.encoder, "alpha_params"):
                # Apply softplus to ensure alpha parameters are positive
                alpha_params = (
                    torch.nn.functional.softplus(self.model.encoder.alpha_params.detach())
                    + 1e-6
                )

                # Sort from largest to smallest
                sorted_values, sorted_indices = torch.sort(alpha_params, descending=True)

                print("\n" + "=" * 50)
                print("DIRICHLET ALPHA PARAMETERS (SORTED):")
                print("=" * 50)

                # Print each parameter with its topic number
                for i, (idx, value) in enumerate(
                    zip(sorted_indices.cpu().numpy(), sorted_values.cpu().numpy())
                ):
                    print(f"Topic {idx:3d}: {value:.6f}")

                print("=" * 50 + "\n")
            else:
                print("Alpha parameters not found in the encoder.")
        else:
            print("Model is not using a Dirichlet prior with hyper-prior.")

    def get_topic_proportions(
        self, feature_counts: torch.Tensor, doc_lengths: torch.Tensor, num_samples: int = 0
    ) -> torch.Tensor:
        """
        Get topic proportions for the given documents.

        Args:
            feature_counts (torch.Tensor): Document-feature count matrix.
            doc_lengths (torch.Tensor): Document lengths.
            num_samples (int, optional): Number of Monte Carlo samples. Defaults to 0.

        Returns:
            torch.Tensor: Document-topic proportion matrix [num_docs, num_topics].
        """
        if self.model is None:
            raise ValueError("Model not trained yet. Please call `fit` first.")

        # Ensure tensors are on the same device as the model
        device = next(self.model.parameters()).device
        feature_counts = feature_counts.to(device)
        doc_lengths = doc_lengths.to(device)

        # return self.model.get_max_topic_influence(feature_counts, doc_lengths)
        return self.model.get_topic_proportions(
            feature_counts, doc_lengths, num_samples=num_samples
        )

    @override
    def display_topics(self, *, top_k: int = 10) -> None:
        """
        Display the learned topics in human-readable format.

        Args:
            top_k (int, optional): Number of top features to display for each topic. Defaults to 10.
        """
        interpreter = self._get_topic_interpreter(top_k)
        # Only pass topic_summaries if they exist and have content
        summaries_to_pass = (
            self.topic_summaries
            if self.topic_summaries and len(self.topic_summaries) > 0
            else None
        )
        interpreter.display_topics(summaries_to_pass)

    @override
    def get_topic_descriptions(self, top_k: int = 10) -> list[list[str]]:
        """
        Get the top features for each topic.

        Args:
            top_k (int, optional): Number of top features to return for each topic. Defaults to 10.

        Returns:
            list[list[str]]: List of lists of top features for each topic.
        """
        return self._get_topic_interpreter(top_k).interpreted_topics

    @override
    def _get_topic_interpreter(self, top_k: int = 10) -> DetailedTopicInterpreter:
        """
        Get the topic interpreter for the model.

        Args:
            top_k (int, optional): Number of top features to return for each topic. Defaults to 10.

        Returns:
            NaiveTopicInterpreter: Topic interpreter for the model.
        """
        if self.model is None:
            raise ValueError("Model not trained yet. Please call `fit` first.")

        # Grab extra top values if we have intrusion indices to filter.
        if self._intrusion_top_indices_to_filter is not None:
            max_num_intrusions = max(
                len(v) for v in self._intrusion_top_indices_to_filter.values()
            )
        else:
            max_num_intrusions = 0

        # Get topic-feature matrix
        topic_feature_matrix = self.model.get_topic_feature_matrix()

        top_values, top_model_indices = torch.topk(
            topic_feature_matrix, top_k + max_num_intrusions
        )
        feature_ids = torch.tensor(self.feature_ids, device=topic_feature_matrix.device)
        top_feature_indices = feature_ids[top_model_indices]

        return DetailedTopicInterpreter(
            top_k,
            top_values.cpu().numpy(),
            top_feature_indices.cpu().numpy(),
            self.vocabulary_path,
            self._intrusion_top_indices_to_filter,
        )

    @property
    def num_topics(self) -> int:
        """
        Get the number of topics.

        Note: This property is provided for backward compatibility with code that
        expects to access model.num_topics directly. New code should use
        model.config.num_topics instead.

        Returns:
            int: Number of topics.
        """
        return self.config.num_topics
