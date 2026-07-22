"""
MFASTopic Model.

This module implements a modified version of FASTopic that uses SAE activations
for both count matrices and document embeddings. It inherits from TopicModelABC
and uses the core _fastopic.py implementation.
"""

import gc
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import wandb
from names_generator import generate_name
from tqdm import tqdm
from typing_extensions import override

from mechanistic_topic_models.dataset import CorpusDataset
from mechanistic_topic_models.features.sae_activations_mean import (
    SAEActivationsMean,
)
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
from mechanistic_topic_models.topic_models.m_fastopic._embedding_modes import (
    create_embedding_mode,
)
from mechanistic_topic_models.topic_models.m_fastopic._fastopic import fastopic
from mechanistic_topic_models.topic_models.m_fastopic._utils import (
    assert_fitted,
    check_fitted,
)
from mechanistic_topic_models.topic_models.m_fastopic.logging_utils import (
    get_logger,
    set_level,
)
from mechanistic_topic_models.topic_models.m_fastopic.train import train_model
from mechanistic_topic_models.topic_models.topic_model_abc import TopicModelABC
from mechanistic_topic_models.utilities.model_utilities import (
    get_activations_kwargs,
    get_vocab_path,
    load_feature_ids,
    save_feature_ids,
    save_topics,
)
from mechanistic_topic_models.utilities.utils import (
    compute_topic_coherence,
    compute_topic_diversity,
)

# Feature keys
FEATURE_KEY_DISCRETE = "sae_activations_sum_discrete"
FEATURE_KEY_MEAN = "sae_activations_mean"

# Set up logger
logger = get_logger("MFASTopic", "WARNING")


class MFASTopic(TopicModelABC):
    """
    Neural topic model that uses Sparse Autoencoder (SAE) features for interpretable topic modeling.

    MFASTopic combines the interpretability of traditional topic models with the power of neural
    representations. It uses SAE activations to create both discrete count matrices (for topic
    discovery) and continuous embeddings (for document representation), enabling more nuanced
    and semantically rich topic modeling.

    Workflow:
        1. Extract SAE activations from your corpus
        2. Create discrete counts for topic modeling
        3. Generate continuous embeddings for document representation
        4. Train using optimal transport between documents, topics, and features

    Attributes:
        num_topics (int): Number of discovered topics.
        embedding_mode_name (str): Type of embedding used ('continuous' or 'probabilistic').
        feature_ids (list): SAE features used by the model after filtering.
        beta (torch.Tensor): Topic-feature distribution matrix.
        train_theta (torch.Tensor): Document-topic distribution matrix.

    Example:
        >>> # Basic usage
        >>> model = MFASTopic(num_topics=10)
        >>> model.fit(corpus_dataset, activations_config=sae_config)
        >>> topics = model.get_topic_descriptions()

        >>> # Advanced usage with feature filtering
        >>> model = MFASTopic(
        ...     num_topics=20,
        ...     embedding_mode="continuous",
        ...     continuous_use_full_embedding=True
        ... )
        >>> model.fit(corpus_dataset, filtered_feature_ids_dict=filters)
    """

    def __init__(
        self,
        num_topics: int,
        num_top_words: int = 15,
        device: Optional[str] = None,
        DT_alpha: float = 3.0,
        TW_alpha: float = 2.0,
        theta_temp: float = 1.0,
        sinkhorn_stop_threshold: float = 1e-4,
        verbose: bool = False,
        log_interval: int = 10,
        num_documents: Optional[int] = None,
        embedding_mode: str = "continuous",
        continuous_normalize_embeddings: bool = True,
        continuous_use_counts_for_embeddings: bool = True,
        continuous_init_sae_embeddings: bool = True,
        continuous_fix_word_embeddings: bool = False,
        continuous_use_full_embedding: bool = False,
        continuous_use_sentence_embeddings: bool = False,
    ):
        """
        Initialize the MFASTopic model.

        Core Parameters:
            num_topics (int): Number of topics to discover. Choose based on your corpus size and
                             expected topic granularity (e.g., 10-50 for small corpora, 50-200 for large).
            num_top_words (int): Number of top features to display per topic. Higher values show
                                more features but may include noise. Default: 15.
            device (str, optional): Computing device ('cpu', 'cuda', or None for auto-detection).
                                   GPU recommended for large datasets. Default: None.
            verbose (bool): Enable detailed logging and progress bars. Useful for debugging
                           and monitoring training progress. Default: False.

        Optimal Transport Parameters (Control Topic Quality):
            DT_alpha (float): Document-topic regularization strength. Controls how "spread out"
                             documents can be across topics:
                             - Higher values (5.0+): Force documents to use fewer topics (sharper)
                             - Lower values (1.0-2.0): Allow documents to span many topics (smoother)
                             - Default 10.0 works well for most cases. Default: 10.0.
            TW_alpha (float): Topic-word regularization strength. Controls how "spread out"
                             topics can be across features:
                             - Higher values (5.0+): Force topics to use fewer features (more focused)
                             - Lower values (1.0-2.0): Allow topics to span many features (broader)
                             - Default 10.0 balances focus and coverage. Default: 10.0.
            theta_temp (float): Temperature for document-topic distribution computation. Controls
                               sharpness of topic assignments:
                               - Lower values (0.1-0.5): Sharp, confident topic assignments
                               - Higher values (2.0+): Smooth, uncertain topic assignments
                               - Default 1.0 provides balanced assignments. Default: 1.0.
            sinkhorn_stop_threshold (float): Convergence threshold for Sinkhorn algorithm iterations.
                                            Controls when the optimal transport computation stops:
                                            - Lower values (1e-6): More precise convergence, slower training
                                            - Higher values (1e-2): Faster convergence, less precise
                                            - Default 1e-4 balances speed and accuracy. Default: 1e-4.
            log_interval (int): Steps between training progress logs. Lower values provide
                               more frequent updates but may slow training. Default: 10.

        Embedding Mode (How Documents and Topics are Represented):
            embedding_mode (str): Fundamental choice of representation space:
                                 - "continuous": Documents and topics live in dense vector space
                                   in LLM. Better for semantic similarity and transfer learning.
                                   Recommended for most use cases.
                                 - "probabilistic": Documents and topics are probability distributions
                                   over features. More interpretable but less flexible.
                                 Default: "continuous".

        Continuous Mode Options (Only apply when embedding_mode="continuous"):
            The "continuous_" prefix indicates these parameters only affect continuous mode.

            continuous_normalize_embeddings (bool): Apply L2 normalization to document embeddings.
                                                    - True: All embeddings have unit length, emphasizing
                                                      direction over magnitude. Better for similarity tasks.
                                                    - False: Preserve embedding magnitudes. Better when
                                                      magnitude carries semantic meaning.
                                                    Default: True.
            continuous_use_counts_for_embeddings (bool): Choose input for document embeddings:
                                                         - True: Use discrete count vectors (how many times
                                                           each feature activated). More interpretable.
                                                         - False: Use mean activation vectors (average
                                                           activation strength). Often more informative.
                                                         Default: True.
            continuous_init_sae_embeddings (bool): Initialize word embeddings from SAE decoder weights:
                                                   - True: Start with pre-trained SAE knowledge.
                                                     Better when SAE is well-trained on similar data.
                                                   - False: Random initialization. Better for
                                                     domain adaptation or when SAE quality is uncertain.
                                                   Default: True.
            continuous_fix_word_embeddings (bool): Control word embedding learning:
                                                   - True: Freeze word embeddings during training.
                                                     Preserves pre-trained knowledge but less adaptive.
                                                   - False: Allow word embeddings to update.
                                                     More adaptive but may drift from original meanings.
                                                   Default: False.
            continuous_use_full_embedding (bool): Choose feature scope for embeddings:
                                                  - True: Use all SAE features for embeddings,
                                                    ignoring feature filtering. Richer representations.
                                                  - False: Use only filtered features for embeddings.
                                                    Consistent with topic modeling but potentially limited.
                                                  Default: True.
            continuous_use_sentence_embeddings (bool): Use sentence transformer embeddings instead of SAE:
                                                       - True: Generate document embeddings directly from text
                                                         using sentence transformers (all-MiniLM-L6-v2).
                                                         Bypasses SAE activations entirely.
                                                       - False: Use SAE-based embeddings (default behavior).
                                                       When True, the following options are ignored:
                                                       continuous_use_counts_for_embeddings,
                                                       continuous_init_sae_embeddings,
                                                       continuous_use_full_embedding.
                                                       Default: False.

        Advanced Options:
            num_documents (int, optional): Expected number of documents for memory optimization.
                                          Usually auto-detected. Default: None.
        """
        # Set device
        self.device = (
            "cuda" if device is None and torch.cuda.is_available() else device or "cpu"
        )

        # Model parameters
        self.num_topics = num_topics
        self.num_top_words = num_top_words
        self.num_documents = num_documents

        # Model state
        self.beta = None  # Topic-word distribution matrix
        self.train_theta = None  # Document-topic distribution matrix for training data
        self.vocabulary_path = None
        self.feature_ids = None
        self._topic_summaries = None
        self._doc_topic_distributions = None
        self._intrusion_top_indices_to_filter = None
        self._counts = None  # document-feature count matrix
        self._lengths = None  # number of tokens in each document
        self.activations_config = None

        # Store embedding mode parameters for later creation
        self.embedding_mode_name = embedding_mode
        self.embedding_mode_kwargs = {
            "continuous_normalize_embeddings": continuous_normalize_embeddings,
            "continuous_use_counts_for_embeddings": continuous_use_counts_for_embeddings,
            "continuous_init_sae_embeddings": continuous_init_sae_embeddings,
            "continuous_fix_word_embeddings": continuous_fix_word_embeddings,
            "continuous_use_full_embedding": continuous_use_full_embedding,
            "continuous_use_sentence_embeddings": continuous_use_sentence_embeddings,
        }

        # Model will be created in fit() after we have feature_ids and activations_config
        self.model = None
        self.embedding_mode_obj = None

        # Store model parameters for later use
        self.theta_temp = theta_temp
        self.DT_alpha = DT_alpha
        self.TW_alpha = TW_alpha
        self.sinkhorn_stop_threshold = sinkhorn_stop_threshold

        # Logging settings
        self.log_interval = log_interval
        self.verbose = verbose
        self._configure_logger()

    def _configure_logger(self) -> None:
        """Configure the logger based on verbosity setting."""
        if self.verbose:
            set_level(logger, "DEBUG")
        else:
            set_level(logger, "INFO")

        logger.info(f"Using device: {self.device}")
        logger.info(f"Initialized MFASTopic with {self.num_topics} topics")

    def _set_random_seed(self, seed: Optional[int]) -> None:
        """
        Set random seed for reproducibility.

        Args:
            seed (Optional[int]): Random seed to set. If None, no seed is set.
        """
        if seed is not None:
            logger.info(f"Setting random seed: {seed}")
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            np.random.seed(seed)

    def _prepare_dataset(
        self,
        corpus_dataset: CorpusDataset,
        feature_key: str,
        discrete_quantile: float,
        filtered_feature_ids_dict: Optional[Dict[str, SAEFilteredFeatureIds]] = None,
    ) -> Tuple[CorpusDataset, SAEActivationsSumDiscrete, SAEActivationsMean]:
        """
        Prepare the dataset with SAE activations and filtered feature IDs.

        Args:
            corpus_dataset (CorpusDataset): The dataset to prepare.
            feature_key (str): Key for the feature in the dataset.
            discrete_quantile (float): Quantile threshold for discrete activations.
            filtered_feature_ids_dict (Optional[Dict[str, SAEFilteredFeatureIds]]):
                Dictionary of filtered feature IDs.

        Returns:
            Tuple[CorpusDataset, SAEActivationsSumDiscrete, SAEActivationsMean]:
                The prepared dataset, discrete activations, and mean activations.
        """
        logger.info("Preparing dataset with SAE activations")

        # Set up SAE activations
        activations_kwargs = get_activations_kwargs(self.activations_config, feature_key)

        # Create both types of activations
        logger.debug(f"Creating SAE activations with quantile={discrete_quantile}")
        sae_activations_discrete = SAEActivationsSumDiscrete(
            quantile=discrete_quantile,
            device=self.device,
            return_lengths=True,
            **activations_kwargs,
        )

        sae_activations_mean = SAEActivationsMean(
            device=self.device,
            **activations_kwargs,
        )

        # Add both types of activations to dataset
        logger.debug("Adding activations to dataset")
        dataset_with_features = corpus_dataset.with_feature(
            FEATURE_KEY_DISCRETE, sae_activations_discrete
        )
        dataset_with_features = dataset_with_features.with_feature(
            FEATURE_KEY_MEAN, sae_activations_mean
        )

        # Add filtered feature IDs if provided
        if filtered_feature_ids_dict is not None:
            logger.info(f"Adding {len(filtered_feature_ids_dict)} filtered feature ID sets")
            for key, feature in filtered_feature_ids_dict.items():
                if isinstance(feature, SAEFilteredFeatureIdsByCorpus):
                    # Use the discrete activations for feature filtering
                    feature.set_sae_activations(sae_activations_discrete)
                dataset_with_features = dataset_with_features.with_feature(
                    f"filtered_ids/{key}", feature
                )

        logger.info("Precomputing features")
        dataset_with_features.precompute_features()

        return dataset_with_features, sae_activations_discrete, sae_activations_mean

    def _apply_feature_filtering(
        self,
        dim_activations: int,
        filtered_feature_ids_dict: Optional[Dict[str, SAEFilteredFeatureIds]] = None,
    ) -> List[int]:
        """
        Apply feature filtering to get the final set of feature IDs.

        Args:
            dim_activations (int): Total number of activations/features.
            filtered_feature_ids_dict (Optional[Dict[str, SAEFilteredFeatureIds]]):
                Dictionary of filtered feature IDs.

        Returns:
            List[int]: List of filtered feature IDs.
        """
        # Start with all features
        feature_ids = set(range(dim_activations))
        logger.debug(f"Starting with {len(feature_ids)} features")

        # Apply feature filtering if provided
        if filtered_feature_ids_dict is not None:
            for key, feature in filtered_feature_ids_dict.items():
                logger.debug(
                    f"Applying filter '{key}' with {len(feature.feature_ids)} features"
                )
                feature_ids &= set(feature.feature_ids)

        filtered_ids = list(sorted(feature_ids))
        logger.info(f"After filtering: {len(filtered_ids)} features remaining")
        return filtered_ids

    def _extract_features(
        self,
        dataset_with_features: CorpusDataset,
        feature_key: str,
        feature_ids: Optional[List[int]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Extract features from the dataset and apply feature filtering.

        Args:
            dataset_with_features (CorpusDataset): Dataset with precomputed features.
            feature_key (str): Key for the feature in the dataset.
            feature_ids (Optional[List[int]]): List of feature IDs to filter. If None, all features are used.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: Feature counts and document lengths.
        """
        logger.info("Extracting features from dataset")

        # Get first sample to determine dimensions
        sample_data = dataset_with_features[0][feature_key]
        # SAEActivationsSumDiscrete returns a tuple (features, length)
        features, _ = sample_data if isinstance(sample_data, tuple) else (sample_data, None)

        # Get all document features and lengths
        all_features = []
        all_lengths = []

        logger.debug(f"Processing {len(dataset_with_features)} documents")
        for i in range(len(dataset_with_features)):
            data = dataset_with_features[i][feature_key]
            features, length = (
                data if isinstance(data, tuple) else (data, torch.tensor(data.shape[0]))
            )

            # If we have filtered feature IDs, select only those
            if feature_ids is not None:
                features = features[feature_ids]

            all_features.append(features)
            all_lengths.append(length)

        # Stack features and lengths
        feature_counts = torch.stack(all_features)
        doc_lengths = torch.stack(all_lengths)

        # Store for later use
        self._counts = feature_counts.clone()
        self._lengths = doc_lengths.clone()

        logger.debug(
            f"Extracted features: shape={feature_counts.shape}, lengths shape={doc_lengths.shape}"
        )
        return feature_counts, doc_lengths

    def _setup_wandb(
        self,
        use_wandb: bool,
        wandb_project: str,
        run_name: Optional[str],
        num_steps: int,
        batch_size: int,
        learning_rate: float,
        seed: Optional[int],
        discrete_quantile: float,
    ) -> Optional[str]:
        """
        Set up Weights & Biases logging.

        Args:
            use_wandb (bool): Whether to use W&B logging.
            wandb_project (str): W&B project name.
            run_name (Optional[str]): Name for the run.
            num_steps (int): Number of training steps.
            batch_size (int): Batch size for training.
            learning_rate (float): Learning rate for optimization.
            seed (Optional[int]): Random seed for reproducibility.
            discrete_quantile (float): Quantile threshold for discrete activations.

        Returns:
            Optional[str]: The run name.
        """
        if not use_wandb:
            return run_name

        if wandb.run is not None:
            wandb.finish()

        if run_name is None:
            run_name = generate_name()

        wandb.init(project=wandb_project, name=run_name)
        wandb.config.update(
            {
                "num_topics": self.num_topics,
                "num_top_words": self.num_top_words,
                "num_steps": num_steps,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
                "seed": seed,
                "discrete_quantile": discrete_quantile,
                "num_features": len(self.feature_ids),
            }
        )

        return run_name

    def _log_topic_quality_metrics(self, use_wandb: bool) -> None:
        """
        Calculate and log topic quality metrics.

        Args:
            use_wandb (bool): Whether to use W&B logging.
        """
        if not use_wandb:
            return

        # Get the topic-word matrix for metrics calculation
        topic_word_matrix = self.predict_topic_vocab_distributions()

        # Compute topic coherence
        topic_coherence = compute_topic_coherence(topic_word_matrix, self._counts)
        wandb.log({"final_topic_coherence": topic_coherence})
        logger.info(f"Final topic coherence: {topic_coherence:.4f}")

        # Compute topic diversity
        topic_diversity = compute_topic_diversity(topic_word_matrix)
        wandb.log({"final_topic_diversity": topic_diversity})
        logger.info(f"Final topic coherence: {topic_coherence:.4f}")

        # Compute combined topic quality score
        topic_quality = topic_coherence * topic_diversity
        wandb.log({"final_topic_quality": topic_quality})
        logger.info(f"Final topic coherence: {topic_coherence:.4f}")

    def _save_checkpoint(
        self,
        checkpoint_dir: Union[str, Path],
        run_name: Optional[str],
        discrete_quantile: float,
    ) -> None:
        """
        Save model checkpoint to disk.

        This method saves all necessary model components to recreate the model later:
        - Model state dictionary
        - Vocabulary file
        - Feature IDs
        - Model configuration
        - Activations configuration
        - Document-topic distributions
        - Topics
        - Beta matrix (topic-word distributions) for consistent loading

        Args:
            checkpoint_dir (Union[str, Path]): Directory to save checkpoint.
            run_name (Optional[str]): Name for the run. If None, generates a random name.
            discrete_quantile (float): Quantile threshold for discrete activations.
        """
        # Convert string path to Path object if needed
        if isinstance(checkpoint_dir, str):
            checkpoint_dir = Path(checkpoint_dir)

        # Generate a run name if not provided
        if run_name is None:
            run_name = generate_name()

        # Create run directory
        run_dir = checkpoint_dir / run_name
        run_dir.mkdir(parents=True, exist_ok=True)

        # Save model state dictionary
        torch.save(self.model.state_dict(), run_dir / "model.pt")

        # Save vocabulary if available
        if self.vocabulary_path is not None:
            shutil.copy(self.vocabulary_path, run_dir / "vocabulary.json")

        # Save feature IDs
        if self.feature_ids is not None:
            save_feature_ids(self.feature_ids, run_dir)

        # Save model configuration
        config_dict = {
            "num_topics": self.num_topics,
            "num_top_words": self.num_top_words,
            "discrete_quantile": discrete_quantile,
            "embedding_mode_kwargs": self.embedding_mode_kwargs,
        }
        torch.save(config_dict, run_dir / "config.pt")

        # Save activations_config for SAE loading
        if hasattr(self, "activations_config") and self.activations_config is not None:
            torch.save(self.activations_config, run_dir / "activations_config.pt")

        # Save document-topic distributions
        topic_distributions = self.train_theta
        self._doc_topic_distributions = topic_distributions
        np.save(run_dir / "doc_topic_distributions.npy", topic_distributions)

        # Save the exact beta matrix to ensure consistent results
        # This prevents recomputation differences between training and loading
        if self.beta is not None:
            logger.debug("Saving beta matrix for consistent loading")
            torch.save(self.beta, run_dir / "beta.pt")

        # Save topics
        save_topics(self, run_dir)

    def get_embeddings(self, batch_size: int = 64) -> torch.Tensor:
        """
        Get document embeddings using the embedding mode.

        Args:
            batch_size (int, optional): Batch size for processing embeddings. Defaults to DEFAULT_BATCH_SIZE.

        Returns:
            torch.Tensor: Document embeddings
        """
        # Use the embedding mode to extract document embeddings from pre-computed features
        doc_embeddings = self.embedding_mode_obj.extract_document_embeddings(
            dataset_with_features=self.dataset_with_features,
            device=self.device,
        )

        if self.verbose:
            print(f"Generated embeddings shape: {doc_embeddings.shape}")

        return doc_embeddings

    @override
    def fit(
        self,
        corpus_dataset: CorpusDataset,
        num_steps: int = 200,
        batch_size: Optional[int] = 64,
        learning_rate: float = 0.002,
        filtered_feature_ids_dict: Optional[Dict[str, SAEFilteredFeatureIds]] = None,
        activations_config: Optional[Dict[str, Any]] = None,
        checkpoint_dir: Optional[Union[str, Path]] = None,
        use_wandb: bool = False,
        wandb_project: str = "mtm_mfastopic",
        run_name: Optional[str] = None,
        log_sinkhorn_metrics: bool = False,
        seed: Optional[int] = None,
        feature_key: str = "sae_activations_sum_discrete",
        discrete_quantile: float = 0.9,
        soup_nuts_dir: Optional[Path] = None,
    ) -> "MFASTopic":
        """
        Train the MFASTopic model on the given dataset.

        The training process follows these steps:
        1. Set random seed for reproducibility if provided
        2. Prepare the dataset with SAE activations and filtered feature IDs
        3. Apply feature filtering to get the final set of feature IDs
        4. Extract features from the dataset
        5. Generate document embeddings (currently using random embeddings)
        6. Set up Weights & Biases logging if requested
        7. Train the model using the core fastopic implementation
        8. Extract top words for each topic
        9. Calculate and log topic quality metrics
        10. Save checkpoint if requested

        Args:
            corpus_dataset (CorpusDataset): The dataset to train the model on.
            num_steps (int, optional): Number of training steps. Defaults to 10000.
            batch_size (int, optional): Batch size for training. Defaults to 64. None to use the whole dataset.
            learning_rate (float, optional): Learning rate for optimization. Defaults to 0.002.
            filtered_feature_ids_dict (Optional[Dict[str, SAEFilteredFeatureIds]], optional):
                Dictionary of filtered feature IDs. Defaults to None.
            activations_config (Optional[Dict[str, Any]], optional):
                Configuration for activations. Defaults to None.
            checkpoint_dir (Optional[Union[str, Path]], optional):
                Directory to save checkpoints. Defaults to None.
            use_wandb (bool, optional): Whether to use Weights & Biases for logging. Defaults to False.
            wandb_project (str, optional): W&B project name. Defaults to "mtm_mfastopic".
            run_name (Optional[str], optional): Name for the training run. Defaults to None.
            seed (Optional[int], optional): Random seed for reproducibility. Defaults to None.
            feature_key (str, optional): Key for the feature in the dataset.
                Defaults to "sae_activations_sum_discrete".
            discrete_quantile (float, optional): Quantile threshold for discrete activations.
                Defaults to 0.9.

        Returns:
            MFASTopic: The trained model.
        """
        # Clear gpu memory if available
        if self.device == "cuda":
            torch.cuda.empty_cache()
            gc.collect()

        # Do nothing with soup_nuts_dir for now
        if soup_nuts_dir is not None:
            logger.warning("soup_nuts_dir is not used in MFASTopic. It will be ignored.")

        if batch_size is None:
            batch_size = len(corpus_dataset)

        # Step 1: Set random seed if provided for reproducibility
        self._set_random_seed(seed)

        # Store the activations_config for later use with SAE
        self.activations_config = activations_config

        # Step 2: Prepare dataset with SAE activations and filtered feature IDs
        self.dataset_with_features, sae_activations_discrete, sae_activations_mean = (
            self._prepare_dataset(
                corpus_dataset, feature_key, discrete_quantile, filtered_feature_ids_dict
            )
        )

        # Get first sample to determine dimensions of the activation space
        sample_data = self.dataset_with_features[0][FEATURE_KEY_DISCRETE]
        features, _ = sample_data if isinstance(sample_data, tuple) else (sample_data, None)
        dim_activations = features.shape[0]

        # Step 3: Apply feature filtering to get the final set of feature IDs
        self.feature_ids = self._apply_feature_filtering(
            dim_activations, filtered_feature_ids_dict
        )
        self.vocabulary_path = get_vocab_path(activations_config)

        # Create embedding mode now that we have feature_ids and activations_config
        self.embedding_mode_obj = create_embedding_mode(
            self.embedding_mode_name,
            feature_ids=self.feature_ids,
            activations_config=self.activations_config,
            **self.embedding_mode_kwargs,
        )

        # Create the model now that we have the embedding mode
        self.model = fastopic(
            self.num_topics,
            self.embedding_mode_obj,
            self.theta_temp,
            self.DT_alpha,
            self.TW_alpha,
            self.sinkhorn_stop_threshold,
        )

        # Step 4: Extract features from the dataset
        feature_counts, doc_lengths = self._extract_features(
            self.dataset_with_features, FEATURE_KEY_DISCRETE, self.feature_ids
        )
        print("feature_counts shape:", feature_counts.shape)
        print("doc_lengths shape:", doc_lengths.shape)

        # Step 5: Generate document embeddings (currently using random embeddings)
        # In a real implementation, this would use SAE activations
        doc_embeddings = self.get_embeddings()

        # Step 6: Set up Weights & Biases logging if requested
        run_name = self._setup_wandb(
            use_wandb,
            wandb_project,
            run_name,
            num_steps,
            batch_size,
            learning_rate,
            seed,
            discrete_quantile,
        )

        # Step 7: Train the model using the core fastopic implementation
        self.beta, self.train_theta = train_model(
            model=self.model,
            feature_counts=feature_counts,
            doc_embeddings=doc_embeddings,
            num_steps=num_steps,
            batch_size=batch_size,
            learning_rate=learning_rate,
            device=self.device,
            use_wandb=use_wandb,
            log_interval=self.log_interval,
            verbose=self.verbose,
            log_sinkhorn_metrics=log_sinkhorn_metrics,
        )

        # Step 8: Extract top words for each topic
        self.top_words = self.get_top_words(self.num_top_words)

        # Step 9: Calculate and log topic quality metrics if wandb is enabled
        if use_wandb:
            self._log_topic_quality_metrics(use_wandb)

        # Step 10: Save checkpoint if requested
        if checkpoint_dir is not None:
            self._save_checkpoint(checkpoint_dir, run_name, discrete_quantile)

        return self

    @classmethod
    @override
    def load_checkpointed_model(
        cls,
        checkpoint_dir: Union[str, Path],
        run_name: str,
        map_location: Optional[Union[str, torch.device]] = None,
    ) -> "MFASTopic":
        """
        Load a trained model from a checkpoint.

        Args:
            checkpoint_dir (Union[str, Path]): Directory containing the checkpoint.
            run_name (str): Name of the run to load.
            map_location (Optional[Union[str, torch.device]], optional): Device to map the model to. Defaults to None.

        Returns:
            MFASTopic: The loaded model.
        """
        if isinstance(checkpoint_dir, str):
            checkpoint_dir = Path(checkpoint_dir)

        run_dir = checkpoint_dir / run_name

        # Load model configuration
        config = torch.load(run_dir / "config.pt", map_location=map_location)

        # Create model instance
        instance = cls(
            num_topics=config["num_topics"],
            num_top_words=config["num_top_words"],
            device=map_location,
            **config["embedding_mode_kwargs"],
        )

        # Load feature IDs
        instance.feature_ids = load_feature_ids(run_dir)

        # Load vocabulary path
        instance.vocabulary_path = run_dir / "vocabulary.json"

        # Load activations config if available
        if (run_dir / "activations_config.pt").exists():
            instance.activations_config = torch.load(
                run_dir / "activations_config.pt", map_location=map_location
            )

        # Create embedding mode now that we have feature_ids and activations_config
        instance.embedding_mode_obj = create_embedding_mode(
            instance.embedding_mode_name,
            feature_ids=instance.feature_ids,
            activations_config=instance.activations_config,
            **instance.embedding_mode_kwargs,
        )

        # Create the model now that we have the embedding mode
        instance.model = fastopic(
            instance.num_topics,
            instance.embedding_mode_obj,
            instance.theta_temp,
            instance.DT_alpha,
            instance.TW_alpha,
            instance.sinkhorn_stop_threshold,
        )

        # Initialize the model with proper dimensions
        # We need to determine vocab_size and embed_size from the saved state
        model_state = torch.load(run_dir / "model.pt", map_location=map_location)
        vocab_size = model_state["word_embeddings"].shape[0]
        embed_size = model_state["word_embeddings"].shape[1]
        instance.model.init(vocab_size, embed_size)

        # Load model state
        instance.model.load_state_dict(model_state)

        # Move model to the correct device
        instance.model.to(instance.device)

        # Load the saved beta matrix if available, otherwise compute it
        # This ensures consistent results between training and loading
        beta_path = run_dir / "beta.pt"
        if not beta_path.exists():
            logger.debug("Beta matrix not found, computing from model")
            instance.beta = instance.model.get_beta().detach().cpu()
        else:
            logger.debug("Loading saved beta matrix for consistent results")
            instance.beta = torch.load(beta_path, map_location=map_location)

        instance.train_theta = None  # Will be loaded from file if available

        # Load document-topic distributions if available
        doc_topic_path = run_dir / "doc_topic_distributions.npy"
        if doc_topic_path.exists():
            instance._doc_topic_distributions = np.load(doc_topic_path)
            # Also set train_theta for compatibility
            instance.train_theta = torch.tensor(instance._doc_topic_distributions)

        instance.run_dir = run_dir

        return instance

    def transform(
        self,
        docs: Optional[List[str]] = None,
        doc_embeddings: Optional[torch.Tensor] = None,
        batch_size: int = 64,
    ) -> np.ndarray:
        """
        Transform documents to topic distributions.

        Processes document embeddings in batches to avoid memory issues.

        Args:
            docs (List[str], optional): List of document texts. Not used in MFASTopic.
            doc_embeddings (torch.Tensor, optional): Document embeddings.
                                                    Shape: (n_docs, embed_dim)
            batch_size (int, optional): Batch size for processing embeddings. Defaults to DEFAULT_BATCH_SIZE.

        Returns:
            np.ndarray: Document-topic distribution matrix. Shape: (n_docs, num_topics)

        Raises:
            ValueError: If doc_embeddings is not provided or model is not trained.
        """
        # Check if model is trained
        if self.model is None:
            raise ValueError("Model not trained yet. Please call `fit` first.")

        # Check if doc_embeddings is provided
        if doc_embeddings is None:
            raise ValueError("doc_embeddings must be provided for MFASTopic.")

        # Ensure model is on the correct device
        self.model.to(self.device)

        # Process document embeddings in batches
        all_thetas = []
        num_docs = doc_embeddings.shape[0]

        # Get document-topic distributions in batches
        doc_embeddings = doc_embeddings.to(self.device)
        with torch.no_grad():
            self.model.eval()

            for i in tqdm(
                range(0, num_docs, batch_size), desc="Computing topic distributions"
            ):
                # Get batch and move to device
                batch_embeddings = doc_embeddings[i : i + batch_size].to(self.device)

                # Compute theta for batch
                batch_theta = self.model.get_theta(batch_embeddings, doc_embeddings)

                # Move result back to CPU to save memory
                all_thetas.append(batch_theta.detach().cpu())

            # Concatenate all batches
            theta = torch.cat(all_thetas, dim=0).numpy()

        # Clean up memory
        gc.collect()
        torch.cuda.empty_cache()

        return theta

    @override
    def predict_topic_vocab_distributions(self) -> torch.Tensor:
        """
        Predict the vocabulary distribution for each topic.

        Returns:
            torch.Tensor: Topic-feature probability matrix [num_topics, num_features].
        """
        if self.model is None:
            raise ValueError("Model not trained yet. Please call `fit` first.")

        assert self.beta is not None
        return self.beta.detach().cpu()

    @override
    def predict_topics(self) -> torch.Tensor:
        """
        Predict the topic distribution for each document.

        Returns:
            torch.Tensor: Document-topic proportion matrix [num_docs, num_topics].

        Raises:
            ValueError: If model is not trained or no document features are available.
        """
        # Check if model is trained
        check_fitted(self)

        # If we have pre-computed document-topic distributions, return them
        if self._doc_topic_distributions is not None:
            return torch.tensor(self._doc_topic_distributions)

        # Otherwise, compute them from the document features
        if self._counts is None:
            raise ValueError("No document features available. Please call `fit` first.")

        # Get embeddings and transform
        doc_embeddings = self.get_embeddings()
        return torch.tensor(self.transform(doc_embeddings=doc_embeddings))

    def get_top_words(
        self, num_top_words: int = 15, verbose: Optional[bool] = None
    ) -> List[str]:
        """
        Get the top words for each topic.

        Args:
            num_top_words (int): Number of top words to return for each topic
            verbose (bool, optional): Whether to print topics to console

        Returns:
            List[str]: List of strings, each containing space-separated top words for a topic
        """
        if verbose is None:
            verbose = self.verbose

        assert_fitted(self)

        # Use the saved beta matrix for consistent results between training and loading
        assert (
            self.beta is not None
        ), "Beta matrix not available. Model may not be properly trained or loaded."
        beta = self.beta.detach().cpu().numpy()
        top_words = []

        for topic_idx in range(self.num_topics):
            # Get indices of top words for this topic
            top_indices = np.argsort(beta[topic_idx])[: -(num_top_words + 1) : -1]

            # Convert indices to feature IDs if available
            if self.feature_ids is not None:
                top_indices = [self.feature_ids[idx] for idx in top_indices]

            # Convert to string representation
            topic_words = " ".join([f"feature_{idx}" for idx in top_indices])
            top_words.append(topic_words)

            if verbose:
                print(f"Topic {topic_idx}: {topic_words}")

        return top_words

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
    def get_topic_descriptions(self, top_k: int = 10) -> List[List[str]]:
        """
        Get the top features for each topic.

        Args:
            top_k (int, optional): Number of top features to return for each topic. Defaults to 10.

        Returns:
            List[List[str]]: List of lists of top features for each topic.
        """
        return self._get_topic_interpreter(top_k).interpreted_topics

    @override
    def _get_topic_interpreter(self, top_k: int = 10) -> DetailedTopicInterpreter:
        """
        Get the topic interpreter for the model.

        Args:
            top_k (int, optional): Number of top features to return for each topic. Defaults to 10.

        Returns:
            DetailedTopicInterpreter: Topic interpreter for the model.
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

        # Use the saved beta matrix for consistent results between training and loading
        assert (
            self.beta is not None
        ), "Beta matrix not available. Model may not be properly trained or loaded."
        topic_feature_matrix = self.beta.to(self.device)

        # Compute top values and indices
        top_values, top_model_indices = torch.topk(
            topic_feature_matrix, top_k + max_num_intrusions
        )

        # Convert model indices to feature IDs
        if self.feature_ids is not None:
            feature_ids = torch.tensor(self.feature_ids, device=topic_feature_matrix.device)
            top_feature_indices = feature_ids[top_model_indices]
        else:
            top_feature_indices = top_model_indices

        # Move results to CPU for the interpreter
        top_values_cpu = top_values.detach().cpu().numpy()
        top_feature_indices_cpu = top_feature_indices.detach().cpu().numpy()

        return DetailedTopicInterpreter(
            top_k,
            top_values_cpu,
            top_feature_indices_cpu,
            self.vocabulary_path,
            self._intrusion_top_indices_to_filter,
        )

    # @property
    # def topic_summaries(self) -> List[str]:
    #     """
    #     Get the topic summaries.

    #     Returns:
    #         List[str]: List of topic summaries.
    #     """
    #     return self._topic_summaries if self._topic_summaries is not None else []
