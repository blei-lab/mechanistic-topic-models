"""
Embedding modes for MFASTopic.

This module defines different embedding modes that control how documents, topics, and words
are represented and how distances are computed between them.
"""

import gc
from abc import ABC, abstractmethod
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from torch import nn
from tqdm import tqdm

from mechanistic_topic_models.dataset.corpus_dataset_with_features import (
    CorpusDatasetWithFeatures,
)

# Removed unused imports since dataset preparation is now handled in main class
from mechanistic_topic_models.utilities.sae_utilities import load_sparse_autoencoder
from mechanistic_topic_models.utilities.subset_sae import SubsetSAE

from ._model_utils import pairwise_euclidean_distance
from ._utils import DocEmbedModel
from .logging_utils import get_logger

# Feature keys
FEATURE_KEY_DISCRETE = "sae_activations_sum_discrete"
FEATURE_KEY_MEAN = "sae_activations_mean"


logger = get_logger("MFASTopic.EmbeddingModes", "WARNING")


class EmbeddingModeBase(ABC):
    """
    Abstract base class for embedding modes.

    Each embedding mode defines how documents, topics, and words are represented
    and how distances are computed between them.
    """

    @abstractmethod
    def extract_document_embeddings(
        self,
        dataset_with_features: CorpusDatasetWithFeatures,
        device: str,
    ) -> torch.Tensor:
        """
        Extract document embeddings from pre-computed dataset features.

        Args:
            dataset_with_features: Dataset with pre-computed features
            feature_ids: List of feature IDs to use
            device: Device to run computations on

        Returns:
            torch.Tensor: Document embeddings ready for transport
        """
        pass

    @abstractmethod
    def init_parameters(
        self, num_topics: int, vocab_size: int, embed_size: int
    ) -> Dict[str, torch.Tensor]:
        """
        Initialize parameters for this embedding mode.

        Args:
            num_topics: Number of topics
            vocab_size: Size of the vocabulary
            embed_size: Dimension of embeddings

        Returns:
            Dict[str, torch.Tensor]: Dictionary with initialized parameter tensors
        """
        pass

    @abstractmethod
    def prepare_doc_embeddings(self, embeddings: torch.Tensor) -> torch.Tensor:
        """
        Prepare document embeddings for distance computation.

        Args:
            embeddings: Raw document embedding tensor

        Returns:
            Prepared document embedding tensor
        """
        pass

    @abstractmethod
    def prepare_topic_embeddings(self, embeddings: torch.Tensor) -> torch.Tensor:
        """
        Prepare topic embeddings for distance computation.

        Args:
            embeddings: Raw topic embedding tensor

        Returns:
            Prepared topic embedding tensor
        """
        pass

    @abstractmethod
    def prepare_word_embeddings(self, embeddings: torch.Tensor) -> torch.Tensor:
        """
        Prepare word embeddings for distance computation.

        Args:
            embeddings: Raw word embedding tensor

        Returns:
            Prepared word embedding tensor
        """
        pass

    @abstractmethod
    def compute_distance(
        self, prepared_embedding_x: torch.Tensor, prepared_embedding_y: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute distance matrix between two sets of embeddings.

        Args:
            x: First set of embeddings, shape (n, d)
            y: Second set of embeddings, shape (m, d)

        Returns:
            torch.Tensor: Distance matrix of shape (n, m)
        """
        pass

    @abstractmethod
    def get_feature_key(self) -> str:
        """
        Get the feature key that this embedding mode uses for document extraction.

        Returns:
            str: The feature key (e.g., FEATURE_KEY_MEAN or FEATURE_KEY_DISCRETE)
        """
        pass


class ContinuousMode(EmbeddingModeBase):
    """
    Continuous embedding mode (original FASTopic behavior).

    - Document embeddings: SAE-decoded continuous vectors
    - Topic embeddings: Learned continuous vectors
    - Word embeddings: Learned continuous vectors
    - Distance metric: Euclidean distance
    """

    # Sentence transformer model for sentence embeddings
    SENTENCE_MODEL = "all-mpnet-base-v2"

    def __init__(
        self,
        feature_ids: Optional[list] = None,
        activations_config: Optional[Dict[str, str]] = None,
        continuous_normalize_embeddings: bool = False,
        continuous_use_counts_for_embeddings: bool = False,
        continuous_init_sae_embeddings: bool = False,
        continuous_fix_word_embeddings: bool = False,
        continuous_use_full_embedding: bool = False,
        continuous_use_sentence_embeddings: bool = False,
    ):
        self.feature_ids = feature_ids
        self.activations_config = activations_config
        self.normalize_embeddings = continuous_normalize_embeddings
        self.use_counts_for_embeddings = continuous_use_counts_for_embeddings
        self.init_sae_embeddings = continuous_init_sae_embeddings
        self.fix_word_embeddings = continuous_fix_word_embeddings
        self.use_full_embedding = continuous_use_full_embedding
        self.use_sentence_embeddings = continuous_use_sentence_embeddings
        self._sae = None
        self._subset_sae = None

        # Log warnings about incompatible options when using sentence embeddings
        if self.use_sentence_embeddings:
            self._log_sentence_embedding_warnings()

    def _log_sentence_embedding_warnings(self) -> None:
        """Log warnings about incompatible options when using sentence embeddings."""
        incompatible_options = []

        if self.use_counts_for_embeddings:
            incompatible_options.append("continuous_use_counts_for_embeddings")
        if self.init_sae_embeddings:
            incompatible_options.append("continuous_init_sae_embeddings")
        if self.use_full_embedding:
            incompatible_options.append("continuous_use_full_embedding")

        if incompatible_options:
            logger.warning(
                f"When continuous_use_sentence_embeddings=True, the following options are "
                f"ignored and have no effect: {', '.join(incompatible_options)}. "
                f"Sentence embeddings are generated directly from document text using "
                f"the DocEmbedModel class, bypassing SAE activations entirely."
            )

    def extract_document_embeddings(
        self,
        dataset_with_features: CorpusDatasetWithFeatures,
        device: str,
    ) -> torch.Tensor:
        """Extract document embeddings using either sentence embeddings or SAE activations."""
        if self.use_sentence_embeddings:
            logger.debug(
                "ContinuousMode: Using sentence embeddings for document representation"
            )
            return self._extract_sentence_embeddings(dataset_with_features, device)
        else:
            logger.debug("ContinuousMode: Using SAE activations for document representation")
            return self._extract_sae_embeddings(dataset_with_features, device)

    def _get_sentence_embedding_size(self, device: str) -> int:
        """Get the embedding size from the sentence transformer model."""

        # Create a temporary DocEmbedModel to get the embedding size
        doc_embedder = DocEmbedModel(
            model=self.SENTENCE_MODEL,
            device=device,
            normalize_embeddings=self.normalize_embeddings,
            verbose=False,
        )

        # Get embedding size by encoding a dummy text
        dummy_embedding = doc_embedder.encode(["dummy text"])
        embedding_size = dummy_embedding.shape[1]

        logger.debug(f"Detected sentence embedding size: {embedding_size}")
        return embedding_size

    def _extract_sentence_embeddings(
        self,
        dataset_with_features: CorpusDatasetWithFeatures,
        device: str,
    ) -> torch.Tensor:
        """Extract document embeddings using sentence transformers."""
        logger.debug("Extracting document texts from corpus")

        # Extract document strings from the corpus dataset
        docs = []
        for i in range(len(dataset_with_features)):
            doc_text = dataset_with_features.corpus_dataset.get_document_text(i)
            docs.append(doc_text)

        logger.debug(f"Extracted {len(docs)} documents")

        # Create DocEmbedModel with the same normalization setting
        doc_embedder = DocEmbedModel(
            model=self.SENTENCE_MODEL,
            device=device,
            normalize_embeddings=self.normalize_embeddings,
            verbose=True,  # Show progress for sentence embedding generation
        )

        # Generate embeddings
        logger.debug("Generating sentence embeddings")
        doc_embeddings = doc_embedder.encode(docs)

        # Convert to torch tensor
        doc_embeddings = torch.tensor(doc_embeddings, dtype=torch.float32)

        logger.debug(f"Generated sentence embeddings shape: {doc_embeddings.shape}")
        return doc_embeddings

    def _extract_sae_embeddings(
        self,
        dataset_with_features,
        device: str,
    ) -> torch.Tensor:
        """Extract and decode SAE activations for continuous embeddings."""
        # Extract activations based on the parameter setting
        if self.use_counts_for_embeddings:
            logger.debug("ContinuousMode: Extracting and decoding count activations")
            activations_to_decode = self._extract_count_activations(
                dataset_with_features, self.feature_ids
            )
        else:
            logger.debug("ContinuousMode: Extracting and decoding mean activations")
            activations_to_decode = self._extract_mean_activations(
                dataset_with_features, self.feature_ids
            )

        # Initialize SAE for decoding
        self._initialize_sae(self.activations_config, self.feature_ids, device)

        # Decode through SAE
        doc_embeddings = self._decode_through_sae(activations_to_decode, device)

        # Clean up SAE to save memory
        self._cleanup_sae()

        return doc_embeddings

    def _extract_mean_activations(
        self,
        dataset_with_features,
        feature_ids: list,
    ) -> torch.Tensor:
        """
        Extract mean activations from dataset.
        dataset.precompute_features() should have already been called.
        """
        # Extract mean activations
        all_activations = []
        for i in range(len(dataset_with_features)):
            mean_data = dataset_with_features[i][FEATURE_KEY_MEAN]
            # Only apply feature filtering if not using full embeddings
            if not self.use_full_embedding and feature_ids is not None:
                mean_data = mean_data[feature_ids]
            all_activations.append(mean_data)

        mean_activations = torch.stack(all_activations)
        logger.debug(f"Extracted mean activations shape: {mean_activations.shape}")
        return mean_activations

    def _extract_count_activations(
        self,
        dataset_with_features,
        feature_ids: list,
    ) -> torch.Tensor:
        """
        Extract count activations from dataset.
        dataset.precompute_features() should have already been called.
        """
        # Extract count activations
        all_activations = []
        for i in range(len(dataset_with_features)):
            discrete_data = dataset_with_features[i][FEATURE_KEY_DISCRETE]
            counts, length = (
                discrete_data if isinstance(discrete_data, tuple) else (discrete_data, None)
            )

            # Only apply feature filtering if not using full embeddings
            if not self.use_full_embedding and feature_ids is not None:
                counts = counts[feature_ids]
            all_activations.append(counts)

        count_activations = torch.stack(all_activations)
        logger.debug(f"Extracted count activations shape: {count_activations.shape}")
        return count_activations

    def _decode_through_sae(self, mean_activations: torch.Tensor, device: str) -> torch.Tensor:
        """Decode mean activations through SAE."""
        logger.debug("Decoding through SAE")

        if self._sae is None or self._subset_sae is None:
            raise ValueError("SAE not initialized. Call _initialize_sae first.")

        # Process in batches to avoid memory issues
        batch_size = 64
        all_embeddings = []
        num_docs = mean_activations.shape[0]

        for i in tqdm(range(0, num_docs, batch_size), desc="Decoding embeddings"):
            batch_activations = mean_activations[i : i + batch_size].to(device)
            batch_embeddings = self._subset_sae.decode_without_bias(batch_activations).detach()

            if self.normalize_embeddings:
                batch_embeddings = F.normalize(batch_embeddings, p=2, dim=1)

            all_embeddings.append(batch_embeddings.cpu())

        embeddings = torch.cat(all_embeddings, dim=0)
        logger.debug(f"Generated embeddings shape: {embeddings.shape}")
        return embeddings

    def _initialize_sae(
        self, activations_config: Dict[str, str], feature_ids: list[int], device: str
    ) -> None:
        """Initialize SAE for decoding."""
        logger.debug("Initializing SAE for continuous mode")

        # Load the original SAE
        self._sae = load_sparse_autoencoder(
            activations_config["hf_repo_id"], activations_config["hf_filename"]
        )
        self._sae = self._sae.to(device=device)

        if self.use_full_embedding:
            # Use the full SAE directly
            full_features = list(range(self._sae.W_dec.shape[0]))
            self._subset_sae = SubsetSAE(self._sae, full_features).to(device=device)
        else:
            # Create a subset SAE with only the filtered features
            self._subset_sae = SubsetSAE(self._sae, feature_ids).to(device=device)

    def _cleanup_sae(self) -> None:
        """Clean up SAE to save memory."""
        logger.debug("Cleaning up SAE")
        del self._sae
        del self._subset_sae
        self._sae = None
        self._subset_sae = None
        gc.collect()
        torch.cuda.empty_cache()

    def _get_sae_decoder_weights(
        self, vocab_size: int, embed_size: int, feature_ids: List[int]
    ) -> torch.Tensor:
        """Extract SAE decoder weights for word embedding initialization."""
        logger.debug("Loading SAE for word embedding initialization")

        # Load the SAE temporarily
        sae = load_sparse_autoencoder(
            self.activations_config["hf_repo_id"], self.activations_config["hf_filename"]
        )

        # Create a subset SAE with the filtered features
        subset_sae = SubsetSAE(sae, feature_ids)

        # Get the decoder weights from the subset SAE
        # SubsetSAE.W_dec has shape [vocab_size, embed_size] where vocab_size = len(feature_ids)
        decoder_weights = subset_sae.W_dec  # Shape: [len(feature_ids), embed_size]

        # Assert dimensions are correct
        assert (
            decoder_weights.shape[0] == vocab_size
        ), f"Expected {vocab_size} features, got {decoder_weights.shape[0]}"
        assert (
            decoder_weights.shape[1] == embed_size
        ), f"Expected embed_size {embed_size}, got {decoder_weights.shape[1]}"

        # Normalize the embeddings
        word_embeddings = F.normalize(decoder_weights.detach().clone(), p=2, dim=1)

        # Clean up
        del sae
        del subset_sae
        gc.collect()

        logger.debug(f"Initialized word embeddings from SAE decoder: {word_embeddings.shape}")
        return word_embeddings

    def init_parameters(
        self, num_topics: int, vocab_size: int, embed_size: int
    ) -> Dict[str, torch.Tensor]:
        """Initialize parameters for continuous mode."""
        logger.debug(
            f"ContinuousMode: Initializing parameters (num_topics={num_topics}, vocab_size={vocab_size}, embed_size={embed_size})"
        )

        # When using sentence embeddings, override embed_size to match sentence transformer dimension
        if self.use_sentence_embeddings:
            # Get the actual embedding size from the sentence transformer model
            # We need a device for this, so we'll use CPU as a fallback
            actual_embed_size = self._get_sentence_embedding_size("cpu")
            logger.debug(
                f"Using sentence embeddings: overriding embed_size from {embed_size} to {actual_embed_size}"
            )
        else:
            actual_embed_size = embed_size

        # Initialize topic embeddings
        topic_embeddings = F.normalize(
            nn.init.trunc_normal_(torch.empty((num_topics, actual_embed_size)))
        )

        # Initialize word embeddings
        if self.init_sae_embeddings and not self.use_sentence_embeddings:
            # Only use SAE decoder weights if not using sentence embeddings
            logger.debug("ContinuousMode: Initializing word embeddings from SAE decoder")
            word_embeddings = self._get_sae_decoder_weights(
                vocab_size, actual_embed_size, self.feature_ids
            )
        else:
            if self.use_sentence_embeddings and self.init_sae_embeddings:
                logger.debug(
                    "ContinuousMode: Ignoring SAE initialization when using sentence embeddings"
                )
            logger.debug("ContinuousMode: Using random word embedding initialization")
            word_embeddings = F.normalize(
                nn.init.trunc_normal_(torch.empty(vocab_size, actual_embed_size))
            )

        # Initialize weights
        topic_weights = (torch.ones(num_topics) / num_topics).unsqueeze(1)
        word_weights = (torch.ones(vocab_size) / vocab_size).unsqueeze(1)

        # Determine if word embeddings should be learnable
        word_embeddings_learnable = not self.fix_word_embeddings

        return {
            "topic_embeddings": topic_embeddings,
            "word_embeddings": word_embeddings,
            "topic_weights": topic_weights,
            "word_weights": word_weights,
            "word_embeddings_learnable": word_embeddings_learnable,
        }

    def prepare_doc_embeddings(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Document embeddings are already prepared - return as-is."""
        return embeddings

    def prepare_topic_embeddings(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Topic embeddings are already prepared - return as-is."""
        return embeddings

    def prepare_word_embeddings(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Word embeddings are already prepared - return as-is."""
        return embeddings

    def compute_distance(
        self, prepared_embedding_x: torch.Tensor, prepared_embedding_y: torch.Tensor
    ) -> torch.Tensor:
        """Compute Euclidean distance."""
        dist = pairwise_euclidean_distance(prepared_embedding_x, prepared_embedding_y)
        return dist

    def get_feature_key(self) -> str:
        """Continuous mode uses mean activations."""
        return FEATURE_KEY_MEAN


class ProbabilisticMode(EmbeddingModeBase):
    """
    Probabilistic embedding mode (new variant).

    - Document embeddings: Normalized counts (probability distributions)
    - Topic embeddings: Learned probability distributions
    - Word embeddings: One-hot vectors (fixed)
    - Distance metric: Total variation distance
    """

    def __init__(
        self,
        feature_ids: Optional[list] = None,
        activations_config: Optional[Dict[str, str]] = None,
        **kwargs,
    ):
        """Initialize ProbabilisticMode."""
        self.feature_ids = feature_ids
        self.activations_config = activations_config
        # ProbabilisticMode doesn't use these currently, but we store them for consistency

    def extract_document_embeddings(
        self,
        dataset_with_features: CorpusDatasetWithFeatures,
        device: str,
    ) -> torch.Tensor:
        """Extract and normalize discrete counts for probabilistic embeddings."""
        logger.debug("ProbabilisticMode: Extracting and normalizing discrete counts")

        # Extract discrete counts from pre-computed features
        all_counts = []
        for i in range(len(dataset_with_features)):
            discrete_data = dataset_with_features[i][FEATURE_KEY_DISCRETE]
            counts, length = (
                discrete_data if isinstance(discrete_data, tuple) else (discrete_data, None)
            )

            # Apply feature filtering
            counts = counts[self.feature_ids]

            all_counts.append(counts)

        doc_counts = torch.stack(all_counts)

        # Normalize counts to probability distributions
        doc_embeddings = doc_counts / (doc_counts.sum(dim=1, keepdim=True) + 1e-12)

        logger.debug(f"Extracted and normalized embeddings shape: {doc_embeddings.shape}")
        return doc_embeddings

    def init_parameters(
        self, num_topics: int, vocab_size: int, embed_size: int
    ) -> Dict[str, torch.Tensor]:
        """Initialize parameters for probabilistic mode."""
        logger.debug(
            f"ProbabilisticMode: Initializing parameters (num_topics={num_topics}, vocab_size={vocab_size})"
        )

        # Note: embed_size is ignored in probabilistic mode, topics live in vocab space

        # Topic embeddings: learnable parameters that become probability distributions
        topic_embeddings = torch.randn(num_topics, vocab_size)

        # Word embeddings: fixed one-hot vectors (identity matrix)
        word_embeddings = torch.eye(vocab_size)

        # Initialize weights
        topic_weights = (torch.ones(num_topics) / num_topics).unsqueeze(1)
        word_weights = (torch.ones(vocab_size) / vocab_size).unsqueeze(1)

        return {
            "topic_embeddings": topic_embeddings,
            "word_embeddings": word_embeddings,
            "topic_weights": topic_weights,
            "word_weights": word_weights,
            "word_embeddings_learnable": False,  # Fixed one-hot vectors
        }

    def prepare_doc_embeddings(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Document embeddings are already normalized - return as-is."""
        return embeddings

    def prepare_topic_embeddings(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Convert topic embeddings to probability distributions using softmax."""
        return F.softmax(embeddings, dim=1)

    def prepare_word_embeddings(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Word embeddings are fixed one-hot vectors - return as-is."""
        return embeddings

    def compute_distance(
        self, prepared_embedding_x: torch.Tensor, prepared_embedding_y: torch.Tensor
    ) -> torch.Tensor:
        """Compute total variation distance: 0.5 * ||p - q||_1. using cdist"""

        l_1_distance = torch.cdist(
            prepared_embedding_x.unsqueeze(0), prepared_embedding_y.unsqueeze(0), p=1
        )
        # Total variation distance is half the L1 distance
        tv_distance = 0.5 * l_1_distance
        logger.debug(f"Computed total variation distance shape: {tv_distance.shape}")
        return tv_distance.squeeze(0)

    def get_feature_key(self) -> str:
        """Probabilistic mode uses discrete activations."""
        return FEATURE_KEY_DISCRETE


def create_embedding_mode(mode_name: str, **kwargs) -> EmbeddingModeBase:
    """
    Factory function to create embedding modes.

    Args:
        mode_name: Name of the embedding mode ("continuous" or "probabilistic")
        **kwargs: Additional arguments for the mode

    Returns:
        EmbeddingModeBase: The created embedding mode
    """
    # Extract common parameters
    feature_ids = kwargs.pop("feature_ids", None)
    activations_config = kwargs.pop("activations_config", None)

    if mode_name == "continuous":
        # Filter parameters: only pass those that start with 'continuous_'
        filtered_kwargs = {k: v for k, v in kwargs.items() if k.startswith("continuous_")}

        return ContinuousMode(
            feature_ids=feature_ids, activations_config=activations_config, **filtered_kwargs
        )
    elif mode_name == "probabilistic":
        # Filter parameters: only pass those that start with 'probabilistic_' or are general
        # This prevents continuous-specific parameters from being passed to probabilistic mode
        filtered_kwargs = {k: v for k, v in kwargs.items() if k.startswith("probabilistic_")}
        return ProbabilisticMode(
            feature_ids=feature_ids, activations_config=activations_config, **filtered_kwargs
        )
    else:
        raise ValueError(
            f"Unknown embedding mode: '{mode_name}'. Valid options: 'continuous', 'probabilistic'"
        )
