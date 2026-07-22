import shutil
from pathlib import Path
from typing import Any, Optional, Tuple, Union

import numpy as np
import torch
import wandb
from bertopic import BERTopic
from hdbscan import HDBSCAN
from jaxtyping import Float
from lightning.pytorch import seed_everything
from lightning.pytorch.loggers import WandbLogger
from names_generator import generate_name
from typing_extensions import override
from umap import UMAP

from mechanistic_topic_models.dataset import CorpusDataset
from mechanistic_topic_models.features import SAEActivationsMean, SAEActivationsSumDiscrete
from mechanistic_topic_models.features.sae_filtered_feature_ids import (
    SAEFilteredFeatureIds,
    SAEFilteredFeatureIdsByCorpus,
)
from mechanistic_topic_models.topic_interpreters.detailed_interpreter import (
    DetailedTopicInterpreter,
)
from mechanistic_topic_models.topic_models.m_bertopic._count_vectorizer import (
    MBERTopicCountVectorizer,
)
from mechanistic_topic_models.topic_models.m_fastopic._embedding_modes import (
    create_embedding_mode,
)
from mechanistic_topic_models.topic_models.m_fastopic.logging_utils import (
    get_logger,
)
from mechanistic_topic_models.topic_models.topic_model_abc import TopicModelABC
from mechanistic_topic_models.utilities import get_best_device
from mechanistic_topic_models.utilities.model_utilities import (
    get_activations_kwargs,
    get_vocab_path,
    load_feature_ids,
    mechanistic_update_wandb_hyperparams,
    save_feature_ids,
    save_topics,
)


class MBERTopicModel(TopicModelABC):
    FEATURE_KEY_DISCRETE = "sae_activations_sum_discrete"
    FEATURE_KEY_MEAN = "sae_activations_mean"

    def __init__(
        self,
        num_topics: int,
        num_documents: int,
        min_topic_size: int = 10,
        min_samples: Optional[int] = None,
        top_n_words: int = 25,
        umap_num_neighbors: int = 15,
        umap_num_components: int = 5,
        embedding_mode: str = "continuous",
        continuous_normalize_embeddings: bool = False,
        continuous_use_counts_for_embeddings: bool = False,
        continuous_use_full_embedding: bool = False,
        continuous_use_sentence_embeddings: bool = False,
    ):
        self.num_topics = num_topics
        self.num_documents = num_documents
        self.min_topic_size = min_topic_size
        self.min_samples = min_samples
        self.top_n_words = top_n_words
        self.umap_num_neighbors = umap_num_neighbors
        self.umap_num_components = umap_num_components

        # Store embedding mode parameters for later creation
        self.embedding_mode_name = embedding_mode
        self.embedding_mode_kwargs = {
            "continuous_normalize_embeddings": continuous_normalize_embeddings,
            "continuous_use_counts_for_embeddings": continuous_use_counts_for_embeddings,
            "continuous_use_full_embedding": continuous_use_full_embedding,
            "continuous_use_sentence_embeddings": continuous_use_sentence_embeddings,
        }

        self.doc_topic_distributions = None
        self.bertopic = None

    @override
    def fit(
        self,
        corpus_dataset: CorpusDataset,
        filtered_feature_ids_dict: dict[str, SAEFilteredFeatureIds],
        activations_config: dict[str, Any],
        discrete_quantile: float = 0.9,
        checkpoint_dir: Optional[Union[Path, str]] = None,
        use_wandb: bool = False,
        wandb_project: str = "mtm_mbertopic",
        run_name: Optional[str] = None,
        soup_nuts_dir: Optional[Path] = None,
        verbose: bool = True,
        seed: Optional[int] = None,
    ):
        """Fits the MBERTopic model to the data."""
        self.logger = get_logger("MBERTopicModel", "INFO" if verbose else "WARNING")
        self.device = get_best_device()
        self.activations_config = activations_config

        if soup_nuts_dir is not None:
            self.logger.warning(
                "soup_nuts_dir is not used in MBERTopicModel. It will be ignored."
            )

        # Step 1: Set random seed if provided for reproducibility
        seed_everything(seed)

        # Step 2: Prepare dataset with SAE activations and filtered feature IDs
        self.dataset_with_features, sae_activations_discrete, sae_activations_mean = (
            self._prepare_dataset(
                corpus_dataset,
                MBERTopicModel.FEATURE_KEY_DISCRETE,
                discrete_quantile,
                filtered_feature_ids_dict,
            )
        )

        # Get first sample to determine dimensions of the activation space
        sample_data = self.dataset_with_features[0][MBERTopicModel.FEATURE_KEY_DISCRETE]
        features, _ = sample_data if isinstance(sample_data, tuple) else (sample_data, None)
        dim_activations = features.shape[0]

        # Step 3: Apply feature filtering to get the final set of feature IDs
        self.feature_ids = self._apply_feature_filtering(
            dim_activations, filtered_feature_ids_dict
        )
        self.inverse_feature_ids = {fid: i for i, fid in enumerate(self.feature_ids)}
        self.vocab_size = len(self.feature_ids)
        self.vocab_path = get_vocab_path(activations_config)
        self.logger.info(f"# docs: {self.num_documents}, vocab size: {self.vocab_size}")

        # Step 4: Initialize wandb
        if run_name is None:
            run_name = generate_name()

        if use_wandb:
            if wandb.run is not None:
                wandb.finish()

            wandb_logger = WandbLogger(project=wandb_project, name=run_name)
            wandb_hyperparams = dict(
                num_topics=self.num_topics,
                num_documents=self.num_documents,
                vocab_size=self.vocab_size,
                min_topic_size=self.min_topic_size,
                min_samples=self.min_samples,
                top_n_words=self.top_n_words,
                umap_num_neighbors=self.umap_num_neighbors,
                umap_num_components=self.umap_num_components,
                embedding_mode_name=self.embedding_mode_name,
                **self.embedding_mode_kwargs,
                discrete_quantile=discrete_quantile,
                seed=seed,
            )

            # Log activations config and filtered feature ids
            mechanistic_update_wandb_hyperparams(
                wandb_hyperparams, activations_config, filtered_feature_ids_dict
            )

            wandb_logger.log_hyperparams(wandb_hyperparams)

        # Step 5: Create embedding mode now that we have feature_ids and activations_config
        self.embedding_mode_obj = create_embedding_mode(
            self.embedding_mode_name,
            feature_ids=self.feature_ids,
            activations_config=self.activations_config,
            continuous_init_sae_embeddings=True,
            countinuous_fix_word_embeddings=True,
            **self.embedding_mode_kwargs,
        )

        doc_embeddings = self.embedding_mode_obj.extract_document_embeddings(
            dataset_with_features=self.dataset_with_features,
            device=self.device,
        ).numpy()

        # Step 6: Get all train document sum discrete features and lengths
        all_features = []
        all_lengths = []

        for i in range(len(self.dataset_with_features)):
            data = self.dataset_with_features[i][MBERTopicModel.FEATURE_KEY_DISCRETE]
            features, length = (
                data if isinstance(data, tuple) else (data, torch.tensor(data.shape[0]))
            )
            features = features[self.feature_ids]

            all_features.append(features)
            all_lengths.append(length)

        # Store these for topic coherence calculations after training.
        # TODO: Clean up this logic.
        self._counts = torch.stack(all_features)
        self._lengths = torch.stack(all_lengths)

        # Step 7: Create the count vectorizer wrapper
        count_vectorizer = MBERTopicCountVectorizer(
            counts=self._counts.numpy().tolist(),
            feature_ids=self.feature_ids,
        )

        # Step 8: Create the UMAP model, adding custom parameters and random state
        umap_model = UMAP(
            n_neighbors=self.umap_num_neighbors,
            n_components=self.umap_num_components,
            min_dist=0.0,
            metric="cosine",
            random_state=seed,
        )

        hdbscan_model = HDBSCAN(
            min_cluster_size=self.min_topic_size,
            min_samples=self.min_samples,
            metric="euclidean",
            cluster_selection_method="eom",
            prediction_data=True,
        )

        # Step 9: Initialize and fit the BERTopic model
        self.bertopic = BERTopic(
            nr_topics=self.num_topics,
            min_topic_size=self.min_topic_size,
            top_n_words=self.top_n_words,
            calculate_probabilities=True,
            vectorizer_model=count_vectorizer,
            umap_model=umap_model,
            hdbscan_model=hdbscan_model,
            verbose=verbose,
        )

        _, probabilities = self.bertopic.fit_transform(
            documents=[str(i) for i in range(self.num_documents)],  # Placeholder documents
            embeddings=doc_embeddings,
        )

        # Store the inferred topics and probabilities
        self.doc_topic_distributions = np.column_stack(
            (probabilities, 1 - probabilities.sum(axis=1))
        )
        self.top_feature_ids = []
        self.top_c_tf_idf_scores = []

        # The topics_dict contains a topic with key -1 for outliers.
        for topic_idx in range(self.num_topics):
            if topic_idx < self.num_topics - 1:
                topic = self.bertopic.get_topic(topic_idx)
            else:
                # Make the outlier topic the last one
                topic = self.bertopic.get_topic(-1)

            topic_top_feature_ids = [int(feature_id) for feature_id, _ in topic]
            topic_top_c_tf_idf_scores = [score for _, score in topic]

            self.top_feature_ids.append(topic_top_feature_ids)
            self.top_c_tf_idf_scores.append(topic_top_c_tf_idf_scores)

        self.top_feature_ids = np.array(self.top_feature_ids, dtype=np.int32)
        self.top_c_tf_idf_scores = np.array(self.top_c_tf_idf_scores, dtype=np.float32)

        # Step 10: Save everything to the checkpoint directory if provided
        if checkpoint_dir is not None:
            self.run_dir = Path(checkpoint_dir) / run_name
            self.run_dir.mkdir(parents=True, exist_ok=True)

            self.logger.info(f"Saving model to {self.run_dir}")
            self.bertopic.save(
                self.run_dir / "model.safetensors", "safetensors", save_ctfidf=True
            )
            np.save(self.run_dir / "doc_topic_dists.npy", self.doc_topic_distributions)
            np.save(self.run_dir / "top_feature_ids.npy", self.top_feature_ids)
            np.save(self.run_dir / "top_c_tf_idf_scores.npy", self.top_c_tf_idf_scores)
            shutil.copy(self.vocab_path, self.run_dir / "vocabulary.json")
            save_topics(self, self.run_dir)
            save_feature_ids(self.feature_ids, self.run_dir)

    def _prepare_dataset(
        self,
        corpus_dataset: CorpusDataset,
        feature_key: str,
        discrete_quantile: float,
        filtered_feature_ids_dict: Optional[dict[str, SAEFilteredFeatureIds]] = None,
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
        self.logger.info("Preparing dataset with SAE activations")

        # Set up SAE activations
        activations_kwargs = get_activations_kwargs(self.activations_config, feature_key)

        # Create both types of activations
        self.logger.debug(f"Creating SAE activations with quantile={discrete_quantile}")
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
        self.logger.debug("Adding activations to dataset")
        dataset_with_features = corpus_dataset.with_feature(
            MBERTopicModel.FEATURE_KEY_DISCRETE, sae_activations_discrete
        )
        dataset_with_features = dataset_with_features.with_feature(
            MBERTopicModel.FEATURE_KEY_MEAN, sae_activations_mean
        )

        # Add filtered feature IDs if provided
        if filtered_feature_ids_dict is not None:
            self.logger.info(
                f"Adding {len(filtered_feature_ids_dict)} filtered feature ID sets"
            )
            for key, feature in filtered_feature_ids_dict.items():
                if isinstance(feature, SAEFilteredFeatureIdsByCorpus):
                    # Use the discrete activations for feature filtering
                    feature.set_sae_activations(sae_activations_discrete)
                dataset_with_features = dataset_with_features.with_feature(
                    f"filtered_ids/{key}", feature
                )

        self.logger.info("Precomputing features")
        dataset_with_features.precompute_features()

        return dataset_with_features, sae_activations_discrete, sae_activations_mean

    def _apply_feature_filtering(
        self,
        dim_activations: int,
        filtered_feature_ids_dict: Optional[dict[str, SAEFilteredFeatureIds]] = None,
    ) -> list[int]:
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
        self.logger.debug(f"Starting with {len(feature_ids)} features")

        # Apply feature filtering if provided
        if filtered_feature_ids_dict is not None:
            for key, feature in filtered_feature_ids_dict.items():
                self.logger.debug(
                    f"Applying filter '{key}' with {len(feature.feature_ids)} features"
                )
                feature_ids &= set(feature.feature_ids)

        filtered_ids = list(sorted(feature_ids))
        self.logger.info(f"After filtering: {len(filtered_ids)} features remaining")
        return filtered_ids

    @classmethod
    @override
    def load_checkpointed_model(
        cls,
        checkpoint_dir: str,
        run_name: str,
        map_location: str = "cpu",
    ) -> "MBERTopicModel":
        """Loads a trained MBERTopicModel from a checkpoint.

        Args:
            checkpoint_dir (str): The directory where the checkpoints are saved.
            run_name (str): The name of the run whose checkpoint you want to load.
            map_location (str): Device to map the model to. Defaults to "cpu".

        Returns:
            MBERTopic: An instance of the MBERTopicModel loaded from the checkpoint.
        """
        run_dir = Path(checkpoint_dir) / run_name
        logger = get_logger("MBERTopicModel", "INFO")
        logger.info(f"Loading model from {run_dir}")
        bertopic = BERTopic.load(run_dir / "model.safetensors")
        doc_topic_distributions = np.load(run_dir / "doc_topic_dists.npy")
        top_feature_ids = np.load(run_dir / "top_feature_ids.npy")
        top_c_tf_idf_scores = np.load(run_dir / "top_c_tf_idf_scores.npy")
        num_documents, num_topics = doc_topic_distributions.shape

        # TODO: Save all the configurations used to create the model
        instance = cls(
            num_topics=num_topics,
            num_documents=num_documents,
            min_topic_size=bertopic.min_topic_size,
            top_n_words=bertopic.top_n_words,
        )
        instance.feature_ids = load_feature_ids(run_dir)
        instance.inverse_feature_ids = {fid: i for i, fid in enumerate(instance.feature_ids)}
        instance.vocab_size = len(instance.feature_ids)
        instance.vocab_path = run_dir / "vocabulary.json"
        instance.doc_topic_distributions = doc_topic_distributions
        instance.top_feature_ids = top_feature_ids
        instance.top_c_tf_idf_scores = top_c_tf_idf_scores
        instance.bertopic = bertopic
        instance.run_dir = run_dir
        instance.logger = logger

        return instance

    def get_top_word_indices(self, top_k: int = 10) -> torch.Tensor:
        if top_k > self.top_n_words:
            raise ValueError(
                f"top_k ({top_k}) cannot exceed the number of top words ({self.top_n_words})"
            )

        return torch.tensor(
            [
                [self.inverse_feature_ids[fid] for fid in topic[:top_k]]
                for topic in self.top_feature_ids
            ],
            dtype=torch.long,
        )

    @override
    def predict_topic_vocab_distributions(
        self,
    ) -> Float[torch.Tensor, "num_topics num_top_words"]:
        """Predicts the c-TF-IDF scores for the top words each topic.

        Returns:
            Float[torch.Tensor, "num_topics num_top_words"]: A tensor of c-TF-IDF scores for each topic's top words
        """
        return torch.tensor(self.top_c_tf_idf_scores)

    @override
    def predict_topics(
        self,
    ) -> Float[torch.Tensor, "num_docs num_topics"]:
        """Predicts the topic distribution for each document.

        Returns:
            Float[torch.Tensor, "num_docs num_topics"]: A tensor of size
            (num_docs, num_topics) where each row corresponds to a document, and each
            column represents the distribution of that document across the topics.
        """
        return torch.tensor(self.doc_topic_distributions)

    @override
    def display_topics(self, top_k: int = 10) -> None:
        """Displays the learned topics in human-readable format."""
        self._get_topic_interpreter(top_k).display_topics(self.topic_summaries)

    @override
    def get_topic_descriptions(self, top_k: int = 10) -> list[list[str]]:
        """Get the top words for each topic.

        Args:
            top_k (int): The number of top words to return for each topic.

        Returns:
            list[list[str]]: A list of lists of strings, where each inner list contains the top words
            or features for a topic.
        """
        return self._get_topic_interpreter(top_k).interpreted_topics

    @override
    def _get_topic_interpreter(self, top_k: int = 10) -> DetailedTopicInterpreter:
        """Get the topic interpreter for the model.

        Args:
            top_k (int): The number of top words to return for each topic.

        Returns:
            DetailedTopicInterpreter: The topic interpreter for the model.
        """
        # Grab extra top values if we have intrusion indices to filter.
        if self._intrusion_top_indices_to_filter is not None:
            max_num_intrusions = max(
                len(v) for v in self._intrusion_top_indices_to_filter.values()
            )
        else:
            max_num_intrusions = 0

        if max_num_intrusions + top_k > self.bertopic.top_n_words:
            print(
                f"Warning: top_k ({top_k}) + max_num_intrusions ({max_num_intrusions}) "
                f"exceeds the number of top words ({self.bertopic.top_n_words})"
            )
            top_k = self.bertopic.top_n_words
            max_num_intrusions = 0

        top_values = self.top_c_tf_idf_scores[:, : top_k + max_num_intrusions]
        top_feature_indices = self.top_feature_ids[:, : top_k + max_num_intrusions]

        return DetailedTopicInterpreter(
            top_k,
            top_values,
            top_feature_indices,
            self.vocab_path,
            self._intrusion_top_indices_to_filter,
        )
