import shutil
from pathlib import Path
from typing import Any, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
import wandb
from jaxtyping import Float
from lightning.pytorch.loggers import WandbLogger
from names_generator import generate_name
from typing_extensions import override

from mechanistic_topic_models.config import MALLET_BIN_PATH
from mechanistic_topic_models.dataset import CorpusDataset
from mechanistic_topic_models.features import SAEActivationsMean, SAEActivationsSumDiscrete
from mechanistic_topic_models.features.constants import (
    PATH_SAE_ACTIVATIONS_MEAN,
    PATH_SAE_ACTIVATIONS_SUM_DISCRETE,
)
from mechanistic_topic_models.features.sae_filtered_feature_ids import (
    SAEFilteredFeatureIds,
    SAEFilteredFeatureIdsByCorpus,
)
from mechanistic_topic_models.topic_interpreters.detailed_interpreter import (
    DetailedTopicInterpreter,
)
from mechanistic_topic_models.topic_models.topic_model_abc import TopicModelABC
from mechanistic_topic_models.utilities.model_utilities import (
    fill_na_in_group,
    get_activations_kwargs,
    get_vocab_path,
    load_feature_ids,
    mechanistic_update_wandb_hyperparams,
    run_mallet_command,
    save_feature_ids,
    save_topics,
)


class MalletLDABagOfFeaturesModel(TopicModelABC):
    """Topic model using Mallet's implementation of LDA."""

    FEATURE_KEY = "sae_activations_mean"

    def __init__(self, num_documents: int, num_topics: int):
        self.num_topics = num_topics
        self.num_documents = num_documents

        self.vocab_size = None
        self.vocab_path = None
        self.topic_word_distributions = None
        self.doc_topic_distributions = None

    def fit(
        self,
        corpus_dataset: CorpusDataset,
        filtered_feature_ids_dict: dict[str, SAEFilteredFeatureIds],
        activations_config: dict[str, Any],
        transform_sae_activations_discrete: bool = False,
        discrete_quantile: float = 0.9,
        num_epochs: int = 10,
        optimize_interval: int = 10,
        use_symmetric_alpha: bool = False,
        alpha: float = 5.0,
        beta: float = 0.01,
        checkpoint_dir: Union[Path, str] = "/tmp",
        use_wandb: bool = False,
        wandb_project: str = "mtm_mallet_lda",
        run_name: Optional[str] = None,
        verbose: bool = True,
        soup_nuts_dir: Optional[Union[Path, str]] = None,
        num_workers: int = 6,
        seed: Optional[int] = None,
        device="auto",
    ):
        if transform_sae_activations_discrete:
            feature_key = "sae_activations_sum_discrete"
            feature_filename = PATH_SAE_ACTIVATIONS_SUM_DISCRETE
            activations_kwargs = get_activations_kwargs(activations_config, feature_key)
            self.sae_activations_mean = SAEActivationsSumDiscrete(
                quantile=discrete_quantile,
                device=device,
                **activations_kwargs,
            )
        else:
            feature_key = MalletLDABagOfFeaturesModel.FEATURE_KEY
            feature_filename = PATH_SAE_ACTIVATIONS_MEAN
            activations_kwargs = get_activations_kwargs(activations_config, feature_key)
            self.sae_activations_mean = SAEActivationsMean(device=device, **activations_kwargs)

        dataset_with_mean_activations = corpus_dataset.with_feature(
            feature_key, self.sae_activations_mean
        )

        for key, feature in filtered_feature_ids_dict.items():
            if isinstance(feature, SAEFilteredFeatureIdsByCorpus):
                feature.set_sae_activations(self.sae_activations_mean)

            dataset_with_mean_activations = dataset_with_mean_activations.with_feature(
                f"filtered_ids/{key}", feature
            )

        dataset_with_mean_activations.precompute_features()
        dim_activations = dataset_with_mean_activations[0][feature_key].shape[0]
        feature_ids = set(range(dim_activations))

        for feature in filtered_feature_ids_dict.values():
            feature_ids &= set(feature.feature_ids)

        self.vocab_size = len(feature_ids)
        self.vocab_path = get_vocab_path(activations_config)
        self.feature_ids = list(sorted(feature_ids))

        # Get all train document features and lengths
        all_features = []
        all_lengths = []

        for i in range(len(dataset_with_mean_activations)):
            data = dataset_with_mean_activations[i][feature_key]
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

        kwargs = dict(
            num_topics=self.num_topics,
            num_iterations=num_epochs,
            optimize_interval=optimize_interval,
            use_symmetric_alpha=use_symmetric_alpha,
            alpha=alpha,
            beta=beta,
            show_topics_interval=50 if verbose else num_epochs,
            num_threads=num_workers,
        )

        if seed is not None:
            kwargs["random_seed"] = seed
        elif seed == 0:
            print("Warning: For Mallet, 0 is the same as not setting a seed.")

        if run_name is None:
            run_name = generate_name()

        if use_wandb:
            if wandb.run is not None:
                wandb.finish()
            wandb_logger = WandbLogger(project=wandb_project, name=run_name)
            wandb_hyperparams = kwargs.copy()
            wandb_hyperparams["num_documents"] = self.num_documents
            wandb_hyperparams["vocab_size"] = self.vocab_size

            # Log activations config and filtered feature ids
            mechanistic_update_wandb_hyperparams(
                wandb_hyperparams, activations_config, filtered_feature_ids_dict
            )

            wandb_logger.log_hyperparams(wandb_hyperparams)

        print(f"# docs: {self.num_documents}, vocab size: {self.vocab_size}")

        self.run_dir = Path(checkpoint_dir) / run_name
        self.run_dir.mkdir(parents=True, exist_ok=True)
        print(f"Saving model files to {self.run_dir}")

        kwargs["input"] = str(self.sae_activations_mean.cache_path / feature_filename)
        # Note: We currently don't use the saved inferencer.
        kwargs["inferencer_filename"] = str(self.run_dir / "inferencer.mallet")
        kwargs["output_topic_keys"] = str(self.run_dir / "topic_keys.txt")
        kwargs["output_doc_topics"] = str(self.run_dir / "doc_topics.txt")
        kwargs["topic_word_weights_file"] = str(self.run_dir / "topic_word_weights.txt")
        kwargs["diagnostics_file"] = str(self.run_dir / "diagnostics.xml")

        save_feature_ids(self.feature_ids, self.run_dir)
        kwargs["input_feature_ids"] = str(self.run_dir / "feature_ids.txt")

        shutil.copy(self.vocab_path, self.run_dir / "vocabulary.json")

        if soup_nuts_dir is not None:
            corpus_indices = corpus_dataset.remap_index.values()
            kwargs["input_corpus_indices"] = str(self.run_dir / "corpus_indices.txt")

            with open(self.run_dir / "corpus_indices.txt", "w") as f:
                for idx in corpus_indices:
                    f.write(f"{idx}\n")

        mallet_command = (
            MALLET_BIN_PATH
            + " train-mtm-topics "
            + " ".join([f"--{k.replace('_', '-')} {v}" for k, v in kwargs.items()])
        )

        if verbose:
            print(f"\nRunning: {mallet_command}\n")

        run_mallet_command(mallet_command, use_wandb=use_wandb)

        self.topic_word_distributions, self.doc_topic_distributions = (
            MalletLDABagOfFeaturesModel.load_saved_weights(self.run_dir)
        )
        save_topics(self, self.run_dir)

    @classmethod
    def load_saved_weights(cls, run_dir: Union[Path, str]) -> Tuple[np.ndarray, np.ndarray]:
        topic_word_df = pd.read_csv(
            run_dir / "topic_word_weights.txt", sep="\t", names=["topic", "word", "weight"]
        )

        # Check if any of the words are nan, which messes up the pivot.
        if topic_word_df["word"].isnull().values.any():
            topic_word_df["word"] = (
                topic_word_df.groupby("topic")["word"]
                .apply(fill_na_in_group)
                .reset_index(level=0, drop=True)
            )

        topic_word_distributions = topic_word_df.pivot(
            index="topic", columns="word", values="weight"
        ).values
        # Normalize the topic word distributions
        topic_word_distributions /= topic_word_distributions.sum(axis=1, keepdims=True)
        num_topics = topic_word_distributions.shape[0]

        doc_topics_df = pd.read_csv(
            run_dir / "doc_topics.txt",
            sep="\t",
            names=["doc", "name"] + list(range(num_topics)),
        )
        doc_topic_distributions = doc_topics_df.iloc[:, 2:].values

        return topic_word_distributions, doc_topic_distributions

    @override
    @classmethod
    def load_checkpointed_model(
        cls, checkpoint_dir: Union[Path, str], run_name: str, map_location=None
    ) -> "MalletLDABagOfFeaturesModel":
        run_dir = Path(checkpoint_dir) / run_name
        topic_word_distributions, doc_topic_distributions = cls.load_saved_weights(run_dir)
        num_documents, num_topics = doc_topic_distributions.shape
        print(f"Model loaded successfully from {run_dir}")

        instance = cls(num_documents=num_documents, num_topics=num_topics)
        instance.feature_ids = load_feature_ids(run_dir)
        instance.topic_word_distributions = topic_word_distributions
        instance.doc_topic_distributions = doc_topic_distributions
        instance.vocab_size = topic_word_distributions.shape[1]
        instance.vocab_path = run_dir / "vocabulary.json"
        instance.run_dir = run_dir

        return instance

    @override
    def predict_topic_vocab_distributions(
        self,
    ) -> Float[torch.Tensor, "num_topics vocab_size"]:
        return torch.tensor(self.topic_word_distributions)

    @override
    def predict_topics(
        self,
    ) -> Float[torch.Tensor, "num_docs num_topics"]:
        return torch.tensor(self.doc_topic_distributions)

    @override
    def _get_topic_interpreter(self, top_k: int = 10) -> DetailedTopicInterpreter:
        if self.topic_word_distributions is None:
            raise ValueError("Model has not been trained yet. Please train the model first.")

        # Grab extra top values if we have intrusion indices to filter.
        if self._intrusion_top_indices_to_filter is not None:
            max_num_intrusions = max(
                len(v) for v in self._intrusion_top_indices_to_filter.values()
            )
        else:
            max_num_intrusions = 0

        topic_params_softmax = self.predict_topic_vocab_distributions()
        top_values, top_model_indices = torch.topk(
            topic_params_softmax, top_k + max_num_intrusions
        )
        feature_ids = torch.tensor(self.feature_ids, device=topic_params_softmax.device)
        top_feature_indices = feature_ids[top_model_indices]

        return DetailedTopicInterpreter(
            top_k,
            top_values.cpu().numpy(),
            top_feature_indices.cpu().numpy(),
            self.vocab_path,
            self._intrusion_top_indices_to_filter,
        )

    @override
    def display_topics(self, top_k: int = 10) -> None:
        self._get_topic_interpreter(top_k).display_topics(self.topic_summaries)

    @override
    def get_topic_descriptions(self, top_k: int = 10) -> list[list[str]]:
        return self._get_topic_interpreter(top_k).interpreted_topics

    # @override
    # @property
    # def topic_summaries(self) -> list[str]:
    #     if self._topic_summaries is None:
    #         self.summarize_topics()

    #     return self._topic_summaries
