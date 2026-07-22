import json
import shutil
from pathlib import Path
from typing import Optional, Tuple, Union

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
from mechanistic_topic_models.features import BagOfWords
from mechanistic_topic_models.features.constants import PATH_BAG_OF_WORDS_DATA
from mechanistic_topic_models.topic_interpreters.naive_interpreter import NaiveTopicInterpreter
from mechanistic_topic_models.topic_models.topic_model_abc import TopicModelABC
from mechanistic_topic_models.utilities.model_utilities import (
    fill_na_in_group,
    run_mallet_command,
    save_topics,
)


class MalletLDATopicModel(TopicModelABC):
    """Topic model using Mallet's implementation of LDA."""

    FEATURE_KEY = "bag_of_words"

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
        min_df: int = 3,
        max_df: float = 0.9,
        num_workers: int = 6,
        seed: Optional[int] = None,
    ):
        if soup_nuts_dir is not None:
            soup_nuts_dir = Path(soup_nuts_dir)
            self.bag_of_words = None
            input_path = soup_nuts_dir / "train.dtm.npz"

            with np.load(input_path) as loader:
                _, self.vocab_size = loader["shape"]

            # The original soup_nuts vocabulary is inverted, so we need to invert it back.
            self.vocab_path = soup_nuts_dir / "inverted_vocab.json"

            if not self.vocab_path.exists():
                with open(soup_nuts_dir / "vocab.json", "r") as f:
                    vocab = json.load(f)
                inverted_vocab = {v: k for k, v in vocab.items()}
                with open(self.vocab_path, "w") as f:
                    json.dump(inverted_vocab, f)
        else:
            feature_key = MalletLDATopicModel.FEATURE_KEY
            self.bag_of_words = BagOfWords(min_df, max_df)
            dataset_with_bow = corpus_dataset.with_feature(feature_key, self.bag_of_words)
            dataset_with_bow.precompute_features()
            self.vocab_size = self.bag_of_words.vocabulary_size
            self.vocab_path = self.bag_of_words.get_vocab_path()
            input_path = self.bag_of_words.cache_path / PATH_BAG_OF_WORDS_DATA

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
            wandb_hyperparams["min_df"] = min_df
            wandb_hyperparams["max_df"] = max_df
            wandb_logger.log_hyperparams(wandb_hyperparams)

        print(f"# docs: {self.num_documents}, vocab size: {self.vocab_size}")

        self.run_dir = Path(checkpoint_dir) / run_name
        self.run_dir.mkdir(parents=True, exist_ok=True)
        print(f"Saving model files to {self.run_dir}")

        kwargs["input"] = str(input_path)
        # Note: We currently don't use the saved inferencer.
        kwargs["inferencer_filename"] = str(self.run_dir / "inferencer.mallet")
        kwargs["output_topic_keys"] = str(self.run_dir / "topic_keys.txt")
        kwargs["output_doc_topics"] = str(self.run_dir / "doc_topics.txt")
        kwargs["topic_word_weights_file"] = str(self.run_dir / "topic_word_weights.txt")
        kwargs["diagnostics_file"] = str(self.run_dir / "diagnostics.xml")

        shutil.copy(self.vocab_path, self.run_dir / "vocabulary.json")

        mallet_command = (
            MALLET_BIN_PATH
            + " train-mtm-topics "
            + " ".join([f"--{k.replace('_', '-')} {v}" for k, v in kwargs.items()])
        )

        if verbose:
            print(f"\nRunning: {mallet_command}\n")

        run_mallet_command(mallet_command, use_wandb=use_wandb)

        self.topic_word_distributions, self.doc_topic_distributions = (
            MalletLDATopicModel.load_saved_weights(self.run_dir)
        )
        save_topics(self, self.run_dir)

        if use_wandb:
            top_words = self._get_topic_interpreter().interpreted_topics
            table_data = [[i, ", ".join(words)] for i, words in enumerate(top_words)]
            wandb.log(
                {
                    "Topics Table": wandb.Table(
                        columns=["Topic Index", "Top Words"], data=table_data
                    )
                }
            )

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

        pivot_df = topic_word_df.pivot(index="topic", columns="word", values="weight")
        # Ensure columns match exactly the order of original 'word' entries
        ordered_words = topic_word_df["word"].unique()
        pivot_df = pivot_df.reindex(columns=ordered_words)
        topic_word_distributions = pivot_df.values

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
    ) -> "MalletLDATopicModel":
        run_dir = Path(checkpoint_dir) / run_name
        topic_word_distributions, doc_topic_distributions = cls.load_saved_weights(run_dir)
        num_documents, num_topics = doc_topic_distributions.shape
        print(f"Model loaded successfully from {run_dir}")

        instance = cls(num_documents=num_documents, num_topics=num_topics)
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
    def _get_topic_interpreter(self, top_k: int = 25) -> NaiveTopicInterpreter:
        if self.topic_word_distributions is None:
            raise ValueError("Model has not been trained yet. Please train the model first.")

        # Grab extra top values if we have intrusion indices to filter.
        if self._intrusion_top_indices_to_filter is not None:
            max_num_intrusions = max(
                len(v) for v in self._intrusion_top_indices_to_filter.values()
            )
        else:
            max_num_intrusions = 0

        indices = []

        for k in range(self.num_topics):
            topic = self.topic_word_distributions[k]
            indices.append(topic.argsort()[-(top_k + max_num_intrusions) :][::-1])

        return NaiveTopicInterpreter(
            top_k, indices, self.vocab_path, self._intrusion_top_indices_to_filter
        )

    @override
    def display_topics(self, top_k: int = 25) -> None:
        self._get_topic_interpreter(top_k).display_topics(self.topic_summaries)

    @override
    def get_topic_descriptions(self, top_k: int = 25) -> list[list[str]]:
        return self._get_topic_interpreter(top_k).interpreted_topics

    # @override
    # @property
    # def topic_summaries(self) -> list[str]:
    #     if self._topic_summaries is None:
    #         self.summarize_topics()

    #     return self._topic_summaries
