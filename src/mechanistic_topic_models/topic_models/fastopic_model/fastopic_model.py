import json
import shutil
from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch
import wandb
from fastopic import FASTopic
from jaxtyping import Float
from lightning.pytorch import seed_everything
from lightning.pytorch.loggers import WandbLogger
from names_generator import generate_name
from scipy.sparse import csr_matrix, load_npz
from typing_extensions import override

from mechanistic_topic_models.dataset import CorpusDataset
from mechanistic_topic_models.features import BagOfWords
from mechanistic_topic_models.topic_interpreters.naive_interpreter import NaiveTopicInterpreter
from mechanistic_topic_models.topic_models.topic_model_abc import TopicModelABC
from mechanistic_topic_models.utilities import get_best_device
from mechanistic_topic_models.utilities.model_utilities import save_topics


class FASTopicPreprocess:
    """
    Preprocess class for FASTopic. It must implement the `preprocess` method.

    We treat it as a wrapper for either `BagOfWords` or the saved SoupNuts dtm.
    """

    def __init__(
        self,
        bag_of_words: Optional[BagOfWords] = None,
        soup_nuts_dir: Optional[Path] = None,
    ):
        if not ((bag_of_words is None) ^ (soup_nuts_dir is None)):
            raise ValueError(
                "Exactly one of `bag_of_words` or `soup_nuts_dir` must be provided."
            )
        self.bag_of_words = bag_of_words
        self.soup_nuts_dir = soup_nuts_dir

    def preprocess(self, docs: list[str]) -> dict[str, any]:
        # Ignore the `docs` argument, since this is just a wrapper.
        if self.bag_of_words is not None:
            train_bow = csr_matrix(self.bag_of_words.get_all())
            with open(self.bag_of_words.get_vocabulary_path()) as f:
                vocab = {v: int(k) for k, v in json.load(f).items()}
        else:
            train_bow = load_npz(self.soup_nuts_dir / "train.dtm.npz")
            with open(self.soup_nuts_dir / "vocab.json") as f:
                vocab = json.load(f)

        vocab_list = [t[0] for t in sorted(vocab.items(), key=lambda t: t[1])]

        return {
            "train_bow": train_bow,
            "vocab": vocab_list,
        }


class FASTopicModel(TopicModelABC):
    """Topic model using FASTopic. Wraps the `fastopic` library."""

    def __init__(
        self,
        num_topics: int,
        num_documents: int,
        num_top_words: int = 25,
        normalize_embeddings: bool = False,
        doc_embed_model: str = "all-MiniLM-L6-v2",
        DT_alpha: float = 3.0,
        TW_alpha: float = 2.0,
        theta_temp: float = 1.0,
        sinkhorn_stop_threshold: float = 1e-4,
    ):
        self.num_topics = num_topics
        self.num_documents = num_documents
        self.num_top_words = num_top_words
        self.normalize_embeddings = normalize_embeddings
        self.doc_embed_model = doc_embed_model
        self.DT_alpha = DT_alpha
        self.TW_alpha = TW_alpha
        self.theta_temp = theta_temp
        self.sinkhorn_stop_threshold = sinkhorn_stop_threshold

        self.vocab_size = None
        self.vocab_path = None
        self.fastopic = None

    def fit(
        self,
        corpus_dataset: CorpusDataset,
        num_epochs: int = 200,
        lr: float = 0.002,
        checkpoint_dir: Optional[Union[Path, str]] = None,
        use_wandb: bool = False,
        wandb_project: str = "mtm_fastopic",
        run_name: Optional[str] = None,
        verbose: bool = False,
        soup_nuts_dir: Optional[Union[Path, str]] = None,
        min_df: int = 3,
        max_df: float = 0.9,
        seed: Optional[int] = None,
    ):
        if soup_nuts_dir is not None:
            soup_nuts_dir = Path(soup_nuts_dir)
            self.bag_of_words = None

            with np.load(soup_nuts_dir / "train.dtm.npz") as loader:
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
            self.bag_of_words = BagOfWords(min_df, max_df)
            dataset_with_bow = corpus_dataset.with_feature("bag_of_words", self.bag_of_words)
            dataset_with_bow.precompute_features()
            self.vocab_size = self.bag_of_words.vocabulary_size
            self.vocab_path = self.bag_of_words.get_vocabulary_path()

        if run_name is None:
            run_name = generate_name()
        if use_wandb:
            if wandb.run is not None:
                wandb.run.finish()
            wandb_logger = WandbLogger(project=wandb_project, name=run_name)
            wandb_logger.log_hyperparams(
                {
                    "num_topics": self.num_topics,
                    "num_documents": self.num_documents,
                    "vocab_size": self.vocab_size,
                    "num_top_words": self.num_top_words,
                    "normalize_embeddings": self.normalize_embeddings,
                    "doc_embed_model": self.doc_embed_model,
                    "DT_alpha": self.DT_alpha,
                    "TW_alpha": self.TW_alpha,
                    "theta_temp": self.theta_temp,
                    "sinkhorn_stop_threshold": self.sinkhorn_stop_threshold,
                    "num_epochs": num_epochs,
                    "lr": lr,
                    "min_df": min_df,
                    "max_df": max_df,
                    "soup_nuts_dir": soup_nuts_dir,
                    "seed": seed,
                }
            )

        preprocess = FASTopicPreprocess(
            bag_of_words=self.bag_of_words, soup_nuts_dir=soup_nuts_dir
        )

        documents = [corpus_dataset.get_document_text(i) for i in range(len(corpus_dataset))]

        if seed is not None:
            seed_everything(seed)

        self.fastopic = FASTopic(
            num_topics=self.num_topics,
            preprocess=preprocess,
            num_top_words=self.num_top_words,
            normalize_embeddings=self.normalize_embeddings,
            doc_embed_model=self.doc_embed_model,
            DT_alpha=self.DT_alpha,
            TW_alpha=self.TW_alpha,
            theta_temp=self.theta_temp,
            sinkhorn_stop_threshold=self.sinkhorn_stop_threshold,
            # low_memory=len(corpus_dataset) > 20_000,
            # low_memory_batch_size=10_000,
            verbose=verbose,
            device=get_best_device(),
        )

        self.fastopic.fit(
            documents,
            epochs=num_epochs,
            learning_rate=lr,
        )

        if checkpoint_dir is not None:
            self.run_dir = Path(checkpoint_dir) / run_name
            self.run_dir.mkdir(parents=True, exist_ok=True)
            print(f"Saving model to {self.run_dir}")

            shutil.copy(self.vocab_path, self.run_dir / "vocabulary.json")
            self.fastopic.save(self.run_dir / "model.zip")
            save_topics(self, self.run_dir)

    @override
    @classmethod
    def load_checkpointed_model(
        cls, checkpoint_dir: Union[Path, str], run_name: str, map_location=None
    ) -> "FASTopicModel":
        run_dir = Path(checkpoint_dir) / run_name
        print(f"Loading model from {run_dir}")
        fastopic = FASTopic.from_pretrained(run_dir / "model.zip")

        instance = cls(
            num_topics=fastopic.model.num_topics,
            num_documents=fastopic.train_theta.shape[0],
            num_top_words=fastopic.num_top_words,
            normalize_embeddings=fastopic.normalize_embeddings,
            doc_embed_model=fastopic.doc_embed_model,
            DT_alpha=fastopic.model.DT_alpha,
            TW_alpha=fastopic.model.TW_alpha,
            theta_temp=fastopic.model.theta_temp,
            sinkhorn_stop_threshold=fastopic.model.sinkhorn_stop_threshold,
        )
        instance.vocab_size = fastopic.beta.shape[1]
        instance.vocab_path = checkpoint_dir / run_name / "vocabulary.json"
        instance.fastopic = fastopic
        instance.run_dir = run_dir

        return instance

    @override
    def predict_topic_vocab_distributions(
        self,
    ) -> Float[torch.Tensor, "num_topics vocab_size"]:
        if self.fastopic is None:
            raise ValueError("Model not trained yet. Please call `fit` first.")
        topic_word_distributions = self.fastopic.beta
        return torch.tensor(topic_word_distributions)

    @override
    def predict_topics(
        self,
    ) -> Float[torch.Tensor, "num_docs num_topics"]:
        if self.fastopic is None:
            raise ValueError("Model not trained yet. Please call `fit` first.")
        doc_topic_distributions = self.fastopic.train_theta
        return torch.tensor(doc_topic_distributions)

    @override
    def _get_topic_interpreter(self, top_k: int = 25) -> NaiveTopicInterpreter:
        if self.fastopic is None:
            raise ValueError("Model not trained yet. Please call `fit` first.")

        indices = []

        # Grab extra top values if we have intrusion indices to filter.
        if self._intrusion_top_indices_to_filter is not None:
            max_num_intrusions = max(
                len(v) for v in self._intrusion_top_indices_to_filter.values()
            )
        else:
            max_num_intrusions = 0

        for k in range(self.num_topics):
            topic = self.fastopic.beta[k]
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
