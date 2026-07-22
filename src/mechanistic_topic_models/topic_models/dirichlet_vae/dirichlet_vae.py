import json
import shutil
from pathlib import Path
from typing import Optional, Union

import numpy as np
import scipy.sparse as sp
import torch
from jaxtyping import Float
from names_generator import generate_name
from typing_extensions import override

from mechanistic_topic_models.dataset import CorpusDataset
from mechanistic_topic_models.features import BagOfWords
from mechanistic_topic_models.topic_interpreters.naive_interpreter import NaiveTopicInterpreter
from mechanistic_topic_models.topic_models.dirichlet_vae._model import DVAE
from mechanistic_topic_models.topic_models.topic_model_abc import TopicModelABC
from mechanistic_topic_models.utilities.model_utilities import _tensor_dataset


class DirichletVAE(TopicModelABC):
    """Dirichlet VAE topic model. Uses code from a PyTorch implementation endorsed by the original authors, https://github.com/mayanknagda/neural-topic-models."""

    def __init__(
        self,
        num_topics: int,
        num_documents: int,
        alpha: float = 5.0,
        beta: float = 1.0,
    ):
        self.num_topics = num_topics
        self.num_documents = num_documents
        self.alpha = alpha
        self.beta = beta

        self.vocab_size = None
        self.vocab_path = None
        self.doc_topic_distributions = None
        self.dvae = None

    def fit(
        self,
        corpus_dataset: CorpusDataset,
        corpus_valid_dataset: Optional[CorpusDataset] = None,
        soup_nuts_dir: Optional[Union[Path, str]] = None,
        min_df: int = 3,
        max_df: float = 0.9,
        use_rsvi: bool = False,
        num_epochs: int = 2000,
        batch_size: int = 1,
        lr: float = 0.001,
        warm_up_period: int = 100,
        early_stopping_patience: Optional[int] = 30,
        early_stopping_min_delta: float = 0.0,
        checkpoint_dir: Optional[Union[Path, str]] = None,
        run_name: Optional[str] = None,
        use_wandb: bool = False,
        wandb_project: str = "mtm_dirichlet_vae",
        device: str = "auto",
        num_workers: int = 6,
        verbose: bool = False,
        seed: Optional[int] = None,
    ):
        if run_name is None:
            run_name = generate_name()
        if not use_wandb:
            wandb_project = None

        if soup_nuts_dir is not None:
            soup_nuts_dir = Path(soup_nuts_dir)
            self.bag_of_words = None
            self.feature_key = None
            splits = {}

            for split_name in ["train", "test"]:
                dataset = sp.load_npz(soup_nuts_dir / f"{split_name}.dtm.npz").toarray()
                splits[split_name] = _tensor_dataset(dataset)

            self.vocab_size = splits["train"][0][0].shape[0]
            self.vocab_path = soup_nuts_dir / "inverted_vocab.json"

            if not self.vocab_path.exists():
                with open(soup_nuts_dir / "vocab.json", "r") as f:
                    vocab = json.load(f)
                inverted_vocab = {v: k for k, v in vocab.items()}
                with open(self.vocab_path, "w") as f:
                    json.dump(inverted_vocab, f)
        else:
            self.bag_of_words = BagOfWords(min_df=min_df, max_df=max_df)
            self.feature_key = "bag_of_words"
            train_dataset = corpus_dataset.with_feature(self.feature_key, self.bag_of_words)
            train_dataset.precompute_features()
            splits = {
                "train": train_dataset,
            }
            self.vocab_size = self.bag_of_words.vocabulary_size
            self.vocab_path = self.bag_of_words.get_vocabulary_path()

        self.dvae = DVAE(
            num_topics=self.num_topics,
            vocab_size=self.vocab_size,
            feature_key=self.feature_key,
            alpha=self.alpha,
            beta=self.beta,
        )
        self.dvae.fit_model(
            splits,
            use_rsvi=use_rsvi,
            num_epochs=num_epochs,
            batch_size=batch_size,
            lr=lr,
            warm_up_period=warm_up_period,
            early_stopping_patience=early_stopping_patience,
            early_stopping_min_delta=early_stopping_min_delta,
            checkpoint_dir=checkpoint_dir,
            run_name=run_name,
            wandb_project=wandb_project,
            device=device,
            num_workers=num_workers,
            seed=seed,
        )
        # Load the best model after training.
        if checkpoint_dir is not None:
            checkpoint_dir = Path(checkpoint_dir)
            run_name = Path(self.dvae.trainer.checkpoint_callback.best_model_path).parent.name

            self.dvae = DVAE.load_model(
                checkpoint_dir, run_name, map_location=self.dvae.device
            )
            self.run_dir = checkpoint_dir / run_name

        # Predict the document-topic distributions.
        alphas = (
            self.dvae.predict_alphas(splits["train"], batch_size, num_workers).cpu().numpy()
        )
        self.doc_topic_distributions = alphas / alphas.sum(axis=1, keepdims=True)

        # Save the vocabulary and document-topic distributions.
        if checkpoint_dir is not None:
            shutil.copy(self.vocab_path, checkpoint_dir / run_name / "vocabulary.json")
            np.save(
                checkpoint_dir / run_name / "doc_topic_distributions.npy",
                self.doc_topic_distributions,
            )

    @override
    @classmethod
    def load_checkpointed_model(
        cls, checkpoint_dir, run_name, map_location=None
    ) -> "DirichletVAE":
        """
        Loads a trained DVAE model from the specified checkpoint directory and run name.

        Args:
            checkpoint_dir (str or Path): The directory where the checkpoints are saved.
            run_name (str): The name of the run whose checkpoint you want to load.
            map_location (str or torch.device, optional): Device to map the model to.
                Defaults to None, which uses the device specified in the checkpoint.

        Returns:
            DirichletVAE: The loaded model instance.
        """
        dvae = DVAE.load_model(checkpoint_dir, run_name, map_location)
        doc_topic_distributions = np.load(
            checkpoint_dir / run_name / "doc_topic_distributions.npy"
        )
        instance = cls(
            num_topics=dvae.num_topics,
            num_documents=dvae.num_documents,
            beta=dvae.beta,
        )
        instance.vocab_size = dvae.vocab_size
        instance.vocab_path = checkpoint_dir / run_name / "vocabulary.json"
        instance.doc_topic_distributions = doc_topic_distributions
        instance.dvae = dvae
        instance.run_dir = checkpoint_dir / run_name

        return instance

    @override
    def predict_topic_vocab_distributions(
        self,
    ) -> Float[torch.Tensor, "num_topics vocab_size"]:
        """Predicts the topic vocabulary scores (real values). Dirichlet VAE does not constrain the scores to be probabilities.

        Returns:
            Float[torch.Tensor, "num_topics num_top_words"]: The topic vocabulary scores.
        """
        return self.dvae.decoder.weight.detach().cpu().T

    @override
    def predict_topics(self) -> Float[torch.Tensor, "num_docs num_topics"]:
        return torch.tensor(self.doc_topic_distributions)

    @override
    def display_topics(self, top_k: int = 25) -> None:
        self._get_topic_interpreter(top_k).display_topics()

    @override
    def get_topic_descriptions(self, top_k: int = 25) -> list[str]:
        return self._get_topic_interpreter(top_k).interpreted_topics

    @override
    def _get_topic_interpreter(self, top_k: int = 25) -> NaiveTopicInterpreter:
        if self.dvae is None:
            raise ValueError("Model has not been trained yet.")

        # Grab extra top values if we have intrusion indices to filter.
        if self._intrusion_top_indices_to_filter is not None:
            max_num_intrusions = max(
                len(v) for v in self._intrusion_top_indices_to_filter.values()
            )
        else:
            max_num_intrusions = 0

        topic_vocab_distributions = self.predict_topic_vocab_distributions()

        indices = []
        for k in range(self.num_topics):
            top_words = torch.topk(
                topic_vocab_distributions[k], top_k + max_num_intrusions
            ).indices
            indices.append(top_words.tolist())

        interpreter = NaiveTopicInterpreter(
            top_k, indices, self.vocab_path, self._intrusion_top_indices_to_filter
        )
        return interpreter
