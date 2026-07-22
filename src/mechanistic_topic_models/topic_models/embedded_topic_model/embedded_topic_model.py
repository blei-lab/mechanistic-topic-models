import json
import shutil
from pathlib import Path
from typing import Optional, Union

import numpy as np
import scipy.sparse as sp
import torch
from jaxtyping import Float
from names_generator import generate_name
from tqdm import tqdm
from typing_extensions import override

from mechanistic_topic_models.dataset import CorpusDataset
from mechanistic_topic_models.features import BagOfWords
from mechanistic_topic_models.topic_interpreters.naive_interpreter import NaiveTopicInterpreter
from mechanistic_topic_models.topic_models.embedded_topic_model._model import ETM
from mechanistic_topic_models.topic_models.topic_model_abc import TopicModelABC
from mechanistic_topic_models.utilities.model_utilities import _tensor_dataset


class EmbeddedTopicModel(TopicModelABC):
    """Embedded Topic Model. Uses the code from the original paper, https://github.com/adjidieng/ETM/."""

    def __init__(
        self,
        num_topics: int,
        num_documents: int,
        t_hidden_size: int = 800,
        rho_size: int = 300,
        emsize: int = 300,
        theta_act_type: str = "relu",
        train_embeddings: bool = True,
        enc_drop: float = 0.0,
        bow_norm: bool = True,
    ):
        self.num_topics = num_topics
        self.num_documents = num_documents
        self.t_hidden_size = t_hidden_size
        self.rho_size = rho_size
        self.emsize = emsize
        self.theta_act_type = theta_act_type
        self.train_embeddings = train_embeddings
        self.enc_drop = enc_drop
        self.bow_norm = bow_norm

        self.vocab_size = None
        self.vocab_path = None
        self.doc_topic_distributions = None
        self.etm = None

    def _load_embeddings(self, embeddings_path: Path, vocab: dict[str, int]) -> torch.Tensor:
        """
        Load embeddings from a file and return a tensor whose rows are ordered by the indices in `vocab`.

        Each line in the file should be formatted as:
            word val1 val2 ... valN

        Args:
            embeddings_path (Path): Path to the embeddings file.
            vocab (dict): A dictionary mapping words to their integer indices.

        Returns:
            torch.Tensor: The embeddings tensor of shape [len(vocab), embedding_dim].
        """
        embedding_dim = None
        embedding_dict = {}

        with open(embeddings_path, "r", encoding="utf-8") as f:
            for line in tqdm(f, desc="Loading embeddings"):
                parts = line.strip().split()
                word, *str_values = parts
                if word in vocab:
                    if embedding_dim is None:
                        embedding_dim = len(str_values)
                    embedding_dict[word] = [float(val) for val in str_values]

        if len(embedding_dict) < len(vocab):
            # raise ValueError("Not all words in the vocabulary have embeddings.")
            print(
                f"Warning: Only {len(embedding_dict)} out of {len(vocab)} words in the vocabulary have embeddings."
            )

        embeddings_tensor = torch.zeros(len(vocab), embedding_dim, dtype=torch.float32)

        for word, idx in vocab.items():
            if word in embedding_dict:
                embeddings_tensor[idx] = torch.tensor(
                    embedding_dict[word], dtype=torch.float32
                )
            else:
                print(f"Warning: No embedding found for word '{word}'.")

        return embeddings_tensor

    def fit(
        self,
        corpus_dataset: CorpusDataset,
        corpus_valid_dataset: Optional[CorpusDataset] = None,
        soup_nuts_dir: Optional[Union[Path, str]] = None,
        min_df: int = 3,
        max_df: float = 0.9,
        num_epochs: int = 1000,
        batch_size: int = 1,
        optimizer_type: str = "adam",
        lr: float = 0.005,
        wdecay: float = 1.2e-6,
        use_document_completion_valid: bool = True,
        early_stopping_patience: Optional[int] = None,
        early_stopping_min_delta: float = 0.0,
        checkpoint_dir: Optional[Union[Path, str]] = None,
        run_name: Optional[str] = None,
        use_wandb: bool = False,
        wandb_project: str = "mtm_etm",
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
            splits = {}

            if use_document_completion_valid:
                split_names = ["train", "test_1", "test_2"]
            else:
                split_names = ["train", "test"]

            for split_name in split_names:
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
            train_dataset = corpus_dataset.with_feature(ETM.FEATURE_KEY, self.bag_of_words)
            train_dataset.precompute_features()
            splits = {
                "train": train_dataset,
            }
            self.vocab_size = self.bag_of_words.vocabulary_size
            self.vocab_path = self.bag_of_words.get_vocab_path()

        if not self.train_embeddings:
            if soup_nuts_dir is None:
                raise ValueError(
                    "If train_embeddings is False, soup_nuts_dir must be provided to load the embeddings."
                )
            with open(soup_nuts_dir / "vocab.json", "r") as f:
                vocab = json.load(f)
            embeddings = self._load_embeddings(soup_nuts_dir / "embeddings.txt", vocab)
        else:
            embeddings = None

        self.etm = ETM(
            num_topics=self.num_topics,
            vocab_size=self.vocab_size,
            t_hidden_size=self.t_hidden_size,
            rho_size=self.rho_size,
            emsize=self.emsize,
            theta_act_type=self.theta_act_type,
            embeddings=embeddings,
            train_embeddings=self.train_embeddings,
            enc_drop=self.enc_drop,
            bow_norm=self.bow_norm,
        )
        self.etm.fit_model(
            splits,
            num_epochs=num_epochs,
            batch_size=batch_size,
            optimizer_type=optimizer_type,
            lr=lr,
            wdecay=wdecay,
            use_document_completion_valid=use_document_completion_valid,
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
            run_name = Path(self.etm.trainer.checkpoint_callback.best_model_path).parent.name

            self.etm = ETM.load_model(checkpoint_dir, run_name, map_location=self.etm.device)

        # Predict the document-topic distributions.
        self.doc_topic_distributions = (
            self.etm.predict_thetas(splits["train"], batch_size).cpu().numpy()
        )

        # Save the vocabulary and document-topic distributions.
        if checkpoint_dir is not None:
            self.run_dir = Path(checkpoint_dir) / run_name
            shutil.copy(self.vocab_path, self.run_dir / "vocabulary.json")
            np.save(
                self.run_dir / "doc_topic_distributions.npy",
                self.doc_topic_distributions,
            )

    @override
    @classmethod
    def load_checkpointed_model(
        cls, checkpoint_dir, run_name, map_location=None
    ) -> "EmbeddedTopicModel":
        """
        Loads a trained ETM model from the specified checkpoint directory and run name.

        Args:
            checkpoint_dir (str or Path): The directory where the checkpoints are saved.
            run_name (str): The name of the run whose checkpoint you want to load.
            map_location (str or torch.device, optional): Device to map the model to.
                Defaults to None, which uses the device specified in the checkpoint.

        Returns:
            EmbeddedTopicModel: The loaded model instance.
        """
        run_dir = Path(checkpoint_dir) / run_name
        etm = ETM.load_model(checkpoint_dir, run_name, map_location)
        doc_topic_distributions = np.load(run_dir / "doc_topic_distributions.npy")

        instance = cls(
            num_topics=etm.num_topics,
            num_documents=etm.num_documents,
            t_hidden_size=etm.t_hidden_size,
            rho_size=etm.rho_size,
            emsize=etm.emsize,
            theta_act_type=etm.theta_act_type,
            train_embeddings=etm.train_embeddings,
            enc_drop=etm.enc_drop,
            bow_norm=etm.bow_norm,
        )
        instance.vocab_size = etm.vocab_size
        instance.vocab_path = run_dir / "vocabulary.json"
        instance.doc_topic_distributions = doc_topic_distributions
        instance.etm = etm
        instance.run_dir = run_dir

        return instance

    @override
    def predict_topic_vocab_distributions(
        self,
    ) -> Float[torch.Tensor, "num_topics vocab_size"]:
        return self.etm.get_beta().detach().cpu()

    @override
    def predict_topics(self) -> Float[torch.Tensor, "num_docs num_topics"]:
        return torch.tensor(self.doc_topic_distributions)

    @override
    def _get_topic_interpreter(self, top_k: int = 25) -> NaiveTopicInterpreter:
        if self.etm is None:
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

    @override
    def display_topics(self, top_k: int = 25) -> None:
        self._get_topic_interpreter(top_k).display_topics(self.topic_summaries)

    @override
    def get_topic_descriptions(self, top_k: int = 25) -> list[str]:
        return self._get_topic_interpreter(top_k).interpreted_topics

    # @override
    # @property
    # def topic_summaries(self) -> list[str]:
    #     if self._topic_summaries is None:
    #         self.summarize_topics()

    #     return self._topic_summaries
