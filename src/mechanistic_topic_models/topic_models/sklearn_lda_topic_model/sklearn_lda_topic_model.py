import json
import shutil
from pathlib import Path
from typing import Optional, Union

import numpy as np
import scipy.sparse as sp
import torch
import wandb
from jaxtyping import Float
from joblib import dump, load, parallel_config
from lightning.pytorch.loggers import WandbLogger
from names_generator import generate_name
from sklearn.decomposition import LatentDirichletAllocation
from typing_extensions import override

from mechanistic_topic_models.config import BASE_PATH
from mechanistic_topic_models.dataset import CorpusDataset
from mechanistic_topic_models.features import BagOfWords
from mechanistic_topic_models.topic_interpreters.naive_interpreter import NaiveTopicInterpreter
from mechanistic_topic_models.topic_models.topic_model_abc import TopicModelABC
from mechanistic_topic_models.utilities.model_utilities import save_topics


class SklearnLDATopicModel(TopicModelABC):
    """Topic model using scikit-learn's implementation of LDA."""

    FEATURE_KEY = "bag_of_words"

    def __init__(
        self, num_documents: int, num_topics: int, alpha: float = 5.0, beta: float = 0.01
    ):
        self.num_topics = num_topics
        self.num_documents = num_documents
        self.alpha = alpha
        self.beta = beta

        self.vocab_size = None
        self.vocab_path = None
        self.lda = None
        self.doc_topic_distributions = None

    def fit(
        self,
        corpus_dataset: CorpusDataset,
        learning_method: str = "batch",
        num_epochs: int = 10,
        batch_size: int = 128,
        use_early_stopping: bool = True,
        early_stopping_min_delta: Float = 0.1,
        early_stopping_eval_every: int = 1,
        checkpoint_dir: Optional[Union[Path, str]] = None,
        use_wandb: bool = False,
        wandb_project: str = "mtm_sklearn_lda",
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
            dtm = sp.load_npz(soup_nuts_dir / "train.dtm.npz").toarray()

            self.vocab_size = dtm.shape[1]
            self.vocab_path = soup_nuts_dir / "inverted_vocab.json"

            if not self.vocab_path.exists():
                with open(soup_nuts_dir / "vocab.json", "r") as f:
                    vocab = json.load(f)
                inverted_vocab = {v: k for k, v in vocab.items()}
                with open(self.vocab_path, "w") as f:
                    json.dump(inverted_vocab, f)
        else:
            feature_key = SklearnLDATopicModel.FEATURE_KEY
            self.bag_of_words = BagOfWords(min_df=min_df, max_df=max_df)
            dataset_with_bow = corpus_dataset.with_feature(feature_key, self.bag_of_words)
            dataset_with_bow.precompute_features()
            dtm = np.array([example[feature_key] for example in dataset_with_bow])

            self.vocab_size = self.bag_of_words.vocabulary_size
            self.vocab_path = self.bag_of_words.get_vocab_path()

        kwargs = dict(
            n_components=self.num_topics,
            doc_topic_prior=self.alpha / self.num_topics,
            topic_word_prior=self.beta,
            learning_method=learning_method,
            max_iter=num_epochs,
            batch_size=batch_size,  # only used if learning_method is 'online'
            n_jobs=-1,
            verbose=2 if verbose else 0,
            random_state=seed,
        )

        if use_early_stopping:
            kwargs["evaluate_every"] = early_stopping_eval_every
            kwargs["perp_tol"] = early_stopping_min_delta

        if run_name is None:
            run_name = generate_name()

        if use_wandb:
            if wandb.run is not None:
                wandb.finish()

            wandb_logger = WandbLogger(project=wandb_project, name=run_name)
            wandb_hyperparams = kwargs.copy()
            wandb_hyperparams["num_documents"] = self.num_documents
            wandb_hyperparams["vocab_size"] = self.vocab_size
            wandb_logger.log_hyperparams(wandb_hyperparams)

        print(f"# docs: {self.num_documents}, vocab size: {self.vocab_size}")
        self.lda = LatentDirichletAllocation(**kwargs)

        # Set temp folder to avoid device out of memory error with joblib
        with parallel_config(
            backend="loky", temp_folder=BASE_PATH / "tmp", n_jobs=num_workers
        ):
            self.lda.fit(dtm)

        self.doc_topic_distributions = self.lda.transform(dtm)

        log_likelihood = self.lda.score(dtm)
        perplexity = self.lda.perplexity(dtm)

        print(f"Log Likelihood: {log_likelihood:.2f}")
        print(f"Perplexity: {perplexity:.2f}")

        if checkpoint_dir is not None:
            self.run_dir = Path(checkpoint_dir) / run_name
            self.run_dir.mkdir(parents=True, exist_ok=True)
            print(f"Saving model to {self.run_dir}")

            dump(self.lda, self.run_dir / "lda_model.joblib")
            dump(
                self.doc_topic_distributions,
                self.run_dir / "doc_topic_distributions.joblib",
            )
            shutil.copy(self.vocab_path, self.run_dir / "vocabulary.json")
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
            wandb_logger.log_metrics(
                {"train/log_likelihood": log_likelihood, "train/perplexity": perplexity}
            )

    @override
    @classmethod
    def load_checkpointed_model(
        cls, checkpoint_dir: Union[Path, str], run_name: str, map_location=None
    ) -> "SklearnLDATopicModel":
        run_dir = Path(checkpoint_dir) / run_name
        lda = load(run_dir / "lda_model.joblib")
        doc_topic_distributions = load(run_dir / "doc_topic_distributions.joblib")
        print(f"Model loaded successfully from {run_dir}")

        num_topics, vocab_size = lda.components_.shape
        num_documents = doc_topic_distributions.shape[0]

        instance = cls(
            num_documents=num_documents,
            num_topics=num_topics,
            alpha=lda.doc_topic_prior * num_topics,
            beta=lda.topic_word_prior,
        )
        instance.vocab_size = vocab_size
        instance.vocab_path = run_dir / "vocabulary.json"
        instance.lda = lda
        instance.doc_topic_distributions = doc_topic_distributions
        instance.run_dir = run_dir

        return instance

    @override
    def predict_topic_vocab_distributions(
        self,
    ) -> Float[torch.Tensor, "num_topics vocab_size"]:
        return torch.tensor(
            self.lda.components_ / self.lda.components_.sum(axis=1, keepdims=True)
        )

    @override
    def predict_topics(
        self,
    ) -> Float[torch.Tensor, "num_docs num_topics"]:
        return torch.tensor(self.doc_topic_distributions)

    @override
    def _get_topic_interpreter(self, top_k: int = 25) -> NaiveTopicInterpreter:
        if self.lda is None:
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
            topic = self.lda.components_[k]
            indices.append(topic.argsort()[: -(top_k + max_num_intrusions) - 1 : -1])

        return NaiveTopicInterpreter(top_k, indices, self.vocab_path)

    @override
    def display_topics(self, top_k: int = 25) -> None:
        self._get_topic_interpreter(top_k).display_topics(self.topic_summaries)

    @override
    def get_topic_descriptions(self, top_k=25) -> list[list[str]]:
        return self._get_topic_interpreter(top_k).interpreted_topics

    # @override
    # @property
    # def topic_summaries(self) -> list[str]:
    #     if self._topic_summaries is None:
    #         self.summarize_topics()

    #     return self._topic_summaries
