import json
from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch
import wandb
from bertopic import BERTopic
from bertopic.representation import KeyBERTInspired
from jaxtyping import Float
from lightning.pytorch import seed_everything
from lightning.pytorch.loggers import WandbLogger
from names_generator import generate_name
from sklearn.feature_extraction.text import CountVectorizer
from transformers import pipeline
from typing_extensions import override
from umap import UMAP

from mechanistic_topic_models.dataset import CorpusDataset
from mechanistic_topic_models.topic_interpreters.topic_summarization import (
    summarize_topics_with_llm,
)
from mechanistic_topic_models.topic_models.topic_model_abc import TopicModelABC
from mechanistic_topic_models.utilities import get_best_device


class BERTopicModel(TopicModelABC):
    """Topic model using BERTopic. Wraps the `bertopic` library."""

    def __init__(
        self,
        num_topics: int,
        num_documents: int,
        min_topic_size: int = 10,
        top_n_words: int = 25,
        use_keybertinspired: bool = False,
        embedding_model: Optional[str] = None,
        hf_embedding_model: Optional[str] = None,
        hf_half_precision: bool = True,
        umap_num_neighbors: int = 15,
        umap_num_components: int = 5,
    ):
        if embedding_model is not None and hf_embedding_model is not None:
            raise ValueError(
                "Please provide either `embedding_model` or `hf_embedding_model`, not both."
            )
        self.num_topics = num_topics
        self.num_documents = num_documents
        self.min_topic_size = min_topic_size
        self.top_n_words = top_n_words
        self.use_keybertinspired = use_keybertinspired
        self.embedding_model = embedding_model
        self.hf_embedding_model = hf_embedding_model
        self.hf_half_precision = hf_half_precision
        self.umap_num_neighbors = umap_num_neighbors
        self.umap_num_components = umap_num_components

        self.doc_topic_distributions = None
        self.bertopic = None

    def fit(
        self,
        corpus_dataset: CorpusDataset,
        token_pattern: Optional[str] = r"\b[\w-]*[a-zA-Z][\w-]{2,}\b",
        checkpoint_dir: Optional[Union[Path, str]] = None,
        use_wandb: bool = False,
        wandb_project: str = "mtm_bertopic",
        run_name: Optional[str] = None,
        verbose: bool = False,
        soup_nuts_dir: Optional[Union[Path, str]] = None,
        seed: Optional[int] = None,
    ):
        if soup_nuts_dir is None:
            count_vectorizer = CountVectorizer(
                stop_words="english",
                token_pattern=token_pattern,
            )
        else:
            with open(Path(soup_nuts_dir) / "vocab.json", "r") as f:
                c_tf_idf_vocab = json.load(f)
            count_vectorizer = CountVectorizer(vocabulary=c_tf_idf_vocab, analyzer=str.split)
            token_pattern = None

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
                    "min_topic_size": self.min_topic_size,
                    "top_n_words": self.top_n_words,
                    "use_keybertinspired": self.use_keybertinspired,
                    "embedding_model": self.embedding_model,
                    "hf_embedding_model": self.hf_embedding_model,
                    "hf_half_precision": self.hf_half_precision,
                    "umap_num_neighbors": self.umap_num_neighbors,
                    "umap_num_components": self.umap_num_components,
                    "token_pattern": token_pattern,
                    "soup_nuts_dir": soup_nuts_dir,
                    "seed": seed,
                }
            )

        documents = [corpus_dataset.get_document_text(i) for i in range(len(corpus_dataset))]

        if self.hf_embedding_model is not None:
            embedding_model = pipeline(
                "feature-extraction",
                model=self.hf_embedding_model,
                device=get_best_device(),
                torch_dtype=torch.float16 if self.hf_half_precision else torch.float32,
            )
        else:
            embedding_model = self.embedding_model

        umap_model = UMAP(
            n_neighbors=self.umap_num_neighbors,
            n_components=self.umap_num_components,
            min_dist=0.0,
            metric="cosine",
            random_state=seed,
        )

        if self.use_keybertinspired:
            representation_model = KeyBERTInspired(top_n_words=self.top_n_words)
        else:
            representation_model = None

        if seed is not None:
            seed_everything(seed)

        self.bertopic = BERTopic(
            nr_topics=self.num_topics,
            min_topic_size=self.min_topic_size,
            top_n_words=self.top_n_words,
            calculate_probabilities=True,
            vectorizer_model=count_vectorizer,
            embedding_model=embedding_model,
            umap_model=umap_model,
            representation_model=representation_model,
            soup_nuts_dir=str(soup_nuts_dir),
            verbose=verbose,
        )
        _, probabilities = self.bertopic.fit_transform(documents)
        self.doc_topic_distributions = np.column_stack(
            (probabilities, 1 - probabilities.sum(axis=1))
        )

        if checkpoint_dir is not None:
            self.run_dir = Path(checkpoint_dir) / run_name
            self.run_dir.mkdir(parents=True, exist_ok=True)

            print(f"Saving model to {self.run_dir}")
            self.bertopic.save(
                self.run_dir / "model.safetensors",
                "safetensors",
                save_ctfidf=True,
                save_embedding_model=embedding_model,
            )
            np.save(self.run_dir / "doc_topic_dists.npy", self.doc_topic_distributions)

    @override
    @classmethod
    def load_checkpointed_model(
        cls, checkpoint_dir: Union[Path, str], run_name: str, map_location=None
    ) -> "BERTopicModel":
        run_dir = Path(checkpoint_dir) / run_name
        print(f"Loading model from {run_dir}")
        bertopic = BERTopic.load(run_dir / "model.safetensors")
        doc_topic_distributions = np.load(run_dir / "doc_topic_dists.npy")
        num_documents, num_topics = doc_topic_distributions.shape

        instance = cls(
            num_topics=num_topics,
            num_documents=num_documents,
            min_topic_size=bertopic.min_topic_size,
            top_n_words=bertopic.top_n_words,
            use_keybertinspired=bertopic.representation_model is not None,
            embedding_model=bertopic.embedding_model,
            hf_embedding_model=None,
            hf_half_precision=None,
            umap_num_components=None,  # UMAP model is not saved
        )
        instance.doc_topic_distributions = doc_topic_distributions
        instance.bertopic = bertopic
        instance.run_dir = run_dir

        return instance

    def get_top_word_indices(self, top_k: int = 25) -> torch.Tensor:
        # Used to compute automated topic coherence metrics.
        vocabulary = self.bertopic.vectorizer_model.vocabulary_
        topic_descriptions = self.get_topic_descriptions(top_k)
        top_word_indices = [
            [vocabulary[word] for word in topic] for topic in topic_descriptions
        ]
        top_word_indices = torch.tensor(top_word_indices, dtype=torch.long)

        return top_word_indices

    @override
    def predict_topic_vocab_distributions(
        self,
    ) -> Float[torch.Tensor, "num_topics num_top_words"]:
        """Predicts the topic vocabulary scores. Only the top 10 words are considered by BERTopic.

        Returns:
            Float[torch.Tensor, "num_topics num_top_words"]: The c-TF-IDF scores for the top words per topic.
        """
        return torch.tensor(
            [[tfidf for _, tfidf in topic] for topic in self.bertopic.get_topics().values()]
        )

    @override
    def predict_topics(self) -> Float[torch.Tensor, "num_docs num_topics"]:
        return torch.tensor(self.doc_topic_distributions)

    @override
    def _get_topic_interpreter(self, top_k: int = -1):
        raise NotImplementedError("BERTopic does not support topic interpretation.")

    @override
    def get_topic_descriptions(self, top_k: int = 25) -> list[list[str]]:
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

        # The topics_dict contains a topic with key -1 for outliers.
        topics_dict = self.bertopic.get_topics()

        descriptions = [
            [
                word
                for word, _ in topics_dict[(i if i < len(topics_dict) - 1 else -1)][
                    : top_k + max_num_intrusions
                ]
            ]
            for i in range(self.num_topics)
        ]

        if self._intrusion_top_indices_to_filter is not None:
            # Filter out the intrusion indices from the descriptions
            for topic_idx, intrusion_indices in self._intrusion_top_indices_to_filter.items():
                descriptions[topic_idx] = [
                    word
                    for idx, word in enumerate(descriptions[topic_idx])
                    if idx not in intrusion_indices
                ][:top_k]

        return descriptions

    @override
    def summarize_topics(
        self,
        top_k: int = 10,
        summary_length: int = 3,
        summary_unit: str = "words",
        llm_model_name: str = "gpt-4o-mini-2024-07-18",
        temperature: float = 0,
    ) -> list[str]:
        # Check if we can load the summaries from the cache
        if self.run_dir is not None:
            summary_dir = self.run_dir / "summaries" / llm_model_name
            summary_dir.mkdir(parents=True, exist_ok=True)
            summary_filename = f"{top_k}k_{temperature}t_{summary_length}{summary_unit}.txt"
            filepath = summary_dir / summary_filename

            if filepath.exists():
                with open(filepath, "r") as f:
                    topic_summaries = f.read().splitlines()
                print(f"Loaded topic summaries from {filepath}")
                self._topic_summaries = topic_summaries

                return topic_summaries

        # If not, generate the summaries and cache them if run_dir is specified
        interpreted_topics = self.get_topic_descriptions(top_k)
        topic_summaries = summarize_topics_with_llm(
            interpreted_topics,
            "word",
            summary_length,
            summary_unit,
            llm_model_name,
        )
        self._topic_summaries = topic_summaries

        if self.run_dir is not None:
            with open(filepath, "w") as f:
                f.write("\n".join(topic_summaries))
            print(f"Saved topic summaries to {filepath}")
        else:
            print("No run_dir specified. Summaries not saved to disk.")

        return topic_summaries

    # @override
    # @property
    # def topic_summaries(self) -> list[str]:
    #     if self._topic_summaries is None:
    #         self.summarize_topics()

    #     return self._topic_summaries

    @override
    def display_topics(self):
        descriptions = self.get_topic_descriptions(self.top_n_words)
        print()

        for i, topic in enumerate(descriptions):
            print(f"Topic {i}")
            print(", ".join(topic))
            print()
