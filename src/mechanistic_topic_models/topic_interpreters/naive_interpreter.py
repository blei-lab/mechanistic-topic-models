import json
from pathlib import Path
from typing import Optional

from typing_extensions import override

from mechanistic_topic_models.topic_interpreters.interpreter_abc import TopicInterpreterABC
from mechanistic_topic_models.topic_interpreters.topic_summarization import (
    summarize_topics_with_llm,
)


class NaiveTopicInterpreter(TopicInterpreterABC):
    """Interprets topics based on word indices and a vocabulary file.

    This class is designed to map word indices to their corresponding terms
    using a provided vocabulary file. It supports interpreting topics from
    their top words and displaying them in a human-readable format.

    Attributes:
        indices (list[list[int]]): A list of lists, where each inner list contains indices for a topic.
        vocab_file (Path): Path to the JSON file containing the vocabulary.
        vocab (dict): A dictionary mapping indices to terms, loaded from the vocabulary file.
        top_indices_to_filter (Optional[dict[int, set[int]]]): A dictionary mapping topic indices to sets of indices to filter out.
    """

    def __init__(
        self,
        top_k: int,
        indices: list[list[int]],
        vocab_file: Path,
        top_indices_to_filter: Optional[dict[int, list[int]]] = None,
    ):
        """Initializes the NaiveTopicInterpreter with indices and a vocabulary file.

        Args:
            indices (list[list[int]]): A list of lists, where each inner list contains indices for a topic.
            vocab_file (Path): Path to the JSON file containing the vocabulary.
        """
        self.top_k = top_k
        self.indices = indices
        self.vocab_file = vocab_file
        self.vocab = self.load_vocab_dict()
        if top_indices_to_filter is not None:
            self.top_indices_to_filter = {k: set(v) for k, v in top_indices_to_filter.items()}
        else:
            self.top_indices_to_filter = None

        self._top_descriptions_per_topic = None

    def load_vocab_dict(self) -> dict[int, str]:
        """Loads the vocabulary from a JSON file.

        Returns:
            dict: A dictionary mapping indices to terms, loaded from the provided vocabulary file.
        """
        vocab_dict = json.load(open(self.vocab_file))
        vocab_dict = {int(k): v for k, v in vocab_dict.items()}  # Cast keys to int
        return vocab_dict

    @property
    @override
    def interpreted_topics(self) -> list[list[str]]:
        if self._top_descriptions_per_topic is None:
            self._top_descriptions_per_topic = []

            for topic_idx, topic in enumerate(self.indices):
                top_descriptions = []
                self._top_descriptions_per_topic.append(top_descriptions)

                for top_idx, feature_idx in enumerate(topic):
                    if self.top_indices_to_filter is not None:
                        if top_idx in self.top_indices_to_filter.get(topic_idx, []):
                            continue
                        if len(top_descriptions) == self.top_k:
                            break

                    top_descriptions.append(self.vocab[feature_idx])

        return self._top_descriptions_per_topic

    @override
    def display_topic(
        self, topic_idx: int, topic_summaries: Optional[list[str]] = None
    ) -> None:
        topic_summary_str = (
            f" ({topic_summaries[topic_idx]})" if topic_summaries is not None else ""
        )
        print(f"Topic {topic_idx}{topic_summary_str}")
        print(", ".join(self.interpreted_topics[topic_idx]))
        print()

    @override
    def summarize_topics(
        self,
        summary_length: int = 3,
        summary_unit: str = "words",
        llm_model_name: str = "gpt-4o-mini-2024-07-18",
        temperature: float = 0,
    ) -> list[str]:
        interpreted_topics = self.interpreted_topics

        return summarize_topics_with_llm(
            interpreted_topics,
            "word",
            summary_length,
            summary_unit,
            llm_model_name,
            temperature,
        )
