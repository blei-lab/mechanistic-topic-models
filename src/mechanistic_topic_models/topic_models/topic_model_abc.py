import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional, Union

import torch
from jaxtyping import Float

from mechanistic_topic_models.eval import get_intrusion_alternate_results


class TopicModelABC(ABC):
    """Abstract base class for a topic model.

    This class defines the interface for any topic modeling algorithm. It includes methods
    for training the model, getting the learned topics, and retrieving document-topic distributions.
    """

    num_topics: int
    num_documents: int
    run_dir: Optional[Path] = None

    _topic_summaries: Optional[list[str]] = None
    _intrusion_top_indices_to_filter: Optional[dict[int, list[int]]] = None

    @abstractmethod
    def fit(
        self,
        dataset: torch.utils.data.Dataset,
        num_epochs: int,
        batch_size: int,
        learning_rate: float,
    ):
        """Trains the topic model.

        Args:
            dataset (torch.utils.data.Dataset): The dataset to train the model on.
            num_epochs (int): The number of epochs to train the model.
            batch_size (int): The number of documents in each batch during training.
            learning_rate (float): The learning rate for the optimization process.
        """
        pass

    @classmethod
    @abstractmethod
    def load_checkpointed_model(
        cls,
        checkpoint_dir: Union[str, Path],
        run_name: str,
        map_location: Optional[Union[str, torch.device]] = None,
    ) -> "TopicModelABC":
        """Loads a trained model from a checkpoint.

        Args:
            checkpoint_dir (Union[str, Path]): The directory where the checkpoints are saved.
            run_name (str): The name of the run whose checkpoint you want to load.
            map_location (Optional[Union[str, torch.device]]): Device to map the model to.
                Defaults to None, which uses the device specified in the checkpoint.

        Returns:
            TopicModelABC: The loaded model.
        """
        pass

    @abstractmethod
    def predict_topic_vocab_distributions(
        self,
    ) -> Float[torch.Tensor, "num_topics vocab_size"]:
        """Predicts the vocabulary distribution for each topic.

        Returns:
            Float[torch.Tensor, "num_topics vocab_size"]: A tensor of size (num_topics, vocab_size)
            where each row corresponds to a topic, and each column represents the distribution of
            that topic across the vocabulary.
        """
        pass

    @abstractmethod
    def predict_topics(
        self,
    ) -> Float[torch.Tensor, "num_docs num_topics"]:
        """Predicts the topic distribution for each document.

        Returns:
            Float[torch.Tensor, "num_docs num_topics"]: A tensor of size
            (num_docs, num_topics) where each row corresponds to a document, and each
            column represents the distribution of that document across the topics.
        """
        pass

    @abstractmethod
    def display_topics(self, *, top_k: int = 10) -> None:
        """Displays the learned topics in human-readable format.

        Args:
            top_k (int): The number of top words to display for each topic.
        """
        pass

    @abstractmethod
    def get_topic_descriptions(self, top_k: int = 10) -> list[list[str]]:
        """Get the top words for each topic.

        Args:
            top_k (int): The number of top words to return for each topic.

        Returns:
            list[list[str]]: A list of lists of strings, where each inner list contains the top words
            or features for a topic.
        """
        pass

    @abstractmethod
    def _get_topic_interpreter(self, top_k: int = 10):
        """Get the topic interpreter for the model.

        Args:
            top_k (int): The number of top words to return for each topic.

        Returns:
            TopicInterpreterABC: The topic interpreter for the model.
        """
        pass

    @property
    def topic_summaries(self) -> list[str]:
        # For the grid search, do not compute the topic summaries after training.
        return [""] * self.num_topics

    def summarize_topics(
        self,
        top_k: int = 10,
        summary_length: int = 3,
        summary_unit: str = "words",
        llm_model_name: str = "gpt-4o-mini-2024-07-18",
        temperature: float = 0,
    ) -> list[str]:
        """Computes and sets the topic summaries using an LLM. Utilizes a cache if run_dir is specified.

        Args:
            top_k (int): The number of top features to use to summarize for each topic.
            summary_length (int): The desired length of the summary.
            summary_unit (str): The unit of measurement for the summary length. Defaults to "words".
            llm_model_name (str): The name of the LLM to use. Defaults to "gpt-4o-mini-2024-07-18".
            temperature (float): The temperature parameter for the LLM. Defaults to 0.

        Returns:
            list[str]: A list of summaries, one for each topic.
        """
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
        interpreter = self._get_topic_interpreter(top_k)
        topic_summaries = interpreter.summarize_topics(
            summary_length, summary_unit, llm_model_name, temperature
        )
        self._topic_summaries = topic_summaries

        if self.run_dir is not None:
            with open(filepath, "w") as f:
                f.write("\n".join(topic_summaries))
            print(f"Saved topic summaries to {filepath}")
        else:
            print("No run_dir specified. Summaries not saved to disk.")

        return topic_summaries

    def set_intrusion_top_indices_to_filter(
        self,
        top_k: int = 12,
        llm_model_name: str = "gpt-4o-mini-2024-07-18",
        temperature: float = 0,
        num_jobs: int = 1,
        use_save_path: bool = False,
    ) -> None:
        """Computes, caches, and sets the top indices to filter post-training. Will query the LLM to find the indices that do not belong among each topic's top features.

        Args:
            top_k (int): The maximum number of top indices to filter.
            llm_model_name (str): The name of the LLM to use for filtering.
            temperature (float): The temperature parameter for the LLM.
            num_jobs (int): The number of parallel jobs to run.
            use_save_path (bool): Whether to save the results to the model's run directory.
        """
        if self.run_dir is None:
            raise ValueError("Model has not been trained yet. Please train the model first.")

        top_indices_filename = (
            self.run_dir / "intrusion_alt" / llm_model_name / f"top_indices_{top_k}.json"
        )

        if self._intrusion_top_indices_to_filter is None and not top_indices_filename.exists():
            print(f"Computing and caching alternate intrusion task (k={top_k})...")
            save_path = top_indices_filename.parent / f"responses_{top_k}.jsonl"
            results = get_intrusion_alternate_results(
                self,
                top_k=top_k,
                llm_model_name=llm_model_name,
                temperature=temperature,
                num_jobs=num_jobs,
                save_path=save_path if use_save_path else None,
            )
            top_indices_filename.parent.mkdir(parents=True, exist_ok=True)
            with open(top_indices_filename, "w") as f:
                json.dump(results, f)
        else:
            print(f"Found cached alternate intrusion results (k={top_k}).")
            with open(top_indices_filename, "r") as f:
                results = json.load(f)

        self._intrusion_top_indices_to_filter = {int(k): v for k, v in results.items()}
