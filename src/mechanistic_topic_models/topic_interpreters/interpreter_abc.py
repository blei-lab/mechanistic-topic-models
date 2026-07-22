from abc import ABC, abstractmethod


class TopicInterpreterABC(ABC):
    """Abstract base class for interpreting topics in a topic model.

    This class defines the interface for any topic interpreter. Subclasses
    must implement methods for interpreting topics based on indices
    and displaying the results in a human-readable format.
    """

    @property
    @abstractmethod
    def interpreted_topics(self) -> list:
        """
        This method should be implemented to map indices to their corresponding
        explanations based on a vocabulary file and optionally perform additional processing.

        Returns:
            list: A list of interpreted topics, where each topic is represented as a list of objects.
        """
        pass

    @abstractmethod
    def display_topic(self, topic_idx: int, *args, **kwargs) -> None:
        """Abstract method to display the interpreted topic at the given index.

        Args:
            topic_idx (int): The index of the topic to display.
        """
        pass

    @abstractmethod
    def summarize_topics(self, *args, **kwargs) -> list[str]:
        """Abstract method to summarize the interpreted topics."""
        pass

    def display_topics(self, *args, **kwargs) -> None:
        """Method to display the interpreted topics in human-readable format."""
        print()
        for topic_idx in range(len(self.interpreted_topics)):
            self.display_topic(topic_idx, *args, **kwargs)
