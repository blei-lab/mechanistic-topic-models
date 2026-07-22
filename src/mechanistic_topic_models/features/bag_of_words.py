import json

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

from mechanistic_topic_models.dataset.h5_handler import (
    FixedLength1DTensorH5Reader,
    FixedLength1DTensorH5Writer,
)
from mechanistic_topic_models.features import BaseFeature
from mechanistic_topic_models.features.constants import (
    PATH_BAG_OF_WORDS_DATA,
    PATH_BAG_OF_WORDS_VOCABULARY,
)


class BagOfWords(BaseFeature):
    """
    Compute the bag of words representation using scikit-learn's CountVectorizer.
    """

    def __init__(
        self,
        min_df: int = 10,
        max_df: float = 0.9,
        token_pattern=r"\b[\w-]*[a-zA-Z][\w-]{2,}\b",
    ):
        super().__init__()
        self.min_df = min_df
        self.max_df = max_df
        self.token_pattern = token_pattern
        self._vocabulary_size = None

    @property
    def attributes_to_cache(self) -> list:
        return ["min_df", "max_df"]

    @property
    def feature_name(self):
        return "bag_of_words"

    def get_vocabulary_path(self):
        return self.cache_path / PATH_BAG_OF_WORDS_VOCABULARY

    def _read_batch_from_cache_remapped(self, indices) -> np.ndarray:
        bag_of_words_path = self.cache_path / PATH_BAG_OF_WORDS_DATA
        with FixedLength1DTensorH5Reader(bag_of_words_path) as reader:
            return np.array([reader.read_data(idx) for idx in indices])

    @property
    def vocabulary_size(self) -> int:
        """
        Get the size of the vocabulary.

        Returns:
            int: The size of the vocabulary.
        """
        if self._vocabulary_size is None:
            if not self.get_vocabulary_path().exists():
                raise ValueError("Vocabulary is not precomputed yet, precompute first.")
            with open(self.get_vocabulary_path()) as f:
                self._vocabulary_size = len(json.load(f))
        return self._vocabulary_size

    def _precompute(self):
        """
        Precompute bag of words features and save them to the cache.
        """
        vectorizer = CountVectorizer(
            stop_words="english",
            min_df=self.min_df,
            max_df=self.max_df,
            token_pattern=self.token_pattern,
        )
        documents = [
            self.corpus_dataset.get_document_text(i) for i in range(len(self.corpus_dataset))
        ]
        word_count_vector = vectorizer.fit_transform(documents)
        vocabulary = {index: term for term, index in vectorizer.vocabulary_.items()}

        bag_of_words_path = self.cache_path / PATH_BAG_OF_WORDS_DATA

        with open(self.get_vocabulary_path(), "w") as f:
            json.dump(vocabulary, f)
        self._vocabulary_size = len(vocabulary)

        bag_of_words = word_count_vector.toarray()
        lengths = bag_of_words.sum(axis=1)

        with FixedLength1DTensorH5Writer(bag_of_words_path, self._vocabulary_size) as writer:
            writer.write_data(bag_of_words, lengths)
