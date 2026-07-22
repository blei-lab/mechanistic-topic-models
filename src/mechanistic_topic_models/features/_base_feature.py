"""
Contains the base class for all document features.
"""

from abc import ABC, abstractmethod

from torch.utils.data import Dataset

from mechanistic_topic_models.dataset import CorpusDataset


class BaseFeature(ABC, Dataset):
    """
    Abstract base class for all document features: BagOfWord, LLMActivations, etc.

    A feature is a transformation of a document's raw text.
    It can build on other features.
    features should be precomputed and saved to disk to speed up the training process.

    feature instances might have parameters passed to the constructor, which will change
    the resulting feature. The cache path should create a subdirectory for each set of
    such parameters. The `attributes_to_cache` property should return a list of these parameters.
    """

    def __init__(self):
        self._corpus_dataset = None

    @property
    def corpus_dataset(self):
        """
        The corpus dataset associated with the feature.
        """
        if not self._corpus_dataset:
            raise ValueError(
                "The feature is either not yet associated to a corpus dataset, "
                "or this dataset has not yet been precomputed.\n"
                "Register the feature to a corpus dataset, and call"
                "`precompute_features()` on the corpus dataset."
            )
        return self._corpus_dataset

    @property
    @abstractmethod
    def attributes_to_cache(self) -> list:
        """
        Returns a list of the attributes that impact the feature and that should be cached.
        """
        return []

    @property
    @abstractmethod
    def feature_name(self):
        """
        The name of the feature.
        """
        pass

    @abstractmethod
    def _precompute(self):
        """
        The method that actually precomputes the features.
        """
        pass

    def read_batch_from_cache(self, indices):
        """
        Get multiple items from the cache using their symbolic indices.
        """
        if self.corpus_dataset.remap_index is not None:
            indices = self.corpus_dataset.remap_indices(indices)

        return self._read_batch_from_cache_remapped(indices)

    @abstractmethod
    def _read_batch_from_cache_remapped(self, indices):
        """
        Get multiple items from the cache using their true indices.

        Assumes that the indices are already remapped from their symbolic indices.
        """
        pass

    def bind_to_corpus_dataset(self, corpus_dataset: CorpusDataset):
        """
        Bind the feature to a corpus dataset.
        """
        if self._corpus_dataset:
            raise ValueError(
                "The feature is already associated with a corpus dataset. "
                "Create a new instance of the feature for a different corpus dataset."
            )
        self._corpus_dataset = corpus_dataset

    @property
    def cache_path(self):
        """
        The path to the caching directory for the feature.
        """
        path = self.corpus_dataset.corpus_path / self.feature_name
        # if the init has additional arguments, make a subdirectory with the arguments values
        for key in self.attributes_to_cache:
            if not hasattr(self, key):
                raise AttributeError(
                    f"{key} is not an attribute of the feature but was specified in "
                    f"attributes_to_cache. Make sure it is set or remove it from the list."
                )

        path = path / "_".join(
            [f"{key}_{getattr(self, key)}" for key in self.attributes_to_cache]
        )
        path.mkdir(exist_ok=True, parents=True)
        return path

    def __len__(self):
        return len(self.corpus_dataset)

    def __getitem__(self, idx):
        return self.read_item_from_cache(idx)

    def get_all(self):
        """
        Get all features from the cache.
        """
        return self.read_batch_from_cache(list(range(len(self.corpus_dataset))))

    def _cache_is_empty(self):
        """
        Check if the cache is empty.
        """
        return not self.cache_path.exists() or not list(self.cache_path.iterdir())

    def precompute_if_not_cached(self):
        """
        Precompute the features for the entire corpus and save them to the cache.
        If the cache folder is not empty, the features will not be recomputed.
        (Delete the cache folder to force recomputation.)
        """
        if self._cache_is_empty():
            self._precompute()

    def read_item_from_cache(self, idx):
        """
        Get an item from the cache.
        """
        return self.read_batch_from_cache([idx])[0]
