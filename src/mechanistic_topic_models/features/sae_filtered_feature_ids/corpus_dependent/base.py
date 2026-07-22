from abc import abstractmethod
from copy import deepcopy
from typing import Optional

import numpy as np
from tqdm import tqdm
from typing_extensions import override

from mechanistic_topic_models.features.sae_activations import SAEActivations
from mechanistic_topic_models.features.sae_filtered_feature_ids.base import (
    SAEFilteredFeatureIds,
)


class SAEFilteredFeatureIdsByCorpus(SAEFilteredFeatureIds):
    """
    The abstract base class for all SAE filtered feature IDs that are dependent on the corpus.

    Attributes:
        num_docs (Optional[int]): The number of documents to subset, or None for the whole dataset.
        max_tokens (Optional[int]): The maximum number of tokens to consider in each document, or None for all tokens.
        sample (bool): Whether to sample documents, or use the first `num_docs`.
        seed (int): The seed for sampling.
    """

    def __init__(
        self,
        gemma_model_id: str,
        sae_id: str,
        num_docs: Optional[int] = None,
        max_tokens: Optional[int] = None,
        sample: bool = False,
        seed: int = 0,
    ):
        if num_docs is None and sample:
            raise ValueError("Cannot sample without specifying the number of documents.")

        super().__init__(gemma_model_id, sae_id)
        self.num_docs = num_docs
        self.max_tokens = max_tokens
        self.sample = sample
        self.seed = seed

        self.sae_activations = None

    @property
    def attributes_to_cache(self) -> list[str]:
        attributes_to_cache = ["gemma_model_id", "sae_id"]
        if self.max_tokens is not None:
            attributes_to_cache.append("max_tokens")
        if self.num_docs is not None:
            attributes_to_cache += ["num_docs", "sample"]

        return attributes_to_cache

    @abstractmethod
    def _initialize_statistics(self, num_sae_features: int):
        """
        Initialize the corpus-level statistics for the SAE features needed for feature selection.
        """
        pass

    @abstractmethod
    def _accumulate_per_document_statistics(self, doc):
        """
        Accumulates the per-document statistics for the SAE features in document `doc` into the corpus-level statistics.
        """
        pass

    @abstractmethod
    def _compute_selected_features(self) -> set[int]:
        """
        Select the features based on the computed corpus-level statistics for the SAE features.
        """
        pass

    def set_sae_activations(self, sae_activations):
        """
        Set the SAE activations feature to use for feature selection.
        """
        if (
            sae_activations.gemma_model_id != self.gemma_model_id
            or sae_activations.sae_id != self.sae_id
        ):
            raise ValueError(
                "SAE activations must have the same gemma_model_id and sae_id as this filtered feature."
            )
        if not isinstance(sae_activations, SAEActivations) and self.max_tokens is not None:
            raise ValueError(
                "SAE activations must be of type SAEActivations to use max_tokens."
            )

        self.sae_activations = deepcopy(sae_activations)

    @override
    def _precompute_sae_feature_ids(self) -> set[int]:
        """
        Precompute SAE activations. Then iterate over the corpus and accumulate per-document statistics for the SAE features.
        Then select the SAE features IDs to include based on these statistics.
        """
        if self.sae_activations is None:
            raise ValueError(
                "SAE activations feature is not set. Please set it before calling this method."
            )

        feature_key = self.sae_activations.feature_name
        dataset_with_activations = self.corpus_dataset.with_feature(
            feature_key, self.sae_activations
        )
        dataset_with_activations.precompute_features()
        data_point = dataset_with_activations[0][feature_key]
        # if it is tuple take the first element
        data_point = data_point[0] if isinstance(data_point, tuple) else data_point
        num_sae_features = data_point.size(dim=-1)

        self._initialize_statistics(num_sae_features)

        if self.sample:
            np.random.seed(self.seed)
            num_docs_to_iterate = self.num_docs
            doc_indices = np.random.choice(
                range(len(self.corpus_dataset)),
                size=num_docs_to_iterate,
                replace=False,
            )
        else:
            num_docs_to_iterate = len(self.corpus_dataset)
            doc_indices = range(num_docs_to_iterate)

        for doc_idx in tqdm(doc_indices):
            if self.max_tokens is None:
                data_point = dataset_with_activations[doc_idx][feature_key]
            else:
                data_point = dataset_with_activations[doc_idx][feature_key][: self.max_tokens]

            # if it is tuple take the first element
            doc = data_point[0] if isinstance(data_point, tuple) else data_point
            self._accumulate_per_document_statistics(doc)

        return self._compute_selected_features()

    def _select_features_by_ranking(
        self, sorted_feature_ids: list[int], num_features_total: int
    ) -> set[int]:
        """
        Helper method.
        Select the features given the ranking of all features present in the corpus according to the statistics.
        """
        filtered_feature_set = set()

        for feature_id in sorted_feature_ids[:num_features_total]:
            filtered_feature_set.add(feature_id)

            if len(filtered_feature_set) == self.num_features:
                break

        if len(filtered_feature_set) < self.num_features:
            print(
                f"Warning: only found {len(filtered_feature_set)} features, less than the requested {self.num_features}."
            )

        print(
            f"{len(filtered_feature_set)} / {num_features_total} features selected from the corpus."
        )

        return filtered_feature_set
