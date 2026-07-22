from typing import Optional, Union

import torch
from typing_extensions import override

from mechanistic_topic_models.features.sae_filtered_feature_ids.corpus_dependent.base import (
    SAEFilteredFeatureIdsByCorpus,
)


class SAEFilteredFeatureIdsByMaxDocumentFrequency(SAEFilteredFeatureIdsByCorpus):
    """
    This class is a corpus-specific filtered feature ID set that filters out features that are present in more than `max_df` documents.

    Args:
        max_df (Union[float, int]): The maximum document frequency for a feature to be kept. If a float, it should be between 0 and 1, representing the fraction of documents. If an int, it represents the absolute number of documents.
        min_value (Optiona[Union[float, int]]): The minimum value for a feature at the document level to be counted as present. If None, all nonzero values are considered.
    """

    def __init__(
        self,
        gemma_model_id: str,
        sae_id: str,
        max_df: Union[float, int],
        min_value: Optional[Union[float, int]] = None,
        num_docs: Optional[int] = None,
        max_tokens: Optional[int] = None,
        sample: bool = False,
        seed: int = 0,
    ):
        if isinstance(max_df, float) and (max_df < 0 or max_df > 1):
            raise ValueError("max_df must be between 0 and 1 when it is a float.")

        super().__init__(gemma_model_id, sae_id, num_docs, max_tokens, sample, seed)
        self.max_df = max_df
        self.min_value = min_value

        self.document_frequencies = None

    @property
    def feature_name(self):
        return "filtered_ids/max_df"

    @property
    @override
    def attributes_to_cache(self) -> list[str]:
        attributes_to_cache = super().attributes_to_cache
        attributes_to_cache.insert(2, "max_df")
        if self.min_value is not None:
            attributes_to_cache.insert(3, "min_value")
        return attributes_to_cache

    @override
    def _initialize_statistics(self, num_sae_features: int):
        self.document_frequencies = torch.zeros(num_sae_features)

    @override
    def _accumulate_per_document_statistics(self, doc):
        # If the activations are the token level, take the mean over the tokens.
        if len(doc.shape) == 2:
            doc = doc.mean(dim=0)

        if self.min_value is None:
            self.document_frequencies += (doc > 0).float()
        else:
            self.document_frequencies += (doc >= self.min_value).float()

    @override
    def _compute_selected_features(self) -> set[int]:
        if isinstance(self.max_df, float):
            num_docs = len(self.corpus_dataset) if self.num_docs is None else self.num_docs
            max_df = int(self.max_df * num_docs)
        else:
            max_df = self.max_df

        selected_features = set(torch.where(self.document_frequencies <= max_df)[0].tolist())
        return selected_features
