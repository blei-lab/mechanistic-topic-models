import json
from abc import abstractmethod

import torch
from jaxtyping import Int
from typing_extensions import override

from mechanistic_topic_models.config import FEATURES_BASE_PATH, SAE_VOCABULARY_FILE_NAME
from mechanistic_topic_models.features import BaseFeature
from mechanistic_topic_models.features.constants import (
    PATH_FEATURE_IDS,
    PATH_FEATURE_IDS_DESCRIPTIONS_KEPT,
    PATH_FEATURE_IDS_DESCRIPTIONS_REMOVED,
)


class SAEFilteredFeatureIds(BaseFeature):
    """
    The abstract base class for all SAE filtered feature IDs.
    The IDs are cached as a text file, one ID per line.
    """

    def __init__(self, gemma_model_id: str, sae_id: str):
        super().__init__()
        self.gemma_model_id = gemma_model_id
        self.sae_id = sae_id
        with open(
            FEATURES_BASE_PATH / gemma_model_id / sae_id / SAE_VOCABULARY_FILE_NAME, "r"
        ) as file:
            features = json.load(file)

        self._feature_descriptions = {int(k): v for k, v in features.items()}

        # We keep a tensor to avoid memory issues
        self._feature_ids_tensor: Int[torch.Tensor, "n_features"] = None
        self._feature_ids: list[int] = None

    @property
    def feature_descriptions(self) -> dict[int, str]:
        return self._feature_descriptions

    @property
    def feature_ids(self) -> list[int]:
        """
        Returns the filtered feature IDs.
        """
        if self._feature_ids is None or self._feature_ids_tensor is None:
            self._load_and_set_feature_ids_from_cache()

        return self._feature_ids

    @property
    def attributes_to_cache(self) -> list:
        return []

    @abstractmethod
    def _precompute_sae_feature_ids(self) -> set[int]:
        """
        Precompute the SAE filtered feature indices.

        Returns:
            set[int]: The indices of the SAE filtered features.
        """
        pass

    def _load_and_set_feature_ids_from_cache(self):
        """
        Load the filtered feature ids from the cache and sets
        the _feature_ids attribute as well as the _feature_ids_tensor attribute.
        """
        feature_ids_file_path = self.cache_path / PATH_FEATURE_IDS
        with open(feature_ids_file_path, "r") as f:
            self._feature_ids = [int(line.strip()) for line in f.readlines()]
            self._feature_ids_tensor = torch.tensor(self._feature_ids, dtype=torch.int16)

    def _read_batch_from_cache_remapped(
        self, indices
    ) -> list[Int[torch.Tensor, "n_features"]]:
        if self._feature_ids is None or self._feature_ids_tensor is None:
            self._load_and_set_feature_ids_from_cache()

        return [
            self._feature_ids_tensor.view(*self._feature_ids_tensor.shape) for _ in indices
        ]

    @override
    def _precompute(self):
        """
        Precompute and save the filtered feature ids.

        In addition to saving the feature IDs, we also save the feature descriptions of
        both the features that are kept and filtered out.
        """
        feature_ids = sorted(list(self._precompute_sae_feature_ids()))

        feature_ids_file_path = self.cache_path / PATH_FEATURE_IDS
        feature_ids_descriptions_kept_file_path = (
            self.cache_path / PATH_FEATURE_IDS_DESCRIPTIONS_KEPT
        )
        feature_ids_descriptions_removed_file_path = (
            self.cache_path / PATH_FEATURE_IDS_DESCRIPTIONS_REMOVED
        )

        # Save the feature IDs
        with open(feature_ids_file_path, "w") as f:
            for index in feature_ids:
                f.write(f"{index}\n")

        # Save the feature descriptions as a txt file
        # with NUMBER. DESCRIPTION
        # TODO: Ensure that there are no missing descriptions
        with open(feature_ids_descriptions_kept_file_path, "w") as f:
            for index in feature_ids:
                f.write(f"{index}. {self._feature_descriptions.get(index, '[UNK]')}\n")

        # Save the feature descriptions as a txt file
        # with NUMBER. DESCRIPTION
        with open(feature_ids_descriptions_removed_file_path, "w") as f:
            for index in self._feature_descriptions:
                if index not in feature_ids:
                    f.write(f"{index}. {self._feature_descriptions.get(index, '[UNK]')}\n")
