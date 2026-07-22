import json

from typing_extensions import override

from mechanistic_topic_models.config import FEATURES_BASE_PATH, SAE_VOCABULARY_AUG_FILE_NAME
from mechanistic_topic_models.features.sae_filtered_feature_ids.base import (
    SAEFilteredFeatureIds,
)


class SAEFilteredFeatureIdsByFracNonzero(SAEFilteredFeatureIds):
    def __init__(self, gemma_model_id: str, sae_id: str, threshold: float):
        super().__init__(gemma_model_id, sae_id)
        self.threshold = threshold
        self.feature_descriptions_aug_path = (
            FEATURES_BASE_PATH / gemma_model_id / sae_id / SAE_VOCABULARY_AUG_FILE_NAME
        )

        if not self.feature_descriptions_aug_path.exists():
            raise FileNotFoundError(
                f"Augmented feature descriptions not found at {self.feature_descriptions_aug_path}. Please manually run the relevant notebooks in `notebooks/sae_features_exploration/`."
            )

    @property
    def attributes_to_cache(self) -> list:
        return ["threshold"]

    @property
    @override
    def cache_path(self):
        """
        The path to the caching directory for the feature.
        """
        processed_values = []

        for key in self.attributes_to_cache:
            if not hasattr(self, key):
                raise AttributeError(
                    f"{key} is not an attribute of the feature but was specified in "
                    f"attributes_to_cache. Make sure it is set or remove it from the list."
                )
            value = getattr(self, key)
            processed_values.append(f"{key}_{value}")

        path = (
            FEATURES_BASE_PATH
            / self.gemma_model_id
            / self.sae_id
            / self.feature_name
            / "_".join(processed_values)
        )
        path.mkdir(exist_ok=True, parents=True)

        return path

    @property
    def feature_name(self):
        return "filtered_ids/frac_nonzero"

    @override
    def _precompute_sae_feature_ids(self) -> set[int]:
        with open(self.feature_descriptions_aug_path, "r") as file:
            features_aug = json.load(file)

        if len(features_aug) < len(self.feature_descriptions):
            print(
                f"Warning: Augmented feature descriptions are missing {len(self.feature_descriptions) - len(features_aug)} features."
            )

        filtered_feature_ids = set()

        for feature in features_aug.values():
            if feature["frac_nonzero"] < self.threshold:
                filtered_feature_ids.add(feature["index"])

        return filtered_feature_ids
