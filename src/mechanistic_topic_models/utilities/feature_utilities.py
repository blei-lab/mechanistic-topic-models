import hashlib
import json
from enum import Enum


class CacheAttributeOption(Enum):
    HASHED = "hashed"
    LITERAL = "literal"


def get_value_to_cache(feature, key: str, attribute_option: CacheAttributeOption) -> str:
    if attribute_option == CacheAttributeOption.HASHED:
        return hashlib.md5(str(getattr(feature, key)).encode()).hexdigest()[:8]
    else:
        return getattr(feature, key)


def get_feature_descriptions(
    gemma_model_id: str, sae_id: str, feature_ids: list[int]
) -> list[str]:
    """
    Get the feature descriptions for the given feature IDs.
    """
    import mechanistic_topic_models.config as config

    with open(
        config.FEATURES_BASE_PATH / gemma_model_id / sae_id / config.SAE_VOCABULARY_FILE_NAME,
        "r",
        encoding="utf-8",
    ) as file:
        # The structure of the file is a dictionary with the feature ID as the key
        features = json.load(file)

    return [features[str(feature_id)] for feature_id in feature_ids]
