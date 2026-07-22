import json

import pydantic
from typing_extensions import override

from mechanistic_topic_models.blackbox_llm import (
    InvalidLLMResponseError,
)
from mechanistic_topic_models.features.sae_filtered_feature_ids.llm_prompting.base import (
    SAEFilteredFeatureIdsByPrompting,
)
from mechanistic_topic_models.prompts import (
    PREFILTER_BASE_PROMPT,
    BatchedPrefilterCategoryResponses,
    PrefilterCategory,
)


class SAEPrefilteredFeatureIds(SAEFilteredFeatureIdsByPrompting):
    def __init__(
        self,
        gemma_model_id: str,
        sae_id: str,
        llm_model_name: str = "gpt-4o-mini-2024-07-18",
        starting_batch_size: int = 100,
        max_retry_attempts: int = 2,
        min_batch_size: int = 5,
        n_jobs: int = 24,
    ):
        self.feature_categories = {}
        self.reasoning = {}

        super().__init__(
            gemma_model_id=gemma_model_id,
            sae_id=sae_id,
            llm_model_name=llm_model_name,
            starting_batch_size=starting_batch_size,
            max_retry_attempts=max_retry_attempts,
            min_batch_size=min_batch_size,
            n_jobs=n_jobs,
        )

    @property
    def feature_name(self):
        return "filtered_ids/llm_prefilter"

    def save_diagnostics(self, diagnostics_file_path: str):
        """
        Save the diagnostics to a file.
        """
        with open(diagnostics_file_path, "w") as f:
            all_data = []
            for feature_id, category in self.feature_categories.items():
                data = {
                    "feature_id": feature_id,
                    "category": category,
                    "reasoning": self.reasoning[feature_id],
                }
                all_data.append(data)
            f.write(json.dumps(all_data, indent=4))

    def load_from_diagnostics(self, diagnostics_file_path: str):
        """
        Load the diagnostics from a file.
        """
        with open(diagnostics_file_path) as f:
            all_data = json.loads(f.read())
            for data in all_data:
                feature_id = data["feature_id"]
                self.feature_categories[feature_id] = data["category"]
                self.reasoning[feature_id] = data["reasoning"]

    @override
    def _process_responses(
        self, response: pydantic.BaseModel, original_features: set[int]
    ) -> set[int]:
        """
        Check the responses from the LLM.
        """
        responses = response.responses

        num_response = len(responses)
        num_features = len(original_features)

        filtered_set = set()

        if num_features != num_response:
            raise InvalidLLMResponseError(
                f"The number of responses, {num_response}, does not match the number of features, {num_features}, each feature should be classified into a category"
            )

        for response_item in responses:
            feature_id = response_item.feature_id
            print(
                f"f_id: {feature_id}, cat: {response_item.category}, reasoning: {response_item.reasoning}"
            )

            if feature_id not in original_features:
                raise InvalidLLMResponseError(
                    f"Feature ID {feature_id} is not in the batched features"
                )

            if response_item.category == PrefilterCategory.other.value:
                filtered_set.add(feature_id)

            self.feature_categories[feature_id] = response_item.category
            self.reasoning[feature_id] = response_item.reasoning

        return filtered_set

    @override
    @property
    def _response_schema(self) -> pydantic.BaseModel:
        return BatchedPrefilterCategoryResponses

    @override
    @property
    def _base_prompt(self) -> str:
        return PREFILTER_BASE_PROMPT
