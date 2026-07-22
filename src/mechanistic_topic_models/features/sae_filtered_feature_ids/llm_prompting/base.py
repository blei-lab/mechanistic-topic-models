import json
from abc import abstractmethod
from concurrent.futures import ThreadPoolExecutor, as_completed

import pydantic
from tqdm import tqdm
from typing_extensions import override

from mechanistic_topic_models.blackbox_llm import (
    OpenAILLM,
)
from mechanistic_topic_models.config import FEATURES_BASE_PATH
from mechanistic_topic_models.features.constants import PATH_HASHED_ATTRIBUTES
from mechanistic_topic_models.features.sae_filtered_feature_ids.base import (
    SAEFilteredFeatureIds,
)
from mechanistic_topic_models.utilities.feature_utilities import (
    CacheAttributeOption,
    get_value_to_cache,
)


class SAEFilteredFeatureIdsByPrompting(SAEFilteredFeatureIds):
    """
    The abstract base class for all SAE filtered feature IDs by blackbox LLM prompting.

    Attributes:
        llm (StructuredBlackboxLLM): The blackbox LLM.
        llm_model_name (str): The name of the LLM model.
        starting_batch_size (int): The starting batch size for the LLM.
        max_retry_attempts (int): The maximum number of retry attempts for the LLM.
        min_batch_size (int): The minimum batch size for the LLM.
        n_jobs (int): The number of jobs to run in parallel.
    """

    def __init__(
        self,
        gemma_model_id: str,
        sae_id: str,
        llm_model_name: str = "gpt-4o-mini-2024-07-18",
        starting_batch_size: int = 20,
        max_retry_attempts: int = 2,
        min_batch_size: int = 5,
        n_jobs: int = 24,
    ):
        super().__init__(gemma_model_id, sae_id)
        self.llm = OpenAILLM(llm_model_name)
        self.llm_model_name = llm_model_name
        self.starting_batch_size = starting_batch_size
        self.max_retry_attempts = max_retry_attempts
        self.min_batch_size = min_batch_size
        self.n_jobs = n_jobs

    @property
    def attributes_to_cache(self) -> list[tuple[str, bool]]:
        """
        The attributes to include in the cache path.
        The second element of the tuple is an enum indicating whether the attribute is hashed.
        """
        return [("llm_model_name", CacheAttributeOption.LITERAL)]

    @property
    @override
    def cache_path(self):
        """
        The path to the caching directory for the feature.
        """
        # if the init has additional arguments, make a subdirectory with the arguments values
        processed_values = []

        for key, attribute_option in self.attributes_to_cache:
            if not hasattr(self, key):
                raise AttributeError(
                    f"{key} is not an attribute of the feature but was specified in "
                    f"attributes_to_cache. Make sure it is set or remove it from the list."
                )
            value = get_value_to_cache(self, key, attribute_option)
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

    @override
    def _precompute(self):
        """
        Precompute and save the filtered feature ids.
        Also cache a file with the original values of the hashed attribute to cache values.
        """
        super()._precompute()
        hashed_attributes_to_cache = [
            a for a, o in self.attributes_to_cache if o == CacheAttributeOption.HASHED
        ]

        if len(hashed_attributes_to_cache) > 0:
            with open(self.cache_path / PATH_HASHED_ATTRIBUTES, "w") as f:
                json.dump(
                    {a: getattr(self, a) for a in hashed_attributes_to_cache},
                    f,
                    indent=4,
                )

    @override
    def _precompute_sae_feature_ids(self) -> set[int]:
        """
        Divides the SAE features into batches and processes them in parallel,
        showing progress with tqdm.
        """
        filtered_features = set()

        # Convert to list and sort for consistent batching
        initial_list = sorted(self.feature_descriptions.keys())

        # Create batches
        batches = [
            set(initial_list[i : i + self.starting_batch_size])
            for i in range(0, len(initial_list), self.starting_batch_size)
        ]

        if self.n_jobs == 1:
            # Process batches sequentially with a progress bar
            for batch in tqdm(batches, desc="Processing batches (sequential)"):
                filtered_batch = self._filter_batch(batch)
                filtered_features.update(filtered_batch)
        else:
            # Process batches in parallel with a progress bar
            with ThreadPoolExecutor(max_workers=self.n_jobs) as executor:
                future_to_batch = {
                    executor.submit(self._filter_batch, batch): batch for batch in batches
                }
                # Wrap as_completed with tqdm to track progress
                for future in tqdm(
                    as_completed(future_to_batch),
                    total=len(batches),
                    desc="Processing batches (parallel)",
                ):
                    batch = future_to_batch[future]
                    try:
                        filtered_batch = future.result()
                        filtered_features.update(filtered_batch)
                    except Exception as exc:
                        print(
                            f"Batch {min(batch)} to {max(batch)} generated an exception: {exc}"
                        )

        return filtered_features

    def _get_batch_feature_description_str(self, features: set[int]) -> str:
        """
        Get the descriptions for the features in a batch.

        Returns a string of the form:
        ```
        feature_id: description
        feature_id: description
        ...
        ```
        """
        features = {feature: self.feature_descriptions[feature] for feature in features}
        return "".join(
            [f"{feature}: {description}\n" for feature, description in features.items()]
        )

    def _filter_batch(self, batch: set[int]) -> set[int]:
        """
        Filters a batch of features and handles the logic to deal with
        possible errors due to the LLM not being able to process the batch.
        """
        if not batch:
            return set()

        last_exception = None
        for attempt in range(1, self.max_retry_attempts + 1):
            try:
                return self._attempt_filter_batch(batch)
            except Exception as e:
                print(
                    f"Error processing batch number with features {min(batch)} to {max(batch)} on attempt {attempt}: {e}"
                )
                last_exception = e

        if len(batch) >= self.min_batch_size:
            mid = len(batch) // 2

            left_batch = set(list(batch)[:mid])
            right_batch = set(list(batch)[mid:])

            left = self._filter_batch(left_batch)
            right = self._filter_batch(right_batch)
            return left.union(right)
        else:
            raise last_exception

    def _attempt_filter_batch(self, batch: set[int]) -> set[int]:
        """
        Tries to filter a batch of features and but doesn't handle errors.
        """
        response = self.llm.structured_prompt(
            system_prompt=self._base_prompt,
            user_prompt=self._get_batch_feature_description_str(batch),
            response_schema=self._response_schema,
        )
        return self._process_responses(response, batch)

    @property
    @abstractmethod
    def _response_schema(self) -> pydantic.BaseModel:
        """
        The response schema for the LLM. Must be a Pydantic BaseModel.

        For example:
        ```
            class PrefilterCategoryResponse(BaseModel):
                feature_id: int
                reasoning: str
                category: PrefilterCategory


            class BatchedPrefilterCategoryResponses(BaseModel):
                responses: list[PrefilterCategoryResponse]
        ```

        See https://platform.openai.com/docs/guides/structured-outputs#json-mode.
        For more information on how to define the response schema.
        """
        pass

    @property
    @abstractmethod
    def _base_prompt(self) -> str:
        """
        The base prompt for the LLM.
        """
        pass

    @abstractmethod
    def _process_responses(
        self, responses: dict[str, any], original_features: set[int]
    ) -> set[int]:
        """
        Checks to see if the responses from adhere to the schema and returns the filtered features
        extraced from the responses.

        Args:
            batched_response: The response from the LLM. Should be a dictionary adhering to
                the response schema.
            original_features: The original features that were sent to the LLM.
        """
        pass
