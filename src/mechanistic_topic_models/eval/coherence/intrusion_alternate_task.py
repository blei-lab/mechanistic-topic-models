"""Calculate the alternate intrusion results for a given topic model."""

import json
from collections import defaultdict
from pathlib import Path
from typing import Callable, Optional, Union

import pydantic

from mechanistic_topic_models.blackbox_llm import (
    InvalidLLMResponseError,
    OpenAILLM,
)
from mechanistic_topic_models.eval.coherence.utils import (
    TopicExample,
    batch_and_prompt,
    safe_partial_format,
)
from mechanistic_topic_models.prompts.intrusion_alternate import (
    INTRUSION_ALTERNATE_BASE_PROMPT,
    MECHANISTIC_EXAMPLES,
    WORD_EXAMPLES,
    IntrusionAlternateResponses,
)
from mechanistic_topic_models.utilities import is_mechanistic_topic_model


def _process_responses(
    save_path: Optional[Union[Path, str]],
) -> Callable:
    def _process_responses_helper(
        response: pydantic.BaseModel, examples: list[TopicExample], batch: set[int]
    ) -> dict[int, list[int]]:
        """
        Checks to see if the responses from adhere to the schema and returns the filtered features
        extracted from the responses.

        Args:
            responses: The responses from the LLM that adhere to the response schema.
            examples: The examples that were sent to the LLM.
            batch: The indices of the batch of examples that were sent to the LLM.

        Returns:
            A dictionary mapping topic ID to the list of intrusion feature IDs.
        """
        nonlocal save_path

        responses = response.responses

        num_response = len(responses)
        num_examples = len(batch)

        result = defaultdict(list)

        if num_examples != num_response:
            raise InvalidLLMResponseError(
                f"The number of responses, {num_response}, does not match the number of example, {num_examples}, each example should have a response"
            )

        for response_item, example_idx in zip(responses, batch):
            example = examples[example_idx]
            if response_item.topic_id != example.topic_id:
                raise InvalidLLMResponseError(
                    f"The topic ID in the response, {response_item.topic_id}, does not match the example, {example.topic_id}"
                )

            intrusion_ids = [
                response_item.intrusion_id_1,
                response_item.intrusion_id_2,
            ]

            for intrusion_id in intrusion_ids:
                if intrusion_id != -1 and intrusion_id not in range(
                    1, len(example.features) + 1
                ):
                    raise InvalidLLMResponseError(
                        f"The ID, {intrusion_id}, in the response is out of range for the example, {example.topic_id}"
                    )

            # Remove -1 values from the intrusion_ids list
            intrusion_ids = [
                intrusion_id for intrusion_id in intrusion_ids if intrusion_id != -1
            ]

            # Adjust the IDs to be 0-indexed
            result[example.topic_id - 1] = [intrusion_id - 1 for intrusion_id in intrusion_ids]

        if save_path is not None:
            with open(save_path, "a") as f:
                for response_item in responses:
                    json.dump(
                        {
                            "topic_id": response_item.topic_id - 1,
                            "intrusion_ids": intrusion_ids,
                            "reasoning": response_item.reasoning,
                        },
                        f,
                    )
                    f.write("\n")

        return result

    return _process_responses_helper


def get_intrusion_alternate_results(
    model: "TopicModelABC",
    top_k: int = 12,
    llm_model_name: str = "gpt-4o-mini-2024-07-18",
    temperature: float = 0,
    starting_batch_size: int = 1,
    max_retry_attempts: int = 2,
    min_batch_size: int = 1,
    num_jobs: int = 1,
    save_path: Optional[Union[Path, str]] = None,
) -> dict[int, list[int]]:
    """
    Get the alternate intrusion results for a given topic model.

    This function provides the topics as-is to the LLM and asks it to identify any features that are out of place.

    Args:
        model (TopicModelABC): The trained topic model to evaluate.
        top_k (int): Number of top features per topic to use for intrusion.
        llm_model_name (str): Name of the LLM to use for querying.
        temperature (float): Temperature for the LLM response.
        starting_batch_size (int): Initial batch size for parallel LLM queries.
        max_retry_attempts (int): Maximum number of retries for failed LLM batches.
        min_batch_size (int): Minimum batch size to fall back to during retries.
        num_jobs (int): Number of parallel jobs to run when prompting the LLM.
        save_path (Optional[Union[Path, str]]): Path to save the LLM responses.

    Returns:
        dict[int, list[int]]: A dictionary mapping topic ID to its intrusion feature IDs.
    """
    if save_path is not None:
        if num_jobs > 1:
            raise ValueError(
                "The save_path option is not compatible with multiple jobs. Please set num_jobs to 1."
            )
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        if save_path.exists():
            save_path.unlink()

    topics = model.get_topic_descriptions(top_k)
    topic_examples = []

    for topic_idx in range(len(topics)):
        topic_example = TopicExample(
            topic_idx + 1,
            topics[topic_idx],
        )
        topic_examples.append(topic_example)

    if is_mechanistic_topic_model(model):
        feature_type = "feature"
        prompt_examples = MECHANISTIC_EXAMPLES
    else:
        feature_type = "word"
        prompt_examples = WORD_EXAMPLES

    system_prompt = safe_partial_format(
        INTRUSION_ALTERNATE_BASE_PROMPT,
        feature_type=feature_type,
        **prompt_examples,
    )

    results = batch_and_prompt(
        OpenAILLM(llm_model_name),
        topic_examples,
        system_prompt,
        IntrusionAlternateResponses,
        _process_responses(save_path),
        temperature,
        starting_batch_size,
        max_retry_attempts,
        min_batch_size,
        num_jobs,
    )

    return results
