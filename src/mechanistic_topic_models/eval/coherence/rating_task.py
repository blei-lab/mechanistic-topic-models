from collections import defaultdict
from typing import Optional

import numpy as np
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
from mechanistic_topic_models.prompts.coherence_rating import (
    COHERENCE_RATING_BASE_PROMPT,
    MECHANISTIC_EXAMPLES,
    WORD_EXAMPLES,
    CoherenceRatingResponses,
)
from mechanistic_topic_models.utilities import is_mechanistic_topic_model


def _process_responses(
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
        A dictionary mapping topic ID to coherence rating for each topic in the batch.
    """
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

        result[response_item.topic_id - 1].append(response_item.coherence_rating)

    return result


def get_coherence_ratings(
    model: "TopicModelABC",
    top_k: int = 10,
    num_samples_per_topic: int = 1,
    do_shuffle: bool = False,
    llm_model_name: str = "gpt-4o-mini-2024-07-18",
    temperature: float = 1.0,
    starting_batch_size: int = 1,
    max_retry_attempts: int = 2,
    min_batch_size: int = 1,
    num_jobs: int = 1,
    seed: Optional[int] = 42,
) -> list[float]:
    """Get the coherence ratings for a given topic model.

    Args:
        model (TopicModelABC): The trained topic model to evaluate.
        top_k (int): The number of top words to consider for the coherence rating.
        num_samples_per_topic (int): The number of samples to take for each topic.
        do_shuffle (bool): Whether to shuffle both the features in each topic and the topic example order.
        llm_model_name (str): Name of the LLM to use for querying.
        temperature (float): Temperature for the LLM response.
        starting_batch_size (int): Initial batch size for parallel LLM queries.
        max_retry_attempts (int): Maximum number of retries for failed LLM batches.
        min_batch_size (int): Minimum batch size to fall back to during retries.
        num_jobs (int): Number of parallel jobs to run when prompting the LLM.
        seed (Optional[int]): Random seed for reproducibility (used if do_shuffle=True).
    Returns:
        dict[int, float]: A dictionary mapping topic ID to its average rating.
    """
    if do_shuffle:
        print(f"Seeding rating task with {seed} for shuffling...")
        rng = np.random.default_rng(seed)

    llm = OpenAILLM(llm_model_name)
    topics = model.get_topic_descriptions(top_k)
    topic_examples = []

    for i in range(len(topics)):
        for _ in range(num_samples_per_topic):
            if do_shuffle:
                rng.shuffle(topics[i])

            topic_examples.append(TopicExample(i + 1, topics[i]))

    if do_shuffle:
        rng.shuffle(topic_examples)

    if is_mechanistic_topic_model(model):
        feature_type = "feature"
        prompt_examples = MECHANISTIC_EXAMPLES
    else:
        feature_type = "word"
        prompt_examples = WORD_EXAMPLES

    system_prompt = safe_partial_format(
        COHERENCE_RATING_BASE_PROMPT,
        feature_type=feature_type,
        **prompt_examples,
    )

    results = batch_and_prompt(
        llm,
        topic_examples,
        system_prompt,
        CoherenceRatingResponses,
        _process_responses,
        temperature,
        starting_batch_size,
        max_retry_attempts,
        min_batch_size,
        num_jobs,
    )

    aggregated_results = []

    for i in range(len(topics)):
        if i in results:
            aggregated_results.append(np.mean(results[i]))
        else:
            raise InvalidLLMResponseError(
                f"The topic ID {i} does not exist in the results. Please check the model and the examples."
            )

    return aggregated_results
