"""Calculate the intrusion results for a given topic model."""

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
from mechanistic_topic_models.prompts.intrusion import (
    INTRUSION_BASE_PROMPT,
    MECHANISTIC_EXAMPLES,
    WORD_EXAMPLES,
    IntrusionResponses,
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
        A dictionary mapping topic ID to the list of prediction results (0: incorrect or 1: correct) for that topic.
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

        if response_item.intrusion_id == example.label:
            result[response_item.topic_id - 1].append(1)
        else:
            result[response_item.topic_id - 1].append(0)

    return result


def _get_intrusion_features(
    all_top_features: list[list[str]],
    topic_idx: int,
    top_k: int,
    num_intrusion_examples: int,
    rng: np.random.Generator,
):
    """
    Retrieves a random feature from the other topics' top features that is not in the top 50 features of the topic.

    We work with descriptions because BERTopic doesn't have proper topic_vocab_distributions.
    """
    candidate_features = set()

    # Get the top_k features of the other topics
    for i, topic in enumerate(all_top_features):
        if i != topic_idx:
            candidate_features.update(topic[:top_k])
    # Remove the top 50 features of the topic
    candidate_features -= set(all_top_features[topic_idx])

    if len(candidate_features) == 0:
        raise ValueError(f"No candidate intrusion features available for topic {topic_idx}.")

    return rng.choice(list(candidate_features), num_intrusion_examples)


def _build_topic_with_intrusion(
    topic: list[str],
    included_feature_indices: list[int],
    intrusion_feature: str,
    intrusion_idx: int,
) -> list[str]:
    """
    Build a topic with an intrusion feature at a specific index.
    """
    topic_with_intrusion = [topic[i] for i in included_feature_indices]
    topic_with_intrusion.insert(intrusion_idx, intrusion_feature)

    return topic_with_intrusion


def get_intrusion_results(
    model: "TopicModelABC",
    top_k: int = 10,
    num_intrusion_examples: int = 1,
    num_topics_to_sample: Optional[int] = None,
    llm_model_name: str = "gpt-4o-mini-2024-07-18",
    temperature: float = 1.0,
    starting_batch_size: int = 5,
    max_retry_attempts: int = 2,
    min_batch_size: int = 1,
    num_jobs: int = 1,
    seed: Optional[int] = 42,
) -> dict[int, float]:
    """
    Get the intrusion results for a given topic model.

    This function injects random "intrusion" words into top-k topic words,
    prompts an LLM to identify the outlier (intrusion) word, and returns the results.

    Args:
        model (TopicModelABC): The trained topic model to evaluate.
        top_k (int): Number of top features per topic to use for intrusion.
        num_intrusion_examples (int): Number of intrusion examples per topic to generate.
        num_topics_to_sample (Optional[int]): Number of topics to sample for intrusion. If None, all topics will be used.
        llm_model_name (str): Name of the LLM to use for querying.
        temperature (float): Temperature for the LLM response.
        starting_batch_size (int): Initial batch size for parallel LLM queries.
        max_retry_attempts (int): Maximum number of retries for failed LLM batches.
        min_batch_size (int): Minimum batch size to fall back to during retries.
        num_jobs (int): Number of parallel jobs to run when prompting the LLM.
        seed (Optional[int]): Random seed for reproducibility in intrusion word selection.

    Returns:
        dict[int, float]: A dictionary mapping topic ID to its intrusion score.
    """
    print(f"Seeding intrusion task with {seed}...")
    rng = np.random.default_rng(seed)

    NUM_TOPIC_FEATURES = 5
    NUM_ALL_TOP_FEATURES = 50

    topics = model.get_topic_descriptions(top_k)
    all_top_features = model.get_topic_descriptions(NUM_ALL_TOP_FEATURES)
    topic_examples = []

    if num_topics_to_sample is None:
        topic_indices = range(model.num_topics)
    else:
        topic_indices = rng.choice(model.num_topics, num_topics_to_sample, replace=False)

    for topic_idx in topic_indices:
        intrusion_features = _get_intrusion_features(
            all_top_features, topic_idx, top_k, num_intrusion_examples, rng
        )
        for intrusion_feature in intrusion_features:
            included_feature_indices = rng.choice(top_k, NUM_TOPIC_FEATURES, replace=False)
            intrusion_idx = rng.choice(NUM_TOPIC_FEATURES + 1)
            topic_with_intrusion = _build_topic_with_intrusion(
                topics[topic_idx],
                included_feature_indices,
                intrusion_feature,
                intrusion_idx,
            )
            topic_example = TopicExample(
                topic_idx + 1,
                topic_with_intrusion,
                intrusion_idx + 1,  # +1 for the label because the LLM expects 1-indexed
            )
            topic_examples.append(topic_example)

    rng.shuffle(topic_examples)

    if is_mechanistic_topic_model(model):
        feature_type = "feature"
        prompt_examples = MECHANISTIC_EXAMPLES
    else:
        feature_type = "word"
        prompt_examples = WORD_EXAMPLES

    system_prompt = safe_partial_format(
        INTRUSION_BASE_PROMPT,
        feature_type=feature_type,
        **prompt_examples,
    )

    results = batch_and_prompt(
        OpenAILLM(llm_model_name),
        topic_examples,
        system_prompt,
        IntrusionResponses,
        _process_responses,
        temperature,
        starting_batch_size,
        max_retry_attempts,
        min_batch_size,
        num_jobs,
    )

    aggregated_results = {k: np.mean(v) for k, v in results.items()}

    return aggregated_results
