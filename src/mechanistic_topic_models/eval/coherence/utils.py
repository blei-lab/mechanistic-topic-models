"""Shared functions for evaluating topic models with LLMs."""

import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

import pydantic
from tqdm import tqdm

from mechanistic_topic_models.blackbox_llm import (
    OpenAILLM,
)


class TopicExample:
    def __init__(self, topic_id: int, features: list[str], label: Optional[int] = None):
        self.topic_id = topic_id
        self.features = features
        self.label = label

    def __repr__(self) -> str:
        return f"TopicExample(topic_id={self.topic_id}, label={self.label}, features={self.features})"


def _combine_results(all_results: list[dict[int, list[int]]]) -> dict[int, list[int]]:
    """
    Combines the results from the LLM into a single dictionary.
    """
    combined_results = {}

    for results in all_results:
        for key, value in results.items():
            if key in combined_results:
                combined_results[key].extend(value)
            else:
                combined_results[key] = value

    return combined_results


def safe_partial_format(template: str, **kwargs) -> str:
    """
    Safely performs partial string formatting by only replacing placeholders
    provided in `kwargs`, leaving the others intact for future formatting.

    Args:
        template (str): A format string containing placeholders like `{key}`.
        **kwargs: Key-value pairs to substitute into the format string.

    Returns:
        str: A partially formatted string with provided keys replaced and
             all other placeholders left unchanged.

    Example:
        safe_partial_format("{A}{B}{C}", B="middle")
        # Returns: "{A}middle{C}"
    """

    def _replacer(match):
        key = match.group(1)
        return str(kwargs.get(key, f"{{{key}}}"))  # leave untouched if not in kwargs

    return re.sub(r"{(\w+)}", _replacer, template)


def _attempt_filter_batch(
    llm: OpenAILLM,
    examples: list[TopicExample],
    batch: set[int],
    system_prompt: str,
    response_schema: pydantic.BaseModel,
    process_responses: Callable[
        [pydantic.BaseModel, list[TopicExample], set[int]], dict[int, list[int]]
    ],
    temperature: float = 1.0,
) -> dict[int, list[int]]:
    """
    Tries to filter a batch of features and but doesn't handle errors.
    """
    user_prompts = _get_user_prompt_per_batch(examples, batch)
    responses = llm.structured_prompt(
        system_prompt=system_prompt,
        user_prompt="\n".join(user_prompts),
        response_schema=response_schema,
        temperature=temperature,
    )

    return process_responses(responses, examples, batch)


def _filter_batch(
    llm: OpenAILLM,
    examples: list[TopicExample],
    batch: set[int],
    system_prompt: str,
    response_schema: pydantic.BaseModel,
    process_responses: Callable[
        [pydantic.BaseModel, list[TopicExample], set[int]], dict[int, list[int]]
    ],
    temperature: float = 1.0,
    max_retry_attempts: int = 2,
    min_batch_size: int = 1,
) -> dict[int, list[int]]:
    """
    Filters a batch of examples and handles the logic to deal with
    possible errors due to the LLM not being able to process the batch.
    """
    if not batch:
        return {}

    last_exception = None
    for attempt in range(1, max_retry_attempts + 1):
        try:
            return _attempt_filter_batch(
                llm,
                examples,
                batch,
                system_prompt,
                response_schema,
                process_responses,
                temperature,
            )
        except Exception as e:
            print(
                f"Error processing batch number with examples {min(batch)} to {max(batch)} on attempt {attempt}: {e}"
            )
            last_exception = e

    if len(batch) > min_batch_size:
        mid = len(batch) // 2

        left_batch = set(list(batch)[:mid])
        right_batch = set(list(batch)[mid:])

        left = _filter_batch(
            llm,
            examples,
            left_batch,
            system_prompt,
            response_schema,
            process_responses,
            temperature,
            max_retry_attempts,
            min_batch_size,
        )
        right = _filter_batch(
            llm,
            examples,
            right_batch,
            system_prompt,
            response_schema,
            process_responses,
            temperature,
            max_retry_attempts,
            min_batch_size,
        )

        return _combine_results([left, right])
    else:
        raise last_exception


def _get_user_prompt_per_batch(examples: list[TopicExample], batch: set[int]) -> list[str]:
    """
    Formats the user prompt for the batch of examples.
    """
    user_prompts = []

    for i in batch:
        example = examples[i]
        # If the example has a label, then we enumerate the features.
        if example.label is None:
            feature_formatted_list = [f'- "{feature}"' for feature in example.features]
        else:
            feature_formatted_list = [
                f'{i+1}. "{feature}"' for i, feature in enumerate(example.features)
            ]
        user_prompt = [
            f"Topic {example.topic_id}:",
            *feature_formatted_list,
            "",
        ]
        user_prompts.append("\n".join(user_prompt))

    return user_prompts


def batch_and_prompt(
    llm: OpenAILLM,
    examples: list[TopicExample],
    system_prompt: str,
    response_schema: pydantic.BaseModel,
    process_responses: Callable[
        [pydantic.BaseModel, list[TopicExample], set[int]], dict[int, list[int]]
    ],
    temperature: float = 1.0,
    starting_batch_size: int = 10,
    max_retry_attempts: int = 2,
    min_batch_size: int = 1,
    num_jobs: int = 1,
) -> dict[int, list[int]]:
    """
    Divides the examples into batches and processes them in parallel,
    showing progress with tqdm.
    """
    results = {}

    # Convert to list and sort for consistent batching
    initial_list = list(range(len(examples)))

    # Create batches
    batches = [
        set(initial_list[i : i + starting_batch_size])
        for i in range(0, len(initial_list), starting_batch_size)
    ]

    if num_jobs == 1:
        # Process batches sequentially with a progress bar
        for batch in tqdm(batches, desc="Processing batches (sequential)"):
            filtered_batch = _filter_batch(
                llm,
                examples,
                batch,
                system_prompt,
                response_schema,
                process_responses,
                temperature,
                max_retry_attempts,
                min_batch_size,
            )
            results = _combine_results([results, filtered_batch])
    else:
        # Process batches in parallel with a progress bar
        with ThreadPoolExecutor(max_workers=num_jobs) as executor:
            future_to_batch = {
                executor.submit(
                    _filter_batch,
                    llm,
                    examples,
                    batch,
                    system_prompt,
                    response_schema,
                    process_responses,
                    temperature,
                    max_retry_attempts,
                    min_batch_size,
                ): batch
                for batch in batches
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
                    results = _combine_results([results, filtered_batch])
                except Exception as exc:
                    print(f"Batch {min(batch)} to {max(batch)} generated an exception: {exc}")

    return results
