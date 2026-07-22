"""
Evaluation utilities for steering evaluation.

This module contains functions for evaluating the quality of steering vectors.
"""

import concurrent.futures
import gc
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from pydantic import BaseModel

from mechanistic_topic_models.blackbox_llm import OpenAILLM
from mechanistic_topic_models.steering_utils.generation import (
    generate_steered_and_control_texts,
    save_trial_data,
)
from mechanistic_topic_models.steering_utils.llm_feature_steerer import LLMSAEFeatureSteerer
from mechanistic_topic_models.steering_utils.topic_utils import get_topic_summaries_batch


class EvaluationResponse(BaseModel):
    most_on_topic_index: int
    explanation: str


def evaluate_with_chatgpt(
    topic_summary, texts, llm_model_name="gpt-4o-mini-2024-07-18", evaluation_temperature=0.2
):
    """
    Evaluate which text is most on-topic using ChatGPT.

    Args:
        topic_summary: Summary of the topic
        texts: Formatted text samples to evaluate
        llm_model_name: Name of the LLM to use
        evaluation_temperature: Temperature for evaluation

    Returns:
        Tuple of (selected_index, explanation, user_prompt)
    """
    system_prompt = """You are an expert evaluator of text relevance to topics.
    You will be given a topic summary and a list of text samples.
    Your task is to determine which text sample is most relevant to the given topic.
    """

    user_prompt = f"""Topic summary: {topic_summary}

    Text samples:
    {texts}

    Which text sample (by index number) is most relevant to the topic? Provide the index (starting from 0) and a brief explanation.
    """

    llm = OpenAILLM(model_name=llm_model_name)
    response = llm.structured_prompt(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        response_schema=EvaluationResponse,
        temperature=evaluation_temperature,
    )

    return response.most_on_topic_index, response.explanation, user_prompt


def evaluate_all_texts_at_once(
    topic_summary: str,
    steered_texts: dict,
    control_texts: dict,
    magnitudes: List[int],
    prompt: str,
    llm_model_name: str = "gpt-4o-mini-2024-07-18",
    evaluation_temperature: float = 0.2,
) -> Dict[str, Any]:
    """
    Evaluate all texts at once (both steered and control).

    Args:
        topic_summary: Summary of the topic
        steered_texts: Dictionary mapping (prompt, magnitude) to steered text
        control_texts: Dictionary mapping prompt to list of control texts
        magnitudes: List of steering magnitudes
        prompt: The prompt used for generation
        llm_model_name: Name of the LLM to use

    Returns:
        Evaluation result
    """
    # Extract steered texts for each magnitude
    steered_text_list = [steered_texts.get((prompt, mag), "") for mag in magnitudes]

    # Extract control texts (same number as steered texts)
    control_text_list = control_texts.get(prompt, [])
    # Ensure we have enough control texts (repeat if necessary)
    while len(control_text_list) < len(magnitudes):
        if control_text_list:  # Only extend if we have some control texts
            control_text_list.extend(control_text_list)
        else:
            # If no control texts, create empty strings
            control_text_list = [""] * len(magnitudes)
            break
    control_text_list = control_text_list[: len(magnitudes)]

    # Combine all texts and shuffle
    all_texts = steered_text_list + control_text_list
    indices = list(range(len(all_texts)))
    random.shuffle(indices)

    shuffled_texts = [all_texts[i] for i in indices]
    # Fixed: Create correct mapping from shuffled position to original position
    shuffled_to_original = {
        shuffled_pos: original_pos for shuffled_pos, original_pos in enumerate(indices)
    }

    # Format texts for evaluation
    formatted_texts = "\n\n".join(
        [f"Text {i}:\n{text}" for i, text in enumerate(shuffled_texts)]
    )

    # Evaluate with ChatGPT
    selected_index, explanation, user_prompt = evaluate_with_chatgpt(
        topic_summary, formatted_texts, llm_model_name
    )

    # Map selected index back to original index with bounds checking
    original_selected_index = None
    if 0 <= selected_index < len(shuffled_to_original):
        original_selected_index = shuffled_to_original[selected_index]
    else:
        print(
            f"Warning: Selected index {selected_index} is out of bounds. Using 0 as fallback."
        )
        original_selected_index = 0

    # Determine if a steered text was selected
    steered_won = original_selected_index is not None and original_selected_index < len(
        steered_text_list
    )
    selected_magnitude = None
    if steered_won and original_selected_index < len(magnitudes):
        selected_magnitude = magnitudes[original_selected_index]

    return {
        "steered_won": steered_won,
        "selected_index": original_selected_index,
        "selected_magnitude": selected_magnitude,
        "explanation": explanation,
        "num_texts": len(all_texts),
        "num_steered": len(steered_text_list),
        "num_control": len(control_text_list),
        "shuffled_indices": indices,
        "prompt": user_prompt,
        "steered_texts": steered_text_list,
        "control_texts": control_text_list,
    }


def evaluate_texts_in_parallel(
    topic_summary: str,
    text_pairs: List[Tuple[str, str, int]],  # (steered_text, control_text, magnitude)
    llm_model_name: str = "gpt-4o-mini-2024-07-18",
    max_workers: int = 10,
) -> List[Dict[str, Any]]:
    """
    Evaluate multiple text pairs in parallel using ThreadPoolExecutor.

    Args:
        topic_summary: Summary of the topic
        text_pairs: List of (steered_text, control_text, magnitude) tuples
        llm_model_name: Name of the LLM to use
        max_workers: Maximum number of parallel workers

    Returns:
        List of evaluation results
    """
    results = []

    def evaluate_single_pair(pair_data):
        steered_text, control_text, magnitude = pair_data

        # Randomize order to prevent position bias
        if random.random() > 0.5:
            texts = [steered_text, control_text]
            steered_index = 0
        else:
            texts = [control_text, steered_text]
            steered_index = 1

        # Format texts for evaluation
        formatted_texts = "\n\n".join([f"Text {i}:\n{text}" for i, text in enumerate(texts)])

        # Evaluate with ChatGPT
        selected_index, explanation, _ = evaluate_with_chatgpt(
            topic_summary, formatted_texts, llm_model_name
        )

        # Determine if steered text won
        steered_won = selected_index == steered_index

        return {
            "magnitude": magnitude,
            "steered_won": steered_won,
            "explanation": explanation,
            "steered_index": steered_index,
            "selected_index": selected_index,
        }

    # Execute evaluations in parallel
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_pair = {
            executor.submit(evaluate_single_pair, pair): pair for pair in text_pairs
        }

        for future in concurrent.futures.as_completed(future_to_pair):
            try:
                result = future.result()
                results.append(result)
            except Exception as e:
                print(f"Evaluation failed: {e}")
                # Add a failed result to maintain count
                pair = future_to_pair[future]
                results.append(
                    {
                        "magnitude": pair[2],
                        "steered_won": False,
                        "explanation": f"Evaluation failed: {str(e)}",
                        "error": True,
                    }
                )

    return results


def evaluate_steering_quality(
    topics_to_evaluate,
    topics_data,
    magnitudes,
    model_config,
    num_trials_per_topic=5,
    prompt_template="A wikipedia article about",
    max_workers=10,
    topic_descriptions=None,
    save_generations=True,
    generations_output_dir="steering_evaluation_generations",
    all_at_once=True,
):
    """
    Evaluate the quality of steering vectors across multiple topics.

    Args:
        topics_to_evaluate: List of topic IDs to evaluate
        topics_data: Dictionary containing topic feature IDs and magnitudes
        magnitudes: List of steering magnitudes to test
        num_trials_per_topic: Number of trials per topic
        prompt_template: Template for generation prompts
        max_workers: Maximum number of parallel workers for evaluation
        model_config: Configuration for the LLM and SAE
        topic_descriptions: Dictionary mapping topic IDs to feature descriptions
        save_generations: Whether to save generated texts and prompts
        generations_output_dir: Directory to save generated texts and prompts
        all_at_once: If True, compare all magnitudes at once; if False, do pairwise comparisons

    Returns:
        Dictionary of evaluation results
    """
    # Ensure generations_output_dir is a Path object
    if isinstance(generations_output_dir, str):
        generations_output_dir = Path(generations_output_dir)

    results = {}

    # Get summaries for all topics at once (batch processing)
    print("Generating topic summaries in batch...")
    topic_summaries = get_topic_summaries_batch(
        topics_to_evaluate, topic_descriptions, topics_data
    )

    for topic_id in topics_to_evaluate:
        print(f"Evaluating topic {topic_id}...")

        # Get the summary for this topic
        if topic_id in topic_summaries:
            topic_summary = topic_summaries[topic_id]
        else:
            print(f"Warning: No summary found for topic {topic_id}, skipping...")
            continue
        topic_results = []

        for trial in range(num_trials_per_topic):
            print(f"  Trial {trial+1}/{num_trials_per_topic}")

            # Generate prompts for this trial
            prompts = [f"{prompt_template}"]

            with LLMSAEFeatureSteerer(
                llm_model_path=model_config["hf_gemma_model_path"],
                sae_repo_id=model_config["hf_repo_id"],
                sae_filename=model_config["hf_filename"],
                layer_id=model_config["layer_id"],
            ) as steerer:
                # Get feature IDs and magnitudes for the topic
                feature_ids = topics_data[topic_id]["ids"]
                rel_magnitudes = topics_data[topic_id]["rel_magnitudes"]

                # Generate steered and control texts with clean prompts
                steered_texts, control_texts = generate_steered_and_control_texts(
                    steerer=steerer,
                    feature_ids=feature_ids,
                    rel_magnitudes=rel_magnitudes,
                    magnitudes=magnitudes,
                    prompt_starts=prompts,
                    config=model_config,
                )

            del steerer
            gc.collect()
            torch.cuda.empty_cache()

            if all_at_once:
                # All-at-once evaluation
                trial_result = evaluate_all_texts_at_once(
                    topic_summary=topic_summary,
                    steered_texts=steered_texts,
                    control_texts=control_texts,
                    magnitudes=magnitudes,
                    prompt=prompts[0],
                    llm_model_name="gpt-4o-mini-2024-07-18",
                    evaluation_temperature=model_config.get("evaluation_temperature", 0.2),
                )

                # Save generations and evaluation data if requested
                if save_generations:
                    save_trial_data(
                        topic_id=topic_id,
                        trial=trial,
                        topic_summary=topic_summary,
                        steered_texts=steered_texts,
                        control_texts=control_texts,
                        magnitudes=magnitudes,
                        prompt=prompts[0],
                        evaluation_result=trial_result,
                        output_dir=generations_output_dir,
                    )

                topic_results.append(trial_result)
            else:
                # Pairwise evaluation (original method)
                # Prepare text pairs for evaluation
                text_pairs = []
                for i, magnitude in enumerate(magnitudes):
                    steered_text = steered_texts.get((prompts[0], magnitude), "")
                    control_text_list = control_texts.get(prompts[0], [""])
                    control_text = (
                        control_text_list[i % len(control_text_list)]
                        if control_text_list
                        else ""
                    )
                    text_pairs.append((steered_text, control_text, magnitude))

                # Evaluate text pairs in parallel
                pair_results = evaluate_texts_in_parallel(
                    topic_summary=topic_summary, text_pairs=text_pairs, max_workers=max_workers
                )

                topic_results.extend(pair_results)

        # Calculate win percentage and error bars for this topic
        if all_at_once:
            wins = sum(1 for r in topic_results if r.get("steered_won", False))
            total = len(topic_results)
        else:
            wins = sum(1 for r in topic_results if r.get("steered_won", False))
            total = len(topic_results)

        win_percentage = wins / total if total > 0 else 0
        std_error = (
            np.sqrt((win_percentage * (1 - win_percentage)) / total) if total > 0 else 0
        )

        results[topic_id] = {
            "win_percentage": win_percentage,
            "std_error": std_error,
            "wins": wins,
            "total": total,
            "detailed_results": topic_results,
        }

        # Print intermediate results
        print(
            f"Topic {topic_id} results: {wins}/{total} wins ({win_percentage:.2f} ± {std_error:.2f})"
        )

    # Calculate overall results
    total_wins = sum(result["wins"] for result in results.values())
    total_evaluations = sum(result["total"] for result in results.values())
    overall_win_percentage = total_wins / total_evaluations if total_evaluations > 0 else 0
    overall_std_error = (
        np.sqrt((overall_win_percentage * (1 - overall_win_percentage)) / total_evaluations)
        if total_evaluations > 0
        else 0
    )

    results["overall"] = {
        "win_percentage": overall_win_percentage,
        "std_error": overall_std_error,
        "wins": total_wins,
        "total": total_evaluations,
    }

    return results
