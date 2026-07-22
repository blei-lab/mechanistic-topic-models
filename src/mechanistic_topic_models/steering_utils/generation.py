"""
Generation utilities for steering evaluation.

This module contains functions for generating text with steering vectors
and computing log probabilities. All plotting functionality has been moved
to io_utils.py for unified workflow support.
"""

import gc
import json
from pathlib import Path
from time import time
from typing import Any, Dict, List, Optional

import torch

from mechanistic_topic_models.steering_utils.llm_feature_steerer import LLMSAEFeatureSteerer


def generate_steered_and_control_texts(
    steerer,
    feature_ids,
    rel_magnitudes,
    magnitudes,
    prompt_starts,
    config: dict,
    max_new_tokens=None,
    batch_size=None,
    control_temperature=None,
    steered_temperature=None,
):
    """
    Generate text samples with and without steering.

    Args:
        steerer: LLMSAEFeatureSteerer instance
        feature_ids: Feature IDs for the topic
        rel_magnitudes: Relative magnitudes for the features
        magnitudes: List of steering magnitudes to test
        prompt_starts: List of prompts to use
        config: Configuration dictionary containing default values
        max_new_tokens: Maximum number of new tokens to generate (uses config if None)
        batch_size: Batch size for generation (uses config if None)
        control_temperature: Temperature for control text generation (uses config if None)
        steered_temperature: Temperature for steered text generation (uses config if None)

    Returns:
        Tuple of (steered_texts, control_texts)
    """
    # Use config values if parameters not provided
    if max_new_tokens is None:
        max_new_tokens = config.get("max_new_tokens", 50)
    if batch_size is None:
        batch_size = config.get("generation_batch_size", 1)
    if control_temperature is None:
        control_temperature = config.get("control_temperature", 0.8)
    if steered_temperature is None:
        steered_temperature = config.get("steered_temperature", 0.6)
    # Get steering vector
    steering_vector, individual_features = steerer.get_steering_vector(
        feature_ids,
        rel_magnitudes,
        uniform_steering_vector=config.get("uniform_steering_vector", False),
    )

    # Generate steered texts
    steered_texts = steerer.generate_text(
        steering_vector=steering_vector,
        steering_magnitudes=magnitudes,
        prompt_starts=prompt_starts,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        num_return_sequences=1,
        temperature=steered_temperature,
        individual_features=individual_features,
        ablate_individual_features=config.get("ablate_individual_features", False),
    )

    # Generate control texts with higher temperature for more diversity
    # Generate one control text per magnitude to ensure equal comparison
    # Use different random seeds by calling the function multiple times
    control_texts = {}
    for prompt in prompt_starts:
        control_texts[prompt] = []
        for _ in range(len(magnitudes)):
            # Generate a new control text for each magnitude with a different random seed
            single_control = steerer.generate_text_without_steering(
                prompt_starts=[prompt],
                max_new_tokens=max_new_tokens,
                temperature=control_temperature,  # Higher temperature for more diversity
                batch_size=batch_size,
                num_return_sequences=1,
            )
            control_texts[prompt].append(single_control[prompt][0])

    return steered_texts, control_texts


def save_trial_data(
    topic_id: int,
    trial: int,
    topic_summary: str,
    steered_texts: dict,
    control_texts: dict,
    magnitudes: List[int],
    prompt: str,
    evaluation_result: Dict[str, Any],
    output_dir: Path,
):
    """
    Save all data for a trial to a file.

    Args:
        topic_id: The topic ID
        trial: The trial number
        topic_summary: Summary of the topic
        steered_texts: Dictionary mapping (prompt, magnitude) to steered text
        control_texts: Dictionary mapping prompt to list of control texts
        magnitudes: List of steering magnitudes
        prompt: The prompt used for generation
        evaluation_result: Result of the evaluation
        output_dir: Directory to save the file (Path object)
    """
    # Create topic directory if it doesn't exist
    topic_dir = output_dir / f"topic_{topic_id}"
    topic_dir.mkdir(parents=True, exist_ok=True)

    # Create a file for this topic and trial
    filename = topic_dir / f"trial_{trial}.json"

    # Extract control texts
    control_text_list = control_texts.get(prompt, [])
    # Ensure we have enough control texts (repeat if necessary)
    while len(control_text_list) < len(magnitudes):
        control_text_list.extend(control_text_list)
    control_text_list = control_text_list[: len(magnitudes)]

    # Prepare data to save
    data = {
        "topic_id": topic_id,
        "trial": trial,
        "topic_summary": topic_summary,
        "prompt": prompt,
        "magnitudes": magnitudes,
        "steered_texts": {
            str(mag): steered_texts.get((prompt, mag), "") for mag in magnitudes
        },
        "control_texts": {str(i): text for i, text in enumerate(control_text_list)},
        "evaluation_result": evaluation_result,
    }

    # Save to file
    with open(filename, "w") as f:
        json.dump(data, f, indent=2)

    print(f"Saved trial data to {filename}")


def compute_and_save_log_prob_data(
    topic_id: int,
    topics_data: dict,
    documents: list,
    config: dict,
    output_dir: Path,
    include_intermediate_vectors: bool = False,
    feature_descriptions: Optional[List[str]] = None,
    topic_summary: Optional[str] = None,
):
    """
    Compute log probability data for a topic and save it to disk.
    This function only computes and saves data - no plotting is performed.

    Args:
        topic_id: The topic ID
        topics_data: Dictionary containing topic feature IDs and magnitudes
        documents: List of documents to evaluate
        config: Configuration dictionary for model/corpus/evaluation
        output_dir: Directory to save the data
        include_intermediate_vectors: Whether to include intermediate vectors (top k-1, k-2, etc.)
        feature_descriptions: List of human-readable feature descriptions
        topic_summary: Human-readable topic summary

    Returns:
        True if successful, False otherwise
    """
    from .io_utils import save_log_prob_data

    try:
        # Get feature ids and relative magnitudes for the primary topic
        feature_ids = topics_data[topic_id]["ids"]
        rel_magnitudes = topics_data[topic_id]["rel_magnitudes"].to(torch.bfloat16)

        # Define steering magnitudes from config
        magnitudes = config.get("logprob_magnitudes", list(range(0, 50, 10)))
        layer_id = config["layer_id"]

        # Storage for all computed log probs to avoid recomputation
        all_interv_log_probs = {}
        all_no_interv_log_probs = {}

        with LLMSAEFeatureSteerer(
            llm_model_path=config["hf_gemma_model_path"],
            sae_repo_id=config["hf_repo_id"],
            sae_filename=config["hf_filename"],
            layer_id=layer_id,
        ) as steerer:
            start_time = time()

            # Get the full steering vector (all features)
            full_steering_vector, individual_features = steerer.get_steering_vector(
                feature_ids=feature_ids,
                relative_magnitudes=rel_magnitudes,
                uniform_steering_vector=config.get("uniform_steering_vector", False),
            )

            # Get log probs for the full vector
            interv_log_probs, no_interv_log_probs = steerer.get_interventional_log_probs(
                texts=documents,
                steering_vector=full_steering_vector,
                steering_magnitudes=magnitudes,
                batch_size=config.get("logprob_batch_size", 16),
                individual_features=individual_features,
                ablate_individual_features=config.get("ablate_individual_features", False),
            )

            # Store results
            all_interv_log_probs[f"All {len(feature_ids)} features"] = interv_log_probs
            all_no_interv_log_probs[f"All {len(feature_ids)} features"] = no_interv_log_probs

            # If requested, compute intermediate vectors
            if include_intermediate_vectors:
                for k in range(1, len(feature_ids)):
                    # Use only the top k features
                    top_k_feature_ids = feature_ids[:k]
                    top_k_rel_magnitudes = rel_magnitudes[:k]

                    # Get steering vector for top k features
                    top_k_steering_vector, individual_features = steerer.get_steering_vector(
                        feature_ids=top_k_feature_ids, relative_magnitudes=top_k_rel_magnitudes
                    )

                    # Get log probs for this vector
                    top_k_interv_log_probs, top_k_no_interv_log_probs = (
                        steerer.get_interventional_log_probs(
                            texts=documents,
                            steering_vector=top_k_steering_vector,
                            steering_magnitudes=magnitudes,
                            batch_size=config.get("logprob_batch_size", 16),
                            individual_features=individual_features,
                            ablate_individual_features=config.get(
                                "ablate_individual_features", False
                            ),
                        )
                    )

                    # Store results
                    label = f"Top {k} features"
                    all_interv_log_probs[label] = top_k_interv_log_probs
                    all_no_interv_log_probs[label] = top_k_no_interv_log_probs

        # Save the computed data
        save_log_prob_data(
            topic_id=topic_id,
            log_prob_data=(all_interv_log_probs, all_no_interv_log_probs),
            documents=documents,
            topics_data=topics_data,
            config=config,
            output_dir=output_dir,
            include_intermediate_vectors=include_intermediate_vectors,
            feature_descriptions=feature_descriptions,
            topic_summary=topic_summary,
        )

        # Cleanup
        del steerer
        gc.collect()
        torch.cuda.empty_cache()
        end_time = time()
        print(
            f"✓ Computed and saved log prob data for topic {topic_id} in {end_time - start_time:.1f} seconds"
        )

        return True

    except Exception as e:
        print(f"✗ Error computing log prob data for topic {topic_id}: {e}")
        import traceback

        traceback.print_exc()
        return False
