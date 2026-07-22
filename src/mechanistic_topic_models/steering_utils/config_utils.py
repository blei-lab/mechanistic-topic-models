"""
Configuration utilities for steering evaluation.

This module contains shared configuration functions used by both
sequential and parallel steering evaluation scripts.
"""

import argparse


def create_clean_config(steering_config: dict, args: argparse.Namespace) -> dict:
    """
    Create a clean configuration by merging defaults with command line arguments.

    Args:
        steering_config: The base steering configuration
        args: Parsed command line arguments

    Returns:
        Clean configuration dictionary with resolved values
    """
    # Start with a copy of the steering config, removing 'default_' prefixes
    clean_config = {}

    # Copy all non-default keys as-is
    for key, value in steering_config.items():
        if isinstance(key, str) and (not key.startswith("default_")):
            clean_config[key] = value

    # Map default keys to clean keys and use argument values if provided
    clean_config.update(
        {
            "topics": getattr(args, "topics", None),
            "magnitudes": getattr(
                args, "magnitudes", steering_config.get("default_magnitudes", [])
            ),
            "logprob_magnitudes": getattr(
                args,
                "logprob_magnitudes",
                steering_config.get("default_logprob_magnitudes", list(range(0, 50, 10))),
            ),
            "trials": getattr(args, "trials", steering_config.get("default_trials", 3)),
            "max_workers": getattr(
                args, "max_workers", steering_config.get("default_max_workers", 1)
            ),
            "results_folder": getattr(
                args,
                "results_folder",
                steering_config.get("default_results_folder", "results"),
            ),
            "temp_results_folder": getattr(
                args,
                "temp_results_folder",
                steering_config.get("default_temp_results_folder", "temp_results"),
            ),
            "save_generations": getattr(
                args, "save_generations", steering_config.get("default_save_generations", True)
            ),
            "pairwise": getattr(
                args, "pairwise", steering_config.get("default_pairwise", False)
            ),
            "log_prob_graphs": getattr(
                args, "log_prob_graphs", steering_config.get("default_log_prob_graphs", True)
            ),
            "intermediate_vectors": getattr(
                args,
                "intermediate_vectors",
                steering_config.get("default_intermediate_vectors", True),
            ),
            "documents": getattr(
                args, "documents", steering_config.get("default_documents", None)
            ),
            "prompt_template": steering_config.get(
                "default_prompt_template", "A wikipedia article about"
            ),
            "model_folder": getattr(
                args, "model_name", steering_config.get("default_model_folder")
            ),
            "model_class": getattr(
                args, "model_class", steering_config.get("default_model_class")
            ),
            # Batch size configuration
            "generation_batch_size": steering_config.get("default_generation_batch_size", 1),
            "logprob_batch_size": steering_config.get("default_logprob_batch_size", 32),
            # Text generation configuration
            "max_new_tokens": steering_config.get("default_max_new_tokens", 50),
            "steered_temperature": steering_config.get("default_steered_temperature", 0.1),
            "control_temperature": steering_config.get("default_control_temperature", 0.8),
            "evaluation_temperature": steering_config.get(
                "default_evaluation_temperature", 0.2
            ),
            # Topic and document configuration
            "top_features_per_topic": steering_config.get(
                "default_top_features_per_topic", 10
            ),
            "documents_per_topic_logprob": steering_config.get(
                "default_documents_per_topic_logprob", 3
            ),
            # Document truncation configuration
            "document_char_limit": steering_config.get("default_document_char_limit", 150),
            # Feature ablation configuration
            "ablate_individual_features": getattr(
                args,
                "ablate_individual_features",
                steering_config.get("default_ablate_individual_features", False),
            ),
            # Steering vector configuration
            "uniform_steering_vector": getattr(
                args,
                "uniform_steering_vector",
                steering_config.get("default_uniform_steering_vector", False),
            ),
            # Perplexity analysis configuration
            "run_perplexity_analysis": getattr(args, "run_perplexity_analysis", None)
            if (
                hasattr(args, "run_perplexity_analysis")
                and getattr(args, "run_perplexity_analysis", None) is not None
            )
            else steering_config.get("default_run_perplexity_analysis", True),
            "perplexity_batch_size": getattr(args, "perplexity_batch_size", None)
            if (
                hasattr(args, "perplexity_batch_size")
                and getattr(args, "perplexity_batch_size", None) is not None
            )
            else steering_config.get("default_perplexity_batch_size", 32),
        }
    )

    # Add parallel-specific fields if they exist in args
    if hasattr(args, "job_id"):
        clean_config["job_id"] = args.job_id
    if hasattr(args, "num_jobs"):
        clean_config["num_jobs"] = args.num_jobs

    return clean_config
