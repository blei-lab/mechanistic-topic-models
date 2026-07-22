"""
Perplexity analysis utilities for steering evaluation results.

This module provides functions to calculate and analyze perplexity of generated texts
as part of the steering evaluation workflow.
"""

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from tqdm import tqdm

from .llm_feature_steerer import LLMSAEFeatureSteerer


def collect_generation_data_from_directory(generations_dir: Path) -> Dict[str, List[Tuple]]:
    """
    Collect all generated texts from a generations directory.

    Args:
        generations_dir: Path to generations directory

    Returns:
        Dictionary with 'steered_texts' and 'control_texts' lists
    """
    data = {
        "steered_texts": [],  # List of (text, magnitude, topic_id, trial)
        "control_texts": [],  # List of (text, topic_id, trial)
    }

    if not generations_dir.exists():
        return data

    topic_dirs = list(generations_dir.glob("topic_*"))
    for topic_dir in tqdm(topic_dirs, desc="Collecting generation data"):
        topic_id = int(topic_dir.name.split("_")[1])

        for trial_file in topic_dir.glob("trial_*.json"):
            try:
                with trial_file.open() as f:
                    trial_data = json.load(f)

                # Extract steered texts
                for mag_str, text in trial_data["steered_texts"].items():
                    magnitude = int(mag_str)
                    if magnitude > 0:  # Only steered texts
                        data["steered_texts"].append(
                            (text, magnitude, topic_id, trial_data["trial"])
                        )

                # Extract control texts
                for text in trial_data["control_texts"].values():
                    data["control_texts"].append((text, topic_id, trial_data["trial"]))

            except (json.JSONDecodeError, KeyError) as e:
                print(f"Warning: Error processing {trial_file}: {e}")
                continue

    return data


def calculate_perplexity_analysis(
    steerer: LLMSAEFeatureSteerer, data: Dict[str, List[Tuple]], batch_size: int = 8
) -> Dict[str, Any]:
    """
    Calculate comprehensive perplexity analysis.

    Args:
        steerer: LLMSAEFeatureSteerer instance
        data: Dictionary with steered and control texts
        batch_size: Batch size for processing

    Returns:
        Dictionary with perplexity analysis results
    """
    print("Calculating perplexity analysis...")

    # Calculate perplexities for all texts
    steered_texts = [item[0] for item in data["steered_texts"]]
    control_texts = [item[0] for item in data["control_texts"]]

    steered_perplexities = steerer.calculate_perplexity_batch(steered_texts, batch_size)
    control_perplexities = steerer.calculate_perplexity_batch(control_texts, batch_size)

    # Group by magnitude
    magnitude_groups = defaultdict(list)
    for i, (text, magnitude, topic_id, trial) in enumerate(data["steered_texts"]):
        magnitude_groups[magnitude].append(steered_perplexities[i])

    # Calculate per-magnitude statistics
    magnitude_analysis = {}
    for magnitude, perplexities in magnitude_groups.items():
        magnitude_analysis[magnitude] = {
            "mean": float(np.mean(perplexities)),
            "std": float(np.std(perplexities)),
            "median": float(np.median(perplexities)),
            "count": len(perplexities),
            "min": float(np.min(perplexities)),
            "max": float(np.max(perplexities)),
        }

    # Calculate overall statistics
    overall_steered_mean = float(np.mean(steered_perplexities))
    overall_steered_std = float(np.std(steered_perplexities))
    control_mean = float(np.mean(control_perplexities))
    control_std = float(np.std(control_perplexities))

    analysis_results = {
        "magnitude_analysis": magnitude_analysis,
        "overall_statistics": {
            "steered_mean": overall_steered_mean,
            "steered_std": overall_steered_std,
            "steered_count": len(steered_perplexities),
            "control_mean": control_mean,
            "control_std": control_std,
            "control_count": len(control_perplexities),
            "steered_vs_control_diff": overall_steered_mean - control_mean,
            "steered_vs_control_ratio": overall_steered_mean / control_mean
            if control_mean > 0
            else float("inf"),
        },
        "raw_data": {
            "steered_perplexities": steered_perplexities,
            "control_perplexities": control_perplexities,
            "steered_metadata": data["steered_texts"],
            "control_metadata": data["control_texts"],
        },
    }

    return analysis_results


def save_perplexity_analysis(analysis_results: Dict[str, Any], output_dir: Path):
    """
    Save perplexity analysis results to files.

    Args:
        analysis_results: Results from calculate_perplexity_analysis
        output_dir: Directory to save results
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save main results (without raw data to keep file size manageable)
    main_results = {
        "magnitude_analysis": analysis_results["magnitude_analysis"],
        "overall_statistics": analysis_results["overall_statistics"],
    }

    with open(output_dir / "perplexity_analysis.json", "w") as f:
        json.dump(main_results, f, indent=2)

    # Save summary to text file for easy reading
    with open(output_dir / "perplexity_summary.txt", "w") as f:
        f.write("PERPLEXITY ANALYSIS SUMMARY\n")
        f.write("=" * 50 + "\n\n")

        stats = analysis_results["overall_statistics"]
        f.write(
            f"Control (unsteered) perplexity: {stats['control_mean']:.3f} ± {stats['control_std']:.3f} (n={stats['control_count']})\n"
        )
        f.write(
            f"Overall steered perplexity: {stats['steered_mean']:.3f} ± {stats['steered_std']:.3f} (n={stats['steered_count']})\n"
        )
        f.write(f"Difference (steered - control): {stats['steered_vs_control_diff']:.3f}\n")
        f.write(f"Ratio (steered / control): {stats['steered_vs_control_ratio']:.3f}\n\n")

        f.write("Per-magnitude results:\n")
        for magnitude in sorted(analysis_results["magnitude_analysis"].keys()):
            mag_stats = analysis_results["magnitude_analysis"][magnitude]
            f.write(
                f"  Magnitude {magnitude}: {mag_stats['mean']:.3f} ± {mag_stats['std']:.3f} (n={mag_stats['count']})\n"
            )

    print(f"✓ Perplexity analysis saved to {output_dir}")


def run_perplexity_analysis_for_evaluation(run_dir: Path, config: Dict[str, Any]) -> bool:
    """
    Run perplexity analysis for a steering evaluation run.

    Args:
        run_dir: Directory containing steering evaluation results
        config: Configuration dictionary

    Returns:
        True if successful, False otherwise
    """
    try:
        generations_dir = run_dir / "generations"
        if not generations_dir.exists():
            print("No generations directory found, skipping perplexity analysis")
            return False

        # Collect generation data
        data = collect_generation_data_from_directory(generations_dir)

        if not data["steered_texts"] and not data["control_texts"]:
            print("No generation data found, skipping perplexity analysis")
            return False

        print(
            f"Found {len(data['steered_texts'])} steered texts and {len(data['control_texts'])} control texts"
        )

        # Calculate perplexity using the same model configuration
        with LLMSAEFeatureSteerer(
            llm_model_path=config["hf_gemma_model_path"],
            sae_repo_id=config["hf_repo_id"],
            sae_filename=config["hf_filename"],
            layer_id=config["layer_id"],
        ) as steerer:
            analysis_results = calculate_perplexity_analysis(
                steerer, data, batch_size=config.get("logprob_batch_size", 32)
            )

        # Save results
        perplexity_dir = run_dir / "perplexity_analysis"
        save_perplexity_analysis(analysis_results, perplexity_dir)

        # Print summary
        stats = analysis_results["overall_statistics"]
        print("✓ Perplexity Analysis Complete:")
        print(f"  Control mean: {stats['control_mean']:.3f} ± {stats['control_std']:.3f}")
        print(f"  Steered mean: {stats['steered_mean']:.3f} ± {stats['steered_std']:.3f}")
        print(f"  Difference: {stats['steered_vs_control_diff']:.3f}")

        return True

    except Exception as e:
        print(f"✗ Error during perplexity analysis: {e}")
        import traceback

        traceback.print_exc()
        return False
