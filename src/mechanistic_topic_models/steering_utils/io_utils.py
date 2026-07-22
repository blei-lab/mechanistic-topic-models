"""
I/O utilities for steering evaluation.

This module contains functions for file I/O and directory setup.
"""

import glob
import json
import pickle
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


def generate_run_id(prefix="run"):
    """
    Generate a unique run ID based on timestamp.

    Args:
        prefix: Prefix for the run ID

    Returns:
        A unique run ID string
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{timestamp}"


def setup_results_directory(results_folder, run_id, config):
    """
    Create the directory structure and save the configuration.

    Directory structure:
    - results_folder/
      - [model_folder]/
        - [run_id]/
          - config.json                # Configuration used for this run
          - results/
            - summary.json             # Overall results summary
            - by_topic/                # Results organized by topic
              - topic_[id]/
                - summary.json         # Summary for this topic
                - by_magnitude.json    # Magnitude breakdown for this topic
            - by_magnitude/            # Results organized by magnitude
              - magnitude_[value]/
                - summary.json         # Summary for this magnitude
          - generations/               # Generated text samples
            - topic_[id]/
              - trial_[n].json         # Generated texts for each trial
          - plots/                     # Visualization plots
            - by_topic.png             # Performance by topic
            - by_magnitude.png         # Performance by magnitude

    Args:
        results_folder: Root directory for results
        run_id: Unique identifier for this run
        config: Configuration dictionary

    Returns:
        Path object for the run directory
    """
    run_dir = Path(results_folder) / run_id

    # Create directories
    (run_dir / "results" / "by_topic").mkdir(parents=True, exist_ok=True)
    (run_dir / "results" / "by_magnitude").mkdir(parents=True, exist_ok=True)
    (run_dir / "generations").mkdir(parents=True, exist_ok=True)
    (run_dir / "plots").mkdir(parents=True, exist_ok=True)

    # Save configuration
    with open(run_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    return run_dir


def distribute_topics(topics_to_evaluate, job_id, num_jobs):
    """
    Distribute topics among multiple jobs.

    Args:
        topics_to_evaluate: List of all topics to evaluate
        job_id: Current job ID (0-indexed)
        num_jobs: Total number of jobs

    Returns:
        List of topics assigned to this job
    """
    if job_id is None or num_jobs <= 1:
        return topics_to_evaluate

    # Sort topics to ensure consistent distribution
    sorted_topics = sorted(topics_to_evaluate)

    # Distribute topics evenly among jobs
    job_topics = []
    for i, topic_id in enumerate(sorted_topics):
        if i % num_jobs == job_id:
            job_topics.append(topic_id)

    return job_topics


def generate_wins_summary(all_results: Dict, run_id: str, final_run_dir: Path):
    """
    Generate a human-readable plain text summary of wins by topic.

    Args:
        all_results: Dictionary containing all results
        run_id: Run ID for the results
        final_run_dir: Path to the final run directory
    """
    if not all_results or "overall" not in all_results:
        return

    # Extract overall stats
    overall = all_results["overall"]
    total_wins = overall["wins"]
    total_evaluations = overall["total"]
    overall_win_rate = overall["win_percentage"]
    overall_std_error = overall["std_error"]

    # Get topic results (exclude 'overall')
    topic_results = {k: v for k, v in all_results.items() if k != "overall"}

    # Sort topics by win percentage (descending)
    sorted_topics = sorted(
        topic_results.items(), key=lambda x: x[1]["win_percentage"], reverse=True
    )

    # Generate timestamp
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Create summary content
    summary_lines = [
        "STEERING EVALUATION RESULTS SUMMARY",
        "===================================",
        f"Run ID: {run_id}",
        f"Date: {timestamp}",
        f"Total Topics Evaluated: {len(topic_results)}",
        "",
        "WINS BY TOPIC:",
        "--------------",
    ]

    # Add all topics with their results
    for topic_id, result in sorted(topic_results.items(), key=lambda x: int(x[0])):
        wins = result["wins"]
        total = result["total"]
        win_pct = result["win_percentage"] * 100
        std_err = result["std_error"] * 100
        summary_lines.append(
            f"Topic {topic_id:3}: {wins:2}/{total} wins ({win_pct:5.1f}%) ± {std_err:4.1f}%"
        )

    summary_lines.extend(
        [
            "",
            "OVERALL SUMMARY:",
            "----------------",
            f"Total Wins: {total_wins:,}",
            f"Total Evaluations: {total_evaluations:,}",
            f"Overall Win Rate: {overall_win_rate*100:.1f}% ± {overall_std_error*100:.1f}%",
            "",
        ]
    )

    # Performance categories
    excellent = sum(1 for _, r in topic_results.items() if r["win_percentage"] >= 0.9)
    good = sum(1 for _, r in topic_results.items() if 0.7 <= r["win_percentage"] < 0.9)
    fair = sum(1 for _, r in topic_results.items() if 0.5 <= r["win_percentage"] < 0.7)
    poor = sum(1 for _, r in topic_results.items() if r["win_percentage"] < 0.5)

    summary_lines.extend(
        [
            "PERFORMANCE CATEGORIES:",
            "-----------------------",
            f"Excellent (≥90%): {excellent:2} topics",
            f"Good (70-89%):    {good:2} topics",
            f"Fair (50-69%):    {fair:2} topics",
            f"Poor (<50%):      {poor:2} topics",
            "",
        ]
    )

    # Top 20 performing topics
    summary_lines.extend(["TOP 20 PERFORMING TOPICS:", "--------------------------"])

    for i, (topic_id, result) in enumerate(sorted_topics[:20], 1):
        wins = result["wins"]
        total = result["total"]
        win_pct = result["win_percentage"] * 100
        std_err = result["std_error"] * 100
        summary_lines.append(
            f"{i:2}. Topic {topic_id:2}: {wins:2}/{total} wins ({win_pct:5.1f}%) ± {std_err:4.1f}%"
        )

    # Bottom 20 performing topics
    summary_lines.extend(["", "BOTTOM 20 PERFORMING TOPICS:", "-----------------------------"])

    bottom_topics = sorted_topics[-20:]
    bottom_topics.reverse()  # Show worst first

    for i, (topic_id, result) in enumerate(bottom_topics, 1):
        wins = result["wins"]
        total = result["total"]
        win_pct = result["win_percentage"] * 100
        std_err = result["std_error"] * 100
        summary_lines.append(
            f"{i:2}. Topic {topic_id:2}: {wins:2}/{total} wins ({win_pct:5.1f}%) ± {std_err:4.1f}%"
        )

    # Write to file
    summary_content = "\n".join(summary_lines)
    with open(final_run_dir / "results" / "wins_summary.txt", "w") as f:
        f.write(summary_content)

    print(f"✓ Generated wins summary: {final_run_dir / 'results' / 'wins_summary.txt'}")


def aggregate_results(temp_folder, final_folder, run_id, model_folder=None):
    """
    Aggregate results from multiple jobs into a single folder.

    Args:
        temp_folder: Path to temporary results folder
        final_folder: Path to final results folder
        run_id: Run ID for the aggregated results
        model_folder: Model folder name (if None, uses default)

    Returns:
        Path to the final run directory
    """
    from .perplexity_analysis import run_perplexity_analysis_for_evaluation
    from .visualization import organize_results_by_magnitude, plot_results

    # Use provided model folder or get from config or use default
    if model_folder is None:
        model_folder = "mallet_mechanistic_wiki_100t_10l_disc_0.8q_4ke_15kv_mdf_s3"
    final_run_dir = Path(final_folder) / model_folder / run_id
    final_run_dir.mkdir(parents=True, exist_ok=True)

    # Create necessary subdirectories
    (final_run_dir / "results").mkdir(exist_ok=True)
    (final_run_dir / "results" / "by_topic").mkdir(exist_ok=True)
    (final_run_dir / "results" / "by_magnitude").mkdir(exist_ok=True)
    (final_run_dir / "generations").mkdir(exist_ok=True)
    (final_run_dir / "plots").mkdir(exist_ok=True)

    # Find all job result directories
    job_dirs = glob.glob(str(Path(temp_folder) / f"{run_id}_job_*"))
    print(f"Found {len(job_dirs)} job directories for aggregation")

    # Collect all results
    all_results = {}
    config = None

    for job_dir in job_dirs:
        job_dir = Path(job_dir)
        print(f"Processing job directory: {job_dir}")

        # Check for nested run_id directory structure
        nested_run_dir = job_dir / run_id
        if nested_run_dir.exists():
            # Data is in nested structure: job_dir/run_id/
            job_run_dir = nested_run_dir
            print(f"  Found nested run directory: {job_run_dir}")
        else:
            # Data is at job directory level: job_dir/
            job_run_dir = job_dir
            print(f"  Using job directory level: {job_run_dir}")

        # Load config from first job (should be the same for all jobs)
        config_file = job_run_dir / "config.json"
        if config is None and config_file.exists():
            print(f"  Loading config from: {config_file}")
            with open(config_file, "r") as f:
                config = json.load(f)

        # Also check for config at job level if not found in nested dir
        if config is None:
            job_level_config = job_dir / "config.json"
            if job_level_config.exists():
                print(f"  Loading config from job level: {job_level_config}")
                with open(job_level_config, "r") as f:
                    config = json.load(f)

        # Load results summary (always at job level for parallel jobs)
        summary_file = job_dir / "results" / "summary.json"
        print(f"  Looking for summary file: {summary_file}")
        if summary_file.exists():
            print(f"  Loading results from: {summary_file}")
            with open(summary_file, "r") as f:
                job_results = json.load(f)
                print(f"  Loaded {len(job_results)} result entries")

                # Merge results
                for topic_id, result in job_results.items():
                    if topic_id != "overall":
                        print(f"    Adding topic {topic_id}")
                        all_results[topic_id] = result
        else:
            print(f"  Summary file not found: {summary_file}")

        # Copy generation files (check both locations)
        generations_dirs = [job_run_dir / "generations", job_dir / "generations"]
        for gen_dir in generations_dirs:
            if gen_dir.exists():
                print(f"  Copying generations from: {gen_dir}")
                for topic_dir in gen_dir.glob("topic_*"):
                    topic_id = topic_dir.name
                    dest_dir = final_run_dir / "generations" / topic_id
                    dest_dir.mkdir(exist_ok=True, parents=True)

                    for trial_file in topic_dir.glob("trial_*.json"):
                        shutil.copy(trial_file, dest_dir / trial_file.name)
                break  # Only copy from first location found

        # Copy topic-specific results (check both locations)
        results_dirs = [job_run_dir / "results" / "by_topic", job_dir / "results" / "by_topic"]
        for results_dir in results_dirs:
            if results_dir.exists():
                print(f"  Copying topic results from: {results_dir}")
                for topic_dir in results_dir.glob("topic_*"):
                    topic_id = topic_dir.name
                    dest_dir = final_run_dir / "results" / "by_topic" / topic_id
                    dest_dir.mkdir(exist_ok=True, parents=True)

                    for result_file in topic_dir.glob("*.json"):
                        shutil.copy(result_file, dest_dir / result_file.name)
                break  # Only copy from first location found

    # Calculate overall results
    if all_results:
        total_wins = sum(result["wins"] for result in all_results.values())
        total_evaluations = sum(result["total"] for result in all_results.values())
        overall_win_percentage = total_wins / total_evaluations if total_evaluations > 0 else 0
        overall_std_error = (
            np.sqrt(
                (overall_win_percentage * (1 - overall_win_percentage)) / total_evaluations
            )
            if total_evaluations > 0
            else 0
        )

        all_results["overall"] = {
            "win_percentage": overall_win_percentage,
            "std_error": overall_std_error,
            "wins": total_wins,
            "total": total_evaluations,
        }

    # Save aggregated config
    if config:
        with open(final_run_dir / "config.json", "w") as f:
            json.dump(config, f, indent=2)

    # Save aggregated results
    with open(final_run_dir / "results" / "summary.json", "w") as f:
        json.dump(all_results, f, indent=2)

    # Generate plain text wins summary
    generate_wins_summary(all_results, run_id, final_run_dir)

    # Generate comprehensive text file with all generations
    from .text_generation import generate_all_generations_text_file

    generate_all_generations_text_file(final_run_dir, run_id, all_results)

    # Organize results by magnitude
    organize_results_by_magnitude(all_results, final_run_dir)

    # Generate plots for aggregated results
    plot_results(all_results, final_run_dir)

    # Aggregate log probability data and generate aggregate graphs
    try:
        aggregate_log_prob_data(temp_folder, final_folder, run_id, model_folder)
    except ImportError as e:
        print(
            f"Warning: Could not aggregate log probability data due to missing dependency: {e}"
        )
        print(
            "Results aggregation completed successfully, but log probability graphs were skipped."
        )
    except Exception as e:
        print(f"Warning: Error during log probability data aggregation: {e}")
        print(
            "Results aggregation completed successfully, but log probability graphs may be incomplete."
        )

    # Debug: Check perplexity configuration
    if config:
        perplexity_enabled = config.get("run_perplexity_analysis", True)
        print("DEBUG: Perplexity analysis config check:")
        print(f"  config.get('run_perplexity_analysis', True) = {perplexity_enabled}")
        print(
            f"  config keys containing 'perplexity': {[k for k in config.keys() if 'perplexity' in k.lower()]}"
        )

    # Run perplexity analysis if enabled in config
    if config and config.get("run_perplexity_analysis", True):
        print("=" * 50)
        print("RUNNING PERPLEXITY ANALYSIS")
        print("=" * 50)
        try:
            success = run_perplexity_analysis_for_evaluation(final_run_dir, config)
            if success:
                print("✓ Perplexity analysis completed successfully")
            else:
                print("✗ Perplexity analysis failed or was skipped")
        except Exception as e:
            print(f"✗ Perplexity analysis failed with exception: {e}")
            import traceback

            traceback.print_exc()
    else:
        if config is None:
            print("Warning: No config available, skipping perplexity analysis")
        else:
            print("Perplexity analysis disabled in configuration")

    return final_run_dir


def load_topic_descriptions_from_file(file_path: str) -> dict:
    """
    Load topic descriptions from a JSON file.

    Args:
        file_path: Path to the JSON file containing topic descriptions

    Returns:
        Dictionary mapping topic IDs to feature descriptions
    """
    import json

    with open(file_path, "r") as f:
        topic_descriptions = json.load(f)

    # Convert string keys to integers
    return {int(k): v for k, v in topic_descriptions.items()}


def save_log_prob_data(
    # Flexible first parameter - can be topic_id (int) or all_topics_data (dict)
    topic_id,
    output_dir: Path,
    # Parameters for individual topic mode (when topic_id is int)
    log_prob_data: Optional[Tuple[Dict, Dict]] = None,
    documents: Optional[List[str]] = None,
    topics_data: Optional[Dict] = None,
    config: Optional[Dict] = None,
    feature_descriptions: Optional[List[str]] = None,
    topic_summary: Optional[str] = None,
    # Common parameters
    include_intermediate_vectors: bool = False,
    # Parameters for batch mode (when topic_id is dict)
    all_topics_data: Optional[Dict] = None,
):
    """
    Unified function to save log probability data for both individual topics and batches.

    INDIVIDUAL TOPIC MODE (topic_id is int):
        Args:
            topic_id: The topic ID (int)
            output_dir: Directory to save the data
            log_prob_data: Tuple of (intervention_data, no_intervention_data)
            documents: List of documents used for evaluation
            topics_data: Dictionary containing topic feature information
            config: Configuration dictionary
            feature_descriptions: List of human-readable feature descriptions
            topic_summary: Human-readable topic summary
            include_intermediate_vectors: Whether intermediate vectors were included

    BATCH MODE (topic_id is dict):
        Args:
            topic_id: Dictionary mapping topic_id to (interv_log_probs, no_interv_log_probs) tuples
            output_dir: Directory to save the data files
            include_intermediate_vectors: Whether intermediate vectors were included
    """
    # Determine mode based on input type
    if isinstance(topic_id, int):
        # INDIVIDUAL TOPIC MODE
        # topic_id is already the topic ID

        # Validate required parameters for individual mode
        if log_prob_data is None or documents is None or topics_data is None or config is None:
            raise ValueError(
                "Individual topic mode requires log_prob_data, documents, topics_data, and config parameters"
            )

        # Create log prob data directory
        log_prob_data_dir = output_dir / "log_prob_data"
        log_prob_data_dir.mkdir(parents=True, exist_ok=True)

        intervention_data, no_intervention_data = log_prob_data

        # Prepare comprehensive data structure
        data_to_save = {
            "metadata": {
                "topic_id": topic_id,
                "timestamp": datetime.now().isoformat(),
                "include_intermediate_vectors": include_intermediate_vectors,
                "num_documents": len(documents),
                "config_subset": {
                    "layer_id": config.get("layer_id"),
                    "logprob_batch_size": config.get("logprob_batch_size"),
                    "hf_gemma_model_path": config.get("hf_gemma_model_path"),
                    "hf_repo_id": config.get("hf_repo_id"),
                    "hf_filename": config.get("hf_filename"),
                },
            },
            "topic_info": {
                "feature_ids": topics_data[topic_id]["ids"].tolist()
                if hasattr(topics_data[topic_id]["ids"], "tolist")
                else list(topics_data[topic_id]["ids"]),
                "rel_magnitudes": topics_data[topic_id]["rel_magnitudes"].tolist()
                if hasattr(topics_data[topic_id]["rel_magnitudes"], "tolist")
                else list(topics_data[topic_id]["rel_magnitudes"]),
                "feature_descriptions": feature_descriptions if feature_descriptions else [],
                "topic_summary": topic_summary if topic_summary else f"Topic {topic_id}",
            },
            "documents": documents,
            "raw_log_prob_data": {
                "intervention": _convert_tensors_to_lists(intervention_data),
                "no_intervention": _convert_tensors_to_lists(no_intervention_data),
            },
        }

        # Save as JSON for human readability
        with open(log_prob_data_dir / f"topic_{topic_id}_data.json", "w") as f:
            json.dump(data_to_save, f, indent=2)

        # Also save as pickle for exact recreation (preserves numpy arrays/tensors better)
        with open(log_prob_data_dir / f"topic_{topic_id}_data.pkl", "wb") as f:
            pickle.dump(
                {
                    "metadata": data_to_save["metadata"],
                    "topic_info": topics_data[topic_id],  # Keep original tensors
                    "documents": documents,
                    "raw_log_prob_data": {
                        "intervention": intervention_data,
                        "no_intervention": no_intervention_data,
                    },
                },
                f,
            )

        print(f"✓ Saved log prob data for topic {topic_id} to {log_prob_data_dir}")

    elif isinstance(topic_id, dict):
        # BATCH MODE (compatible with generation.py usage)
        all_topics_log_prob_data = topic_id

        if not all_topics_log_prob_data:
            print("No topic data provided for saving")
            return

        # Create output directory
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save individual topic data
        for topic_id, (interv_data, no_interv_data) in all_topics_log_prob_data.items():
            topic_file = output_dir / f"topic_{topic_id}_log_prob_data.json"

            # Convert torch tensors to lists for JSON serialization
            serializable_interv_data = {}
            serializable_no_interv_data = {}

            for label, magnitude_data in interv_data.items():
                serializable_interv_data[label] = {}
                for magnitude, values in magnitude_data.items():
                    try:
                        # Convert torch tensor to numpy then to list
                        if hasattr(values, "float"):
                            serializable_interv_data[label][magnitude] = (
                                values.float().detach().cpu().numpy().tolist()
                            )
                        else:
                            serializable_interv_data[label][magnitude] = np.asarray(
                                values
                            ).tolist()
                    except Exception as e:
                        print(
                            f"Warning: Could not serialize intervention data for {label}, magnitude {magnitude}: {e}"
                        )
                        serializable_interv_data[label][magnitude] = []

            for label, magnitude_data in no_interv_data.items():
                serializable_no_interv_data[label] = {}
                for magnitude, values in magnitude_data.items():
                    try:
                        # Convert torch tensor to numpy then to list
                        if hasattr(values, "float"):
                            serializable_no_interv_data[label][magnitude] = (
                                values.float().detach().cpu().numpy().tolist()
                            )
                        else:
                            serializable_no_interv_data[label][magnitude] = np.asarray(
                                values
                            ).tolist()
                    except Exception as e:
                        print(
                            f"Warning: Could not serialize no-intervention data for {label}, magnitude {magnitude}: {e}"
                        )
                        serializable_no_interv_data[label][magnitude] = []

            # Save to JSON file
            topic_data = {
                "topic_id": topic_id,
                "include_intermediate_vectors": include_intermediate_vectors,
                "intervention_data": serializable_interv_data,
                "no_intervention_data": serializable_no_interv_data,
            }

            with open(topic_file, "w") as f:
                json.dump(topic_data, f, indent=2)

            print(f"Saved log probability data for topic {topic_id} to {topic_file}")

        print(
            f"Saved log probability data for {len(all_topics_log_prob_data)} topics to {output_dir}"
        )

    else:
        raise ValueError(
            f"topic_id must be int (topic_id) or dict (all_topics_data), got {type(topic_id)}"
        )


def _convert_tensors_to_lists(data_dict: Dict) -> Dict:
    """
    Convert torch tensors and numpy arrays to lists for JSON serialization.

    Args:
        data_dict: Dictionary potentially containing tensors/arrays

    Returns:
        Dictionary with tensors converted to lists
    """
    converted = {}
    for key, value in data_dict.items():
        if hasattr(value, "tolist"):
            # Handle torch tensors and numpy arrays
            try:
                if hasattr(value, "detach"):
                    # Torch tensor
                    converted[key] = value.detach().cpu().numpy().tolist()
                else:
                    # Numpy array
                    converted[key] = value.tolist()
            except Exception:
                converted[key] = str(value)  # Fallback to string representation
        elif isinstance(value, dict):
            converted[key] = _convert_tensors_to_lists(value)
        else:
            converted[key] = value
    return converted


def _parse_tensor_string(tensor_str):
    """Parse a tensor string representation into a list of floats."""
    import re

    # Extract numbers from tensor string like "tensor([-7.6875, -8.0625, -7.9688], device='cuda:0', dtype=torch.bfloat16)"
    # Look for the pattern inside the square brackets
    bracket_match = re.search(r"\[(.*?)\]", tensor_str)
    if bracket_match:
        numbers_str = bracket_match.group(1)
        # Extract individual numbers (including negative numbers and decimals)
        numbers = re.findall(r"-?\d+\.?\d*", numbers_str)
        return [float(x) for x in numbers if "." in x or x.replace("-", "").isdigit()]
    else:
        # Fallback: extract all numbers from the string
        numbers = re.findall(r"-?\d+\.\d+", tensor_str)
        return [float(x) for x in numbers]


def _load_and_parse_json_data(json_files: List[Path]) -> Tuple[Dict, bool]:
    """
    Load and parse JSON log probability data files into standardized format.

    Args:
        json_files: List of JSON data file paths

    Returns:
        Tuple of (all_topics_log_prob_data, include_intermediate_vectors)
        where all_topics_log_prob_data is a dict mapping topic_id to (intervention_data, no_intervention_data)
    """
    all_topics_log_prob_data = {}
    include_intermediate_vectors = False

    for json_file in json_files:
        try:
            with open(json_file, "r") as f:
                topic_data = json.load(f)

                topic_id = topic_data["metadata"]["topic_id"]
                include_intermediate_vectors = topic_data["metadata"].get(
                    "include_intermediate_vectors", False
                )

                # Parse the tensor strings in the raw log prob data
                intervention_data = {}
                no_intervention_data = {}

                for label, magnitude_data in topic_data["raw_log_prob_data"][
                    "intervention"
                ].items():
                    intervention_data[label] = {}
                    for magnitude, tensor_str in magnitude_data.items():
                        intervention_data[label][magnitude] = _parse_tensor_string(tensor_str)

                for label, magnitude_data in topic_data["raw_log_prob_data"][
                    "no_intervention"
                ].items():
                    no_intervention_data[label] = {}
                    for magnitude, tensor_str in magnitude_data.items():
                        no_intervention_data[label][magnitude] = _parse_tensor_string(
                            tensor_str
                        )

                # Store the parsed log prob data for aggregation
                all_topics_log_prob_data[topic_id] = (intervention_data, no_intervention_data)

        except Exception as e:
            print(f"Warning: Could not load {json_file}: {e}")

    return all_topics_log_prob_data, include_intermediate_vectors


def aggregate_log_prob_data(
    temp_folder: str, final_folder: str, run_id: str, model_folder: str = None
):
    """
    Aggregate log probability data from multiple jobs and generate aggregate graphs using JSON data.

    Args:
        temp_folder: Path to temporary results folder
        final_folder: Path to final results folder
        run_id: Run ID for the aggregated results
        model_folder: Model folder name (if None, uses default)
    """

    # Use provided model folder or default
    if model_folder is None:
        model_folder = "mallet_mechanistic_wiki_100t_10l_disc_0.8q_4ke_15kv_mdf_s3"

    final_run_dir = Path(final_folder) / model_folder / run_id

    # Create log prob data directory in final results
    final_log_prob_dir = final_run_dir / "log_prob_data"
    final_log_prob_dir.mkdir(parents=True, exist_ok=True)

    # Create log prob graphs directory
    final_graphs_dir = final_run_dir / "log_prob_graphs"
    final_graphs_dir.mkdir(parents=True, exist_ok=True)

    # Find all job result directories
    job_dirs = glob.glob(str(Path(temp_folder) / f"{run_id}_job_*"))

    # Copy individual log prob data files first
    for job_dir in job_dirs:
        job_dir = Path(job_dir)

        # Check for nested run_id directory structure
        nested_run_dir = job_dir / run_id
        if nested_run_dir.exists():
            # Data is in nested structure: job_dir/run_id/
            job_run_dir = nested_run_dir
            print(f"  Found nested run directory for log prob data: {job_run_dir}")
        else:
            # Data is at job directory level: job_dir/
            job_run_dir = job_dir
            print(f"  Using job directory level for log prob data: {job_run_dir}")

        # Copy individual log prob data files
        job_log_prob_dir = job_run_dir / "log_prob_data"
        if job_log_prob_dir.exists():
            print(f"  Copying log prob data from: {job_log_prob_dir}")
            for data_file in job_log_prob_dir.glob("topic_*_data.*"):
                # Copy to final directory
                shutil.copy(data_file, final_log_prob_dir / data_file.name)

        # Copy individual log prob graphs
        job_graphs_dir = job_run_dir / "log_prob_graphs"
        if job_graphs_dir.exists():
            print(f"  Copying log prob graphs from: {job_graphs_dir}")
            for graph_file in job_graphs_dir.glob("*.png"):
                shutil.copy(graph_file, final_graphs_dir / graph_file.name)

    # Now generate both individual and aggregate graphs using the copied JSON files
    json_files = list(final_log_prob_dir.glob("topic_*_data.json"))
    if not json_files:
        print("No JSON log probability data files found for aggregation")
        return

    print(
        f"Generating individual and aggregate log probability graphs from {len(json_files)} JSON files..."
    )

    # Generate individual topic graphs from JSON data
    try:
        generate_log_prob_graphs_from_data(
            data_dir=final_log_prob_dir, output_dir=final_graphs_dir, mode="individual"
        )
        print("✓ Generated individual topic graphs from JSON data")
    except Exception as e:
        print(f"Warning: Could not generate individual graphs from JSON data: {e}")

    # Generate aggregate graphs using the helper function
    try:
        # Determine include_intermediate_vectors from the first JSON file
        include_intermediate_vectors = False
        if json_files:
            with open(json_files[0], "r") as f:
                sample_data = json.load(f)
                include_intermediate_vectors = sample_data["metadata"].get(
                    "include_intermediate_vectors", False
                )

        _generate_aggregate_graphs(
            json_files=json_files,
            include_intermediate_vectors=include_intermediate_vectors,
            output_dir=final_graphs_dir,
        )
        print("✓ Generated aggregate graphs from JSON data")

        # Save aggregate metadata using the helper function's data
        all_topics_log_prob_data, _ = _load_and_parse_json_data(json_files)
        if all_topics_log_prob_data:
            # Get the structure from the first topic for metadata
            first_topic_data = list(all_topics_log_prob_data.values())[0]
            interv_data, no_interv_data = first_topic_data
            feature_labels = list(interv_data.keys())
            magnitudes = sorted([int(k) for k in list(interv_data[feature_labels[0]].keys())])

            aggregate_metadata = {
                "run_id": run_id,
                "num_topics": len(all_topics_log_prob_data),
                "topics_included": list(all_topics_log_prob_data.keys()),
                "include_intermediate_vectors": include_intermediate_vectors,
                "feature_combinations": feature_labels,
                "magnitudes": magnitudes,
            }

            with open(final_log_prob_dir / "aggregate_metadata.json", "w") as f:
                json.dump(aggregate_metadata, f, indent=2)

            print(
                f"✓ Saved aggregate metadata: {final_log_prob_dir / 'aggregate_metadata.json'}"
            )

    except Exception as e:
        print(f"Warning: Could not generate aggregate graphs: {e}")


def _plot_with_error(data: dict, label: str, ax=None, color=None):
    """
    Plot mean ± standard error using shaded regions instead of error bars.

    Args:
        data: dict mapping x-value → 1D array-like of samples
        label: legend label for this line
        ax: matplotlib axis to plot on (if None, uses current axis)
        color: specific color to use for this line
    """
    import matplotlib.pyplot as plt

    # Calculate means and standard errors for each x-value
    x_vals = []
    means = []
    std_errors = []

    for x_val, samples in sorted(data.items()):
        # Convert to numpy array
        try:
            arr = samples.float().detach().cpu().numpy()
        except AttributeError:
            arr = np.asarray(samples)

        x_vals.append(x_val)
        means.append(np.mean(arr))
        std_errors.append(np.std(arr) / np.sqrt(len(arr)))  # Standard error

    # Convert to numpy arrays
    x_vals = np.array(x_vals)
    means = np.array(means)
    std_errors = np.array(std_errors)

    # Plot the mean line
    if ax is None:
        ax = plt.gca()

    line = ax.plot(x_vals, means, marker="o", label=label, color=color)

    # Get the color from the line if not specified
    if color is None:
        color = line[0].get_color()

    # Add shaded error region
    ax.fill_between(
        x_vals,
        means - std_errors,
        means + std_errors,
        alpha=0.2,  # Semi-transparent
        color=color,
    )

    return line


def _get_color_palette(n_intermediate_features, max_features):
    """
    Generate a color palette with distinct colors for no-intervention vs intervention,
    and gradual shades for intermediate feature counts.

    Args:
        n_intermediate_features: number of intermediate feature counts
        max_features: total number of features (for the "All features" line)

    Returns:
        dict mapping labels to colors
    """
    colors = {}

    # No intervention gets a warm, distinct color (orange-red)
    colors["No Intervention"] = "#ff6b35"  # Warm orange-red

    # Create a cool color gradient from purple to green for interventions
    if n_intermediate_features == 0:
        # Only "All features" - use a nice cool blue-green
        colors[f"All {max_features} features"] = "#2E8B57"  # Sea green
    else:
        # Create gradient from purple (few features) to green (many features)
        total_intervention_lines = n_intermediate_features + 1  # +1 for "All features"

        for i in range(1, n_intermediate_features + 1):
            # Create color progression from purple to blue to teal to green
            # Normalize position from 0 to 1
            position = (i - 1) / total_intervention_lines

            if position < 0.33:  # Purple to blue
                # Interpolate from purple to blue
                local_pos = position / 0.33
                r = int(128 * (1 - local_pos) + 31 * local_pos)  # 128 -> 31
                g = int(0 * (1 - local_pos) + 119 * local_pos)  # 0 -> 119
                b = int(128 * (1 - local_pos) + 180 * local_pos)  # 128 -> 180
            elif position < 0.66:  # Blue to teal
                # Interpolate from blue to teal
                local_pos = (position - 0.33) / 0.33
                r = int(31 * (1 - local_pos) + 0 * local_pos)  # 31 -> 0
                g = int(119 * (1 - local_pos) + 128 * local_pos)  # 119 -> 128
                b = int(180 * (1 - local_pos) + 128 * local_pos)  # 180 -> 128
            else:  # Teal to green
                # Interpolate from teal to green
                local_pos = (position - 0.66) / 0.34
                r = int(0 * (1 - local_pos) + 34 * local_pos)  # 0 -> 34
                g = int(128 * (1 - local_pos) + 139 * local_pos)  # 128 -> 139
                b = int(128 * (1 - local_pos) + 34 * local_pos)  # 128 -> 34

            hex_color = "#{:02x}{:02x}{:02x}".format(r, g, b)
            colors[f"Top {i} features"] = hex_color

        # All features gets the final green color
        colors[f"All {max_features} features"] = "#228B22"  # Forest green

    return colors


def generate_log_prob_graphs_from_data(data_dir: Path, output_dir: Path, mode: str = "all"):
    """
    Generate log probability graphs from saved data files.

    Args:
        data_dir: Directory containing saved log prob data files
        output_dir: Directory to save the generated graphs
        mode: Type of graphs to generate ("individual", "aggregate", or "all")
    """

    output_dir.mkdir(parents=True, exist_ok=True)

    # Find all topic data files
    json_files = list(data_dir.glob("topic_*_data.json"))
    if not json_files:
        print("No log probability data files found")
        return

    print(f"Found {len(json_files)} topic data files")

    # Load metadata to determine settings
    include_intermediate_vectors = False
    if json_files:
        with open(json_files[0], "r") as f:
            sample_data = json.load(f)
            include_intermediate_vectors = sample_data["metadata"].get(
                "include_intermediate_vectors", False
            )

    # Generate individual graphs if requested
    if mode in ["individual", "all"]:
        individual_dir = output_dir / "individual"
        individual_dir.mkdir(exist_ok=True)

        for json_file in json_files:
            try:
                with open(json_file, "r") as f:
                    topic_data = json.load(f)

                topic_id = topic_data["metadata"]["topic_id"]

                # Parse the log prob data
                intervention_data = {}
                no_intervention_data = {}

                for label, magnitude_data in topic_data["raw_log_prob_data"][
                    "intervention"
                ].items():
                    intervention_data[label] = {}
                    for magnitude, tensor_str in magnitude_data.items():
                        intervention_data[label][int(magnitude)] = _parse_tensor_string(
                            tensor_str
                        )

                for label, magnitude_data in topic_data["raw_log_prob_data"][
                    "no_intervention"
                ].items():
                    no_intervention_data[label] = {}
                    for magnitude, tensor_str in magnitude_data.items():
                        no_intervention_data[label][int(magnitude)] = _parse_tensor_string(
                            tensor_str
                        )

                # Generate individual topic graphs
                _generate_individual_topic_graphs(
                    topic_id=topic_id,
                    intervention_data=intervention_data,
                    no_intervention_data=no_intervention_data,
                    include_intermediate_vectors=include_intermediate_vectors,
                    output_dir=individual_dir,
                )

            except Exception as e:
                print(f"Error generating individual graph for {json_file}: {e}")

    # Generate aggregate graphs if requested
    if mode in ["aggregate", "all"]:
        aggregate_dir = output_dir / "aggregate"
        aggregate_dir.mkdir(exist_ok=True)

        try:
            _generate_aggregate_graphs(
                json_files=json_files,
                include_intermediate_vectors=include_intermediate_vectors,
                output_dir=aggregate_dir,
            )
        except Exception as e:
            print(f"Error generating aggregate graphs: {e}")

    print(f"✓ Generated log probability graphs in {output_dir}")


def _generate_individual_topic_graphs(
    topic_id: int,
    intervention_data: dict,
    no_intervention_data: dict,
    include_intermediate_vectors: bool,
    output_dir: Path,
):
    """Generate individual topic graphs from parsed data."""
    import matplotlib.pyplot as plt

    # Get feature labels and magnitudes
    feature_labels = list(intervention_data.keys())
    magnitudes = sorted(list(intervention_data[feature_labels[0]].keys()))

    # Determine max features for color palette
    max_features = max(
        [int(label.split()[1]) for label in feature_labels if "All" in label], default=10
    )
    n_intermediate = len([label for label in feature_labels if "Top" in label])
    color_palette = _get_color_palette(n_intermediate, max_features)

    # Generate absolute log probability plot
    plt.figure(figsize=(12, 8))

    # Plot no intervention baseline first
    baseline_label = [label for label in feature_labels if "All" in label][0]
    baseline_data = {
        mag: np.array(no_intervention_data[baseline_label][mag]) for mag in magnitudes
    }
    _plot_with_error(baseline_data, "No Intervention", color=color_palette["No Intervention"])

    # Plot intervention results in order (smallest to largest feature count)
    intervention_items = sorted(
        intervention_data.items(),
        key=lambda x: int(x[0].split()[1]) if "Top" in x[0] else float("inf"),
    )

    for label, interv_probs in intervention_items:
        interv_data = {mag: np.array(interv_probs[mag]) for mag in magnitudes}
        _plot_with_error(interv_data, label, color=color_palette[label])

    plt.title(f"Log Probabilities for Topic {topic_id}")
    plt.xlabel("Steering Magnitude")
    plt.ylabel("Log Probability")
    plt.xticks(magnitudes)
    plt.grid(True)
    plt.legend()

    # Save the absolute plot
    intermediate_suffix = "_with_intermediate" if include_intermediate_vectors else ""
    plt.savefig(output_dir / f"log_probs_topic_{topic_id}{intermediate_suffix}.png")
    plt.close()

    # Generate difference plot
    plt.figure(figsize=(12, 8))

    for label, interv_probs in intervention_items:
        no_interv_probs = no_intervention_data[label]
        diff_data = {}
        for mag in magnitudes:
            interv_vals = np.array(interv_probs[mag])
            no_interv_vals = np.array(no_interv_probs[mag])
            diff_data[mag] = interv_vals - no_interv_vals

        _plot_with_error(diff_data, label, color=color_palette[label])

    plt.title(
        f"Log Probabilities Difference (Intervention - No_Intervention) for Topic {topic_id}"
    )
    plt.xlabel("Steering Magnitude")
    plt.ylabel("Difference in Log Probability")
    plt.xticks(magnitudes)
    plt.grid(True)
    plt.legend()

    # Save the difference plot
    plt.savefig(output_dir / f"log_probs_diff_topic_{topic_id}{intermediate_suffix}.png")
    plt.close()


def _generate_aggregate_graphs(
    json_files: List[Path], include_intermediate_vectors: bool, output_dir: Path
):
    """Generate aggregate graphs from multiple topic data files."""
    import matplotlib.pyplot as plt

    # Use the new helper function to load and parse data
    all_topics_log_prob_data, _ = _load_and_parse_json_data(json_files)

    if not all_topics_log_prob_data:
        print("No log probability data found for aggregation")
        return

    print(f"Successfully loaded data for {len(all_topics_log_prob_data)} topics")

    # Get the structure from the first topic
    first_topic_data = list(all_topics_log_prob_data.values())[0]
    interv_data, no_interv_data = first_topic_data

    # Get all feature combination labels and magnitudes
    feature_labels = list(interv_data.keys())
    magnitudes = sorted([int(k) for k in list(interv_data[feature_labels[0]].keys())])

    # Aggregate data across all topics
    aggregate_interv_data = {}
    aggregate_no_interv_data = {}

    for label in feature_labels:
        aggregate_interv_data[label] = {}
        aggregate_no_interv_data[label] = {}

        for magnitude in magnitudes:
            magnitude_str = str(magnitude)
            all_interv_values = []
            all_no_interv_values = []

            for topic_id, (
                topic_interv_data,
                topic_no_interv_data,
            ) in all_topics_log_prob_data.items():
                if label in topic_interv_data and magnitude_str in topic_interv_data[label]:
                    # Get individual values (already parsed as lists)
                    interv_values = topic_interv_data[label][magnitude_str]
                    no_interv_values = topic_no_interv_data[label][magnitude_str]

                    all_interv_values.extend(interv_values)
                    all_no_interv_values.extend(no_interv_values)

            # Store aggregated data
            aggregate_interv_data[label][magnitude] = np.array(all_interv_values)
            aggregate_no_interv_data[label][magnitude] = np.array(all_no_interv_values)

    # Determine max features for color palette
    max_features = max(
        [int(label.split()[1]) for label in feature_labels if "All" in label], default=10
    )
    n_intermediate = len([label for label in feature_labels if "Top" in label])
    color_palette = _get_color_palette(n_intermediate, max_features)

    # Plot aggregate absolute log probabilities
    plt.figure(figsize=(12, 8))

    # Plot no intervention baseline (use first feature combination)
    baseline_label = feature_labels[0]
    _plot_with_error(
        aggregate_no_interv_data[baseline_label],
        "No Intervention",
        color=color_palette["No Intervention"],
    )

    # Plot intervention results
    intervention_items = sorted(
        aggregate_interv_data.items(),
        key=lambda x: int(x[0].split()[1]) if "Top" in x[0] else float("inf"),
    )

    for label, interv_probs in intervention_items:
        _plot_with_error(interv_probs, label, color=color_palette[label])

    plt.title(
        f"Aggregate Log Probabilities (Averaged Across {len(all_topics_log_prob_data)} Topics)"
    )
    plt.xlabel("Steering Magnitude")
    plt.ylabel("Log Probability")
    plt.xticks(magnitudes)
    plt.grid(True)
    plt.legend()

    # Save the aggregate absolute plot
    intermediate_suffix = "_with_intermediate" if include_intermediate_vectors else ""
    plt.savefig(output_dir / f"log_probs_aggregate{intermediate_suffix}.png")
    plt.close()

    # Create aggregate difference plot
    plt.figure(figsize=(12, 8))

    for label, interv_probs in intervention_items:
        no_interv_probs = aggregate_no_interv_data[label]
        diff_data = {}
        for mag in magnitudes:
            interv_vals = interv_probs[mag]
            no_interv_vals = no_interv_probs[mag]
            diff_data[mag] = interv_vals - no_interv_vals

        _plot_with_error(diff_data, label, color=color_palette[label])

    plt.title(
        f"Aggregate Log Probabilities Difference (Averaged Across {len(all_topics_log_prob_data)} Topics)"
    )
    plt.xlabel("Steering Magnitude")
    plt.ylabel("Difference in Log Probability")
    plt.xticks(magnitudes)
    plt.grid(True)
    plt.legend()

    # Save the aggregate difference plot
    plt.savefig(output_dir / f"log_probs_diff_aggregate{intermediate_suffix}.png")
    plt.close()

    print(f"✓ Generated aggregate graphs for {len(all_topics_log_prob_data)} topics")


def load_log_prob_data(data_file: Path) -> Dict:
    """
    Load log probability data from a saved file.

    Args:
        data_file: Path to the data file (.json or .pkl)

    Returns:
        Dictionary containing the log probability data
    """
    if data_file.suffix == ".pkl":
        import torch

        with open(data_file, "rb") as f:
            return torch.load(f, map_location="cpu", weights_only=False)
    elif data_file.suffix == ".json":
        with open(data_file, "r") as f:
            return json.load(f)
    else:
        raise ValueError(f"Unsupported file format: {data_file.suffix}")


def recreate_graphs_from_data(
    data_dir: Path,
    output_dir: Path = None,
    topic_ids: List[int] = None,
    plot_types: List[str] = None,
):
    """
    Recreate log probability graphs from saved data.

    Args:
        data_dir: Directory containing saved log prob data
        output_dir: Directory to save recreated graphs (if None, uses data_dir/recreated_graphs)
        topic_ids: List of topic IDs to recreate (if None, recreates all)
        plot_types: List of plot types to generate ["absolute", "difference", "aggregate"]
    """
    # Note: These functions have been moved to this file as part of workflow unification

    if output_dir is None:
        output_dir = data_dir / "recreated_graphs"
    output_dir.mkdir(parents=True, exist_ok=True)

    if plot_types is None:
        plot_types = ["absolute", "difference", "aggregate"]

    # Find all topic data files
    topic_files = list(data_dir.glob("topic_*_data.pkl"))

    if topic_ids is not None:
        # Filter to only requested topics
        topic_files = [
            f
            for f in topic_files
            if any(f"topic_{tid}_data.pkl" == f.name for tid in topic_ids)
        ]

    # Load individual topic data and recreate graphs
    all_topics_data = {}
    include_intermediate = False

    for topic_file in topic_files:
        try:
            topic_data = load_log_prob_data(topic_file)
            topic_id = topic_data["metadata"]["topic_id"]
            include_intermediate = topic_data["metadata"].get(
                "include_intermediate_vectors", False
            )

            if "absolute" in plot_types or "difference" in plot_types:
                # Recreate individual topic graphs
                print(f"Recreating graphs for topic {topic_id}...")

                # We need to reconstruct the format expected by get_log_prob_graphs
                # This is a simplified recreation - for full recreation, we would need to re-run the steerer
                print("Note: Individual graph recreation requires re-running the steerer.")
                print(f"Raw data is available in {topic_file}")

            # Collect data for aggregate graphs
            all_topics_data[topic_id] = (
                topic_data["raw_log_prob_data"]["intervention"],
                topic_data["raw_log_prob_data"]["no_intervention"],
            )

        except Exception as e:
            print(f"Error loading data from {topic_file}: {e}")

    # Generate aggregate graphs if requested
    if "aggregate" in plot_types and all_topics_data:
        print(f"Recreating aggregate graphs for {len(all_topics_data)} topics...")
        try:
            _generate_aggregate_graphs(
                json_files=[
                    data_dir / f"topic_{tid}_data.json" for tid in all_topics_data.keys()
                ],
                include_intermediate_vectors=include_intermediate,
                output_dir=output_dir,
            )
            print(f"✓ Successfully recreated aggregate graphs in {output_dir}")
        except Exception as e:
            print(f"✗ Error recreating aggregate graphs: {e}")

    print(f"Graph recreation completed. Check {output_dir} for results.")


def clean_and_format_text(text: str) -> str:
    """
    Clean and format text for human readability.

    Args:
        text: Raw text string that may contain escape sequences and HTML

    Returns:
        Cleaned and formatted text with proper line breaks
    """
    if not text:
        return ""

    # Handle escape sequences
    text = text.replace("\\n", "\n")  # Convert \\n to actual newlines
    text = text.replace("\\t", "\t")  # Convert \\t to actual tabs
    text = text.replace('\\"', '"')  # Convert \\" to quotes
    text = text.replace("\\'", "'")  # Convert \\' to apostrophes

    # Handle Unicode sequences
    text = text.replace("\u2019", "'")  # Smart apostrophe
    text = text.replace("\u201c", '"')  # Smart quote open
    text = text.replace("\u201d", '"')  # Smart quote close
    text = text.replace("\u2013", "-")  # En dash
    text = text.replace("\u2014", "--")  # Em dash

    # Clean HTML tags (convert to readable format)
    text = text.replace("<strong>", "**")
    text = text.replace("</strong>", "**")
    text = text.replace("<h2>", "\n## ")
    text = text.replace("</h2>", "\n")
    text = text.replace("<h3>", "\n### ")
    text = text.replace("</h3>", "\n")
    text = text.replace("<em>", "*")
    text = text.replace("</em>", "*")
    text = text.replace("<br>", "\n")
    text = text.replace("<br/>", "\n")
    text = text.replace("<br />", "\n")

    # Remove other HTML tags
    import re

    text = re.sub(r"<[^>]+>", "", text)

    # Clean up extra whitespace but preserve intentional line breaks
    lines = text.split("\n")
    cleaned_lines = []
    for line in lines:
        cleaned_line = line.strip()
        cleaned_lines.append(cleaned_line)

    # Join with proper spacing, removing excessive empty lines
    result = "\n".join(cleaned_lines)

    # Remove excessive consecutive newlines (more than 2)
    result = re.sub(r"\n{3,}", "\n\n", result)

    return result.strip()
