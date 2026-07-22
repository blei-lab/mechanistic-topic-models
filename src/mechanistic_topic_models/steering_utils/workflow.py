"""
Unified workflow for steering evaluation.

This module provides a shared workflow that can be used for both sequential
and parallel steering evaluation, maximizing code reuse while providing
consistent behavior and output formats.
"""

import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .evaluation import evaluate_steering_quality
from .generation import compute_and_save_log_prob_data
from .io_utils import (
    generate_log_prob_graphs_from_data,
    generate_wins_summary,
    load_topic_descriptions_from_file,
    setup_results_directory,
)
from .perplexity_analysis import run_perplexity_analysis_for_evaluation
from .text_generation import generate_all_generations_text_file
from .topic_utils import (
    get_top_documents_for_topic,
    get_topic_summaries_batch,
    load_topics_data,
)
from .visualization import (
    organize_results_by_magnitude,
    organize_results_by_topic,
    plot_results,
    print_results,
)


def get_output_directories(
    config: Dict, run_id: str, job_id: Optional[int] = None
) -> Tuple[Path, Path]:
    """
    Get temporary and final output directories for unified directory management.

    Args:
        config: Configuration dictionary
        run_id: Unique run identifier
        job_id: Job ID for parallel execution (None for sequential)

    Returns:
        Tuple of (temp_directory, final_directory)
    """
    temp_base = Path(config.get("temp_results_folder", "temp_steering_results"))
    final_base = Path(config.get("results_folder", "steering_evaluation_results"))

    if job_id is not None:
        # Parallel mode: job-specific temp directory
        temp_dir = temp_base / f"{run_id}_job_{job_id}"
        final_dir = final_base / config.get("model_folder", "default_model") / run_id
    else:
        # Sequential mode: sequential-specific temp directory
        temp_dir = temp_base / f"{run_id}_sequential"
        final_dir = final_base / config.get("model_folder", "default_model") / run_id

    return temp_dir, final_dir


def move_temp_to_final(temp_dir: Path, final_dir: Path) -> None:
    """
    Atomically move temporary results to final location.

    Args:
        temp_dir: Source temporary directory
        final_dir: Destination final directory
    """
    if not temp_dir.exists():
        raise ValueError(f"Temporary directory does not exist: {temp_dir}")

    # Ensure parent directory exists
    final_dir.parent.mkdir(parents=True, exist_ok=True)

    # Remove final directory if it exists (for clean overwrite)
    if final_dir.exists():
        shutil.rmtree(final_dir)

    # Move temp to final location
    shutil.move(str(temp_dir), str(final_dir))
    print(f"✓ Moved results from {temp_dir} to {final_dir}")


def cleanup_temp_directory(temp_dir: Path) -> None:
    """
    Clean up temporary directory after successful move.

    Args:
        temp_dir: Temporary directory to clean up
    """
    if temp_dir.exists():
        shutil.rmtree(temp_dir)
        print(f"✓ Cleaned up temporary directory: {temp_dir}")


def resume_from_checkpoint(temp_dir: Path) -> Optional[Dict]:
    """
    Check if partial results exist and can be resumed from.

    Args:
        temp_dir: Temporary directory to check for checkpoints

    Returns:
        Dictionary of partial results if found, None otherwise
    """
    checkpoint_file = temp_dir / "results" / "summary.json"
    if checkpoint_file.exists():
        try:
            with open(checkpoint_file, "r") as f:
                partial_results = json.load(f)
            print(
                f"✓ Found checkpoint with {len(partial_results) - 1} completed topics"
            )  # -1 for 'overall'
            return partial_results
        except Exception as e:
            print(f"Warning: Could not load checkpoint: {e}")
    return None


def get_remaining_topics(all_topics: List[int], partial_results: Dict) -> List[int]:
    """
    Get list of topics that still need to be evaluated.

    Args:
        all_topics: List of all topics to evaluate
        partial_results: Dictionary of partial results from checkpoint

    Returns:
        List of topics that still need evaluation
    """
    completed_topics = set()
    for topic_id_str in partial_results.keys():
        if topic_id_str != "overall":
            try:
                completed_topics.add(int(topic_id_str))
            except ValueError:
                continue

    remaining_topics = [t for t in all_topics if t not in completed_topics]
    print(f"✓ {len(completed_topics)} topics completed, {len(remaining_topics)} remaining")
    return remaining_topics


def generate_final_outputs(final_dir: Path, results: Dict, config: Dict) -> None:
    """
    Generate all final outputs from prepared results and data.

    This function assumes all data (results, generations, log_prob_data)
    is already in the final_dir and ready for processing.

    Args:
        final_dir: Final directory containing all prepared data
        results: Dictionary of evaluation results
        config: Configuration dictionary
    """
    run_id = final_dir.name

    print("=" * 50)
    print("GENERATING FINAL OUTPUTS")
    print("=" * 50)

    # 1. Console output and visualizations
    print_results(results)
    plot_results(results, final_dir)
    organize_results_by_magnitude(results, final_dir)
    organize_results_by_topic(results, final_dir)

    # 2. Text summaries and comprehensive outputs
    generate_wins_summary(results, run_id, final_dir)
    generate_all_generations_text_file(final_dir, run_id, results)

    # 3. Perplexity analysis (if enabled)
    perplexity_enabled = config.get("run_perplexity_analysis", True)
    print("DEBUG: Perplexity analysis config check:")
    print(f"  config.get('run_perplexity_analysis', True) = {perplexity_enabled}")
    print(
        f"  config keys containing 'perplexity': {[k for k in config.keys() if 'perplexity' in k.lower()]}"
    )

    if perplexity_enabled:
        print("=" * 50)
        print("RUNNING PERPLEXITY ANALYSIS")
        print("=" * 50)
        try:
            success = run_perplexity_analysis_for_evaluation(final_dir, config)
            if success:
                print("✓ Perplexity analysis completed successfully")
            else:
                print("✗ Perplexity analysis failed or was skipped")
        except Exception as e:
            print(f"✗ Perplexity analysis failed with exception: {e}")
            import traceback

            traceback.print_exc()
    else:
        print("Perplexity analysis disabled in configuration")

    # 4. Log probability graphs (if data exists)
    log_prob_data_dir = final_dir / "log_prob_data"
    if log_prob_data_dir.exists():
        print("Generating log probability graphs from saved data...")
        try:
            generate_log_prob_graphs_from_data(
                data_dir=log_prob_data_dir,
                output_dir=final_dir / "log_prob_graphs",
                mode="all",
            )
        except Exception as e:
            print(f"Warning: Could not generate log probability graphs: {e}")

    print(f"✓ Final outputs generation completed in {final_dir}")


def save_results_to_temp(results: Dict, temp_dir: Path, config: Dict) -> None:
    """
    Save evaluation results to temporary directory.

    Args:
        results: Evaluation results dictionary
        temp_dir: Temporary directory to save to
        config: Configuration dictionary
    """
    # Ensure results directory exists
    results_dir = temp_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # Save summary results
    summary_file = results_dir / "summary.json"
    try:
        with open(summary_file, "w") as f:
            # Convert torch tensors to lists for JSON serialization
            serializable_results = {}
            for topic_id, result in results.items():
                if topic_id == "overall":
                    serializable_results[str(topic_id)] = result
                    continue

                serializable_result = {
                    "win_percentage": float(result["win_percentage"]),
                    "std_error": float(result["std_error"]),
                    "wins": int(result["wins"]),
                    "total": int(result["total"]),
                    "detailed_results": [],
                }

                for detail in result.get("detailed_results", []):
                    serializable_detail = {k: v for k, v in detail.items()}
                    serializable_result["detailed_results"].append(serializable_detail)

                serializable_results[str(topic_id)] = serializable_result

            json.dump(serializable_results, f, indent=2)
        print(f"✓ Summary results saved to {summary_file}")
    except Exception as e:
        print(f"✗ Error saving summary results: {e}")


def finalize_results(
    temp_dir: Path, final_dir: Path, config: Dict[str, Any], is_sequential: bool = False
) -> None:
    """
    Handle moving results from temp to final location and generate final outputs.

    Sequential mode: All data is already prepared in temp_dir, just move and process.

    Args:
        temp_dir: Temporary directory containing results
        final_dir: Final directory for results
        config: Configuration dictionary
        is_sequential: Whether this is sequential mode (affects cleanup)
    """
    print("=" * 50)
    print("FINALIZING SEQUENTIAL RESULTS")
    print("=" * 50)

    # Step 1: Move all prepared data to final location
    move_temp_to_final(temp_dir, final_dir)

    # Step 2: Load results for processing
    summary_file = final_dir / "results" / "summary.json"
    if not summary_file.exists():
        raise FileNotFoundError(f"Results summary not found: {summary_file}")

    with open(summary_file, "r") as f:
        results = json.load(f)

    # Step 3: Generate all final outputs using common logic
    generate_final_outputs(final_dir, results, config)

    print(f"✓ Sequential finalization completed. Results in {final_dir}")


def run_steering_evaluation(
    topics_to_evaluate: List[int],
    config: Dict,
    run_id: str,
    job_id: Optional[int] = None,
    num_jobs: int = 1,
) -> Dict:
    """
    Main unified evaluation function that works for both sequential and parallel modes.

    Args:
        topics_to_evaluate: List of topic IDs to evaluate
        config: Configuration dictionary
        run_id: Unique run identifier
        job_id: Job ID for parallel execution (None for sequential)
        num_jobs: Total number of jobs (for parallel execution)

    Returns:
        Dictionary of evaluation results
    """
    print(f"Starting steering evaluation for {len(topics_to_evaluate)} topics")
    print(f"Mode: {'Parallel' if job_id is not None else 'Sequential'}")
    if job_id is not None:
        print(f"Job {job_id + 1}/{num_jobs}")

    # 1. Setup directories
    temp_dir, final_dir = get_output_directories(config, run_id, job_id)

    # 2. Check for resume capability (sequential mode only)
    partial_results = None
    if job_id is None:  # Sequential mode
        partial_results = resume_from_checkpoint(temp_dir)
        if partial_results:
            topics_to_evaluate = get_remaining_topics(topics_to_evaluate, partial_results)
            if not topics_to_evaluate:
                print("✓ All topics already completed!")
                return partial_results

    # 3. Setup working directory structure
    run_dir = setup_results_directory(temp_dir, run_id, config)
    print(f"Working directory: {run_dir}")

    # 4. Load topic data and descriptions
    model_path = Path(__file__).resolve().parent.parent.parent.parent / "saved_models"
    topic_descriptions = load_topic_descriptions_from_file(
        model_path / config["model_folder"] / "vocabulary.json"
    )

    # Load topics data for all topics to evaluate
    topics_data = {}
    for topic_id in topics_to_evaluate:
        topic_data = load_topics_data(
            topic_id,
            model_path=str(model_path),
            model_name=config["model_folder"],
            model_class_name=config["model_class"],
            k=config["top_features_per_topic"],
        )
        topics_data.update(topic_data)

    # 5. Compute and save log probability data if requested
    if config["log_prob_graphs"]:
        print("=" * 50)
        print("COMPUTING LOG PROBABILITY DATA")
        print("=" * 50)

        # Set up paths for document retrieval
        topic_matrix_path = model_path / config["model_folder"] / "doc_topics.txt"
        doc_indices_path = model_path / config["model_folder"] / "corpus_indices.txt"
        topic_keys_path = model_path / config["model_folder"] / "feature_ids.txt"
        remapping_path = Path(config["raw_data_base_path"]) / "wiki" / "train.filenames.txt"

        # Compute and save log prob data for each topic
        for topic_id in topics_to_evaluate:
            print(f"Computing log probability data for topic {topic_id}...")

            # Get topic-specific documents
            try:
                topic_documents = get_top_documents_for_topic(
                    topic_id=topic_id,
                    model_path=str(model_path),
                    model_name=config["model_folder"],
                    model_class_name=config["model_class"],
                    topic_matrix_path=topic_matrix_path,
                    doc_indices_path=doc_indices_path,
                    topic_keys_path=topic_keys_path,
                    remapping_path=remapping_path,
                    corpus_config=config,
                    k=config["documents_per_topic_logprob"],
                    char_limit=config["document_char_limit"],
                )
                print(f"✓ Retrieved {len(topic_documents)} documents for topic {topic_id}")
            except Exception as e:
                print(f"✗ Error getting documents for topic {topic_id}: {e}")
                continue

            if topic_documents:
                try:
                    # Get topic summary and feature descriptions
                    topic_summaries = get_topic_summaries_batch(
                        [topic_id], topic_descriptions, topics_data
                    )
                    topic_summary = topic_summaries.get(topic_id, f"Topic {topic_id}")

                    feature_descriptions = []
                    for feature_id in topics_data[topic_id]["ids"]:
                        feature_descriptions.append(
                            topic_descriptions.get(feature_id.item(), f"Feature {feature_id}")
                        )

                    # Compute and save log probability data (no plotting)
                    success = compute_and_save_log_prob_data(
                        topic_id=topic_id,
                        topics_data=topics_data,
                        documents=topic_documents,
                        config=config,
                        output_dir=run_dir,
                        include_intermediate_vectors=config["intermediate_vectors"],
                        feature_descriptions=feature_descriptions,
                        topic_summary=topic_summary,
                    )

                    if success:
                        print(
                            f"✓ Successfully computed and saved log prob data for topic {topic_id}"
                        )
                    else:
                        print(f"✗ Failed to compute log prob data for topic {topic_id}")

                except Exception as e:
                    print(f"✗ Error computing log prob data for topic {topic_id}: {e}")
                    import traceback

                    traceback.print_exc()

    # 6. Run the main evaluation
    print("Starting steering quality evaluation...")
    try:
        results = evaluate_steering_quality(
            topics_to_evaluate=topics_to_evaluate,
            topics_data=topics_data,
            magnitudes=config["magnitudes"],
            num_trials_per_topic=config["trials"],
            prompt_template=config["prompt_template"],
            max_workers=config["max_workers"],
            model_config=config,
            topic_descriptions=topic_descriptions,
            save_generations=config["save_generations"],
            generations_output_dir=run_dir / "generations",
            all_at_once=not config["pairwise"],
        )
        print("✓ Steering quality evaluation completed successfully")
    except Exception as e:
        print(f"✗ Error during steering quality evaluation: {e}")
        import traceback

        traceback.print_exc()
        raise

    # 7. Merge with partial results if resuming
    if partial_results:
        # Merge new results with partial results
        for topic_id, result in results.items():
            if topic_id != "overall":
                partial_results[str(topic_id)] = result

        # Recalculate overall results
        topic_results = {k: v for k, v in partial_results.items() if k != "overall"}
        total_wins = sum(result["wins"] for result in topic_results.values())
        total_evaluations = sum(result["total"] for result in topic_results.values())
        overall_win_percentage = total_wins / total_evaluations if total_evaluations > 0 else 0
        overall_std_error = (
            (overall_win_percentage * (1 - overall_win_percentage) / total_evaluations) ** 0.5
            if total_evaluations > 0
            else 0
        )

        partial_results["overall"] = {
            "win_percentage": overall_win_percentage,
            "std_error": overall_std_error,
            "wins": total_wins,
            "total": total_evaluations,
        }

        results = partial_results

    # 8. Save results to temp directory
    save_results_to_temp(results, temp_dir, config)

    # 9. Handle finalization based on mode
    if job_id is None:  # Sequential mode
        finalize_results(temp_dir, final_dir, config, is_sequential=True)
        print(f"✓ Sequential evaluation completed. Results in {final_dir}")
    else:  # Parallel mode
        print(f"✓ Parallel job {job_id} completed. Results in {temp_dir}")
        print("Waiting for aggregation job to finalize results...")

    return results
