"""
Sequential steering evaluation script.

This script runs steering evaluation sequentially on a single machine,
using the unified workflow for maximum code sharing with the parallel version.
"""

import argparse
import sys
from pathlib import Path

# Add the project root to the path
sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.configs.steering_config import STEERING_CONFIG
from src.mechanistic_topic_models.steering_utils.config_utils import create_clean_config
from src.mechanistic_topic_models.steering_utils.io_utils import generate_run_id
from src.mechanistic_topic_models.steering_utils.topic_utils import get_all_topic_ids
from src.mechanistic_topic_models.steering_utils.workflow import run_steering_evaluation


def main():
    """
    Main function to run sequential steering evaluation.
    """
    parser = argparse.ArgumentParser(description="Run sequential steering vector evaluation")
    parser.add_argument(
        "--topics",
        type=int,
        nargs="+",
        default=None,
        help="Topic IDs to evaluate (if not specified, all topics will be evaluated)",
    )
    parser.add_argument(
        "--magnitudes",
        type=int,
        nargs="+",
        default=STEERING_CONFIG["default_magnitudes"],
        help="Steering magnitudes to test",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=STEERING_CONFIG["default_trials"],
        help="Number of trials per topic",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=STEERING_CONFIG["default_max_workers"],
        help="Maximum number of parallel workers for evaluation",
    )
    parser.add_argument(
        "--results-folder",
        type=str,
        default=STEERING_CONFIG["default_results_folder"],
        help="Root directory to save all results",
    )
    parser.add_argument(
        "--temp-results-folder",
        type=str,
        default=STEERING_CONFIG["default_temp_results_folder"],
        help="Temporary folder for intermediate results",
    )
    parser.add_argument(
        "--save-generations",
        action="store_true",
        default=STEERING_CONFIG["default_save_generations"],
        help="Save generated texts and prompts to files",
    )
    parser.add_argument(
        "--pairwise",
        action="store_true",
        default=STEERING_CONFIG["default_pairwise"],
        help="Use pairwise comparison instead of all-at-once",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Custom run ID (if not provided, a timestamp-based ID will be generated)",
    )
    parser.add_argument(
        "--resume", action="store_true", help="Resume from checkpoint if available"
    )

    # Arguments for log probability graphs
    parser.add_argument(
        "--log-prob-graphs",
        action="store_true",
        default=STEERING_CONFIG["default_log_prob_graphs"],
        help="Generate log probability graphs",
    )
    parser.add_argument(
        "--intermediate-vectors",
        action="store_true",
        default=STEERING_CONFIG["default_intermediate_vectors"],
        help="Include intermediate vectors in log probability graphs",
    )
    parser.add_argument(
        "--documents",
        type=str,
        default=STEERING_CONFIG["default_documents"],
        help="Path to documents file for log probability evaluation",
    )
    parser.add_argument(
        "--ablate-individual-features",
        action="store_true",
        help="Ablate individual features instead of using single direction",
    )
    parser.add_argument(
        "--uniform-steering-vector",
        action="store_true",
        help="Use uniform steering vectors instead of topic model proportions",
    )

    # Perplexity analysis arguments
    parser.add_argument(
        "--run-perplexity-analysis",
        action="store_true",
        default=STEERING_CONFIG["default_run_perplexity_analysis"],
        help="Run perplexity analysis automatically",
    )
    parser.add_argument(
        "--perplexity-batch-size",
        type=int,
        default=STEERING_CONFIG["default_perplexity_batch_size"],
        help="Batch size for perplexity calculation",
    )
    parser.add_argument(
        "--logprob-magnitudes",
        type=int,
        nargs="+",
        default=STEERING_CONFIG["default_logprob_magnitudes"],
        help="Log probability magnitudes to test",
    )

    # Model selection arguments
    parser.add_argument(
        "--model-name",
        type=str,
        default=STEERING_CONFIG["default_model_folder"],
        help="Name of the model folder in saved_models/",
    )
    parser.add_argument(
        "--model-class",
        type=str,
        default=STEERING_CONFIG["default_model_class"],
        help="Name of the topic model class (e.g., 'MalletLDABagOfFeaturesModel')",
    )

    args = parser.parse_args()

    # Create clean configuration
    config = create_clean_config(STEERING_CONFIG, args)

    # Generate run ID
    run_id = args.run_id if args.run_id else generate_run_id("sequential_steering")

    print("=" * 60)
    print("SEQUENTIAL STEERING EVALUATION")
    print("=" * 60)
    print(f"Run ID: {run_id}")
    print(f"Resume mode: {'Enabled' if args.resume else 'Disabled'}")

    # Determine which topics to evaluate
    model_path = Path(__file__).resolve().parent.parent / "saved_models"
    if args.topics is None:
        # If no topics specified, evaluate all topics
        all_topics = get_all_topic_ids(
            str(model_path), config["model_folder"], config["model_class"]
        )
        print(f"Found {len(all_topics)} topics in total")
        topics_to_evaluate = all_topics
        print(f"Evaluating all {len(topics_to_evaluate)} topics")
    else:
        # Otherwise, evaluate only the specified topics
        topics_to_evaluate = args.topics
        print(f"Evaluating {len(topics_to_evaluate)} specified topics: {topics_to_evaluate}")

    # If no topics to evaluate, exit
    if not topics_to_evaluate:
        print("No topics to evaluate. Exiting.")
        return

    print("Configuration:")
    print(f"  Magnitudes: {config['magnitudes']}")
    print(f"  Trials per topic: {config['trials']}")
    print(f"  Max workers: {config['max_workers']}")
    print(f"  Log prob graphs: {config['log_prob_graphs']}")
    print(f"  Intermediate vectors: {config['intermediate_vectors']}")
    print(f"  Save generations: {config['save_generations']}")
    print(f"  Pairwise evaluation: {config['pairwise']}")
    print()

    # Run the unified evaluation workflow
    try:
        results = run_steering_evaluation(
            topics_to_evaluate=topics_to_evaluate,
            config=config,
            run_id=run_id,
            job_id=None,  # Sequential mode
            num_jobs=1,
        )

        print("=" * 60)
        print("SEQUENTIAL EVALUATION COMPLETED SUCCESSFULLY")
        print("=" * 60)
        print(f"Evaluated {len([k for k in results.keys() if k != 'overall'])} topics")
        if "overall" in results:
            overall = results["overall"]
            print(
                f"Overall results: {overall['wins']}/{overall['total']} wins ({overall['win_percentage']:.1%} ± {overall['std_error']:.1%})"
            )

        final_dir = Path(config["results_folder"]) / config["model_folder"] / run_id
        print(f"Final results available in: {final_dir}")

    except Exception as e:
        print(f"✗ Error during sequential evaluation: {e}")
        import traceback

        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
