"""
Utility modules for steering evaluation.

This package contains utility functions for steering evaluation, including:
- Evaluation functions
- Text generation functions
- Visualization functions
- I/O utilities
- Topic utilities
- Unified workflow functions
"""

# Import key functions and classes for easy access
from .evaluation import evaluate_steering_quality
from .generation import compute_and_save_log_prob_data
from .io_utils import (
    aggregate_results,
    distribute_topics,
    generate_log_prob_graphs_from_data,
    generate_run_id,
    save_log_prob_data,
    setup_results_directory,
)
from .topic_utils import get_all_topic_ids, get_top_documents_for_topic, load_topics_data
from .visualization import (
    organize_results_by_magnitude,
    organize_results_by_topic,
    plot_results,
    print_results,
)
from .workflow import (
    cleanup_temp_directory,
    get_output_directories,
    move_temp_to_final,
    run_steering_evaluation,
)

__all__ = [
    # Unified workflow
    "run_steering_evaluation",
    "get_output_directories",
    "move_temp_to_final",
    "cleanup_temp_directory",
    # Core evaluation
    "evaluate_steering_quality",
    # Generation and analysis
    "compute_and_save_log_prob_data",
    "save_log_prob_data",
    "generate_log_prob_graphs_from_data",
    # I/O utilities
    "setup_results_directory",
    "generate_run_id",
    "distribute_topics",
    "aggregate_results",
    # Topic utilities
    "get_all_topic_ids",
    "load_topics_data",
    "get_top_documents_for_topic",
    # Visualization
    "print_results",
    "plot_results",
    "organize_results_by_magnitude",
    "organize_results_by_topic",
]
