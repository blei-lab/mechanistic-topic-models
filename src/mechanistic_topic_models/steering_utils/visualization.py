"""
Visualization utilities for steering evaluation.

This module contains functions for visualizing and organizing evaluation results.
"""

import json

import matplotlib.pyplot as plt
import numpy as np


def print_results(results):
    """
    Print the evaluation results in a readable format.

    Args:
        results: Dictionary of evaluation results
    """
    print("\n===== STEERING EVALUATION RESULTS =====\n")

    # Print overall results
    overall = results.get("overall", {})
    print(
        f"OVERALL: {overall.get('wins', 0)}/{overall.get('total', 0)} wins "
        + f"({overall.get('win_percentage', 0):.2f} ± {overall.get('std_error', 0):.2f})"
    )

    print("\nRESULTS BY TOPIC:")
    for topic_id, result in results.items():
        if topic_id == "overall":
            continue
        print(
            f"Topic {topic_id}: {result['wins']}/{result['total']} wins "
            + f"({result['win_percentage']:.2f} ± {result['std_error']:.2f})"
        )

    # Print results by magnitude if available
    if any(
        "detailed_results" in result
        for result in results.values()
        if isinstance(topic_id, int)
    ):
        print("\nRESULTS BY MAGNITUDE:")
        magnitude_results = {}

        for topic_id, result in results.items():
            if topic_id == "overall" or "detailed_results" not in result:
                continue

            for detail in result["detailed_results"]:
                magnitude = detail.get("magnitude")
                if magnitude not in magnitude_results:
                    magnitude_results[magnitude] = {"wins": 0, "total": 0}

                if detail.get("steered_won", False):
                    magnitude_results[magnitude]["wins"] += 1
                magnitude_results[magnitude]["total"] += 1

        for magnitude, result in sorted(magnitude_results.items()):
            win_percentage = result["wins"] / result["total"] if result["total"] > 0 else 0
            std_error = (
                np.sqrt((win_percentage * (1 - win_percentage)) / result["total"])
                if result["total"] > 0
                else 0
            )
            print(
                f"Magnitude {magnitude}: {result['wins']}/{result['total']} wins "
                + f"({win_percentage:.2f} ± {std_error:.2f})"
            )


def plot_results(results, run_dir):
    """
    Plot the evaluation results.

    Args:
        results: Dictionary of evaluation results
        run_dir: Path to the run directory
    """
    plots_dir = run_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    # Plot results by topic
    plt.figure(figsize=(12, 6))

    topics = [topic_id for topic_id in results.keys() if topic_id != "overall"]
    win_percentages = [results[topic_id]["win_percentage"] for topic_id in topics]
    std_errors = [results[topic_id]["std_error"] for topic_id in topics]

    plt.bar(range(len(topics)), win_percentages, yerr=std_errors, capsize=5)
    plt.axhline(y=0.5, color="r", linestyle="--", label="Random Chance")
    plt.axhline(
        y=results["overall"]["win_percentage"],
        color="g",
        linestyle="-",
        label=f'Overall: {results["overall"]["win_percentage"]:.2f} ± {results["overall"]["std_error"]:.2f}',
    )

    plt.xlabel("Topic ID")
    plt.ylabel("Win Percentage")
    plt.title("Steering Vector Effectiveness by Topic")
    plt.xticks(range(len(topics)), topics)
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "by_topic.png")

    # Plot results by magnitude if available
    if any("detailed_results" in result for result in results.values()):
        magnitude_results = {}

        for topic_id, result in results.items():
            if topic_id == "overall" or "detailed_results" not in result:
                continue

            for detail in result["detailed_results"]:
                # Use selected_magnitude instead of magnitude
                magnitude = detail.get("selected_magnitude")

                # Handle None case
                if magnitude is None:
                    if not detail.get("steered_won", False):
                        magnitude = "control"
                    else:
                        magnitude = "unknown"

                if magnitude not in magnitude_results:
                    magnitude_results[magnitude] = {"wins": 0, "total": 0}

                if detail.get("steered_won", False):
                    magnitude_results[magnitude]["wins"] += 1
                magnitude_results[magnitude]["total"] += 1

        # Calculate win percentages and error bars
        # Separate numeric and non-numeric magnitudes
        numeric_magnitudes = [
            m for m in magnitude_results.keys() if isinstance(m, (int, float))
        ]
        non_numeric_magnitudes = [
            m for m in magnitude_results.keys() if not isinstance(m, (int, float))
        ]

        # Sort numeric magnitudes
        sorted_magnitudes = sorted(numeric_magnitudes) + sorted(non_numeric_magnitudes)

        win_percentages = []
        std_errors = []

        for magnitude in sorted_magnitudes:
            result = magnitude_results[magnitude]
            win_percentage = result["wins"] / result["total"] if result["total"] > 0 else 0
            std_error = (
                np.sqrt((win_percentage * (1 - win_percentage)) / result["total"])
                if result["total"] > 0
                else 0
            )
            win_percentages.append(win_percentage)
            std_errors.append(std_error)

        # Plot by magnitude
        plt.figure(figsize=(12, 6))
        plt.bar(range(len(sorted_magnitudes)), win_percentages, yerr=std_errors, capsize=5)
        plt.axhline(y=0.5, color="r", linestyle="--", label="Random Chance")
        plt.xlabel("Steering Magnitude")
        plt.ylabel("Win Percentage")
        plt.title("Steering Vector Effectiveness by Magnitude")
        plt.xticks(range(len(sorted_magnitudes)), sorted_magnitudes)
        plt.legend()
        plt.tight_layout()
        plt.savefig(plots_dir / "by_magnitude.png")


def organize_results_by_magnitude(results, run_dir):
    """
    Organize results by magnitude for easier analysis.

    Args:
        results: Dictionary of evaluation results
        run_dir: Path to the run directory
    """
    magnitude_results = {}

    # Extract results by magnitude
    for topic_id, result in results.items():
        if topic_id == "overall" or "detailed_results" not in result:
            continue

        for detail in result["detailed_results"]:
            # Use selected_magnitude instead of magnitude
            magnitude = detail.get("selected_magnitude")

            # Handle None case - categorize as "control" when a non-steered text was selected
            if magnitude is None:
                if not detail.get("steered_won", False):
                    magnitude = "control"
                else:
                    # This shouldn't happen (steered won but no magnitude), but just in case
                    magnitude = "unknown"

            if magnitude not in magnitude_results:
                magnitude_results[magnitude] = {"wins": 0, "total": 0, "details": []}

            if detail.get("steered_won", False):
                magnitude_results[magnitude]["wins"] += 1
            magnitude_results[magnitude]["total"] += 1
            magnitude_results[magnitude]["details"].append({"topic_id": topic_id, **detail})

    # Save results by magnitude
    for magnitude, result in magnitude_results.items():
        magnitude_dir = run_dir / "results" / "by_magnitude" / f"magnitude_{magnitude}"
        magnitude_dir.mkdir(parents=True, exist_ok=True)

        with open(magnitude_dir / "summary.json", "w") as f:
            json.dump(result, f, indent=2)


def organize_results_by_topic(results, run_dir):
    """
    Organize results by topic for easier analysis.

    Args:
        results: Dictionary of evaluation results
        run_dir: Path to the run directory
    """
    # Process each topic's results
    for topic_id, result in results.items():
        if topic_id == "overall":
            continue

        # Create directory for this topic
        topic_dir = run_dir / "results" / "by_topic" / f"topic_{topic_id}"
        topic_dir.mkdir(parents=True, exist_ok=True)

        # Save summary for this topic
        with open(topic_dir / "summary.json", "w") as f:
            # Convert any non-serializable objects
            serializable_result = {
                "win_percentage": float(result["win_percentage"]),
                "std_error": float(result["std_error"]),
                "wins": int(result["wins"]),
                "total": int(result["total"]),
            }

            # Add detailed results if available
            if "detailed_results" in result:
                serializable_result["detailed_results"] = []
                for detail in result["detailed_results"]:
                    serializable_detail = {
                        k: v
                        for k, v in detail.items()
                        if k not in ["steered_texts", "control_texts", "prompt"]
                    }
                    serializable_result["detailed_results"].append(serializable_detail)

            json.dump(serializable_result, f, indent=2)

        # If detailed results are available, analyze by magnitude for this topic
        if "detailed_results" in result:
            magnitude_results = {}

            for detail in result["detailed_results"]:
                magnitude = detail.get("selected_magnitude")

                # Handle None case
                if magnitude is None:
                    if not detail.get("steered_won", False):
                        magnitude = "control"
                    else:
                        magnitude = "unknown"

                if magnitude not in magnitude_results:
                    magnitude_results[magnitude] = {"wins": 0, "total": 0, "details": []}

                if detail.get("steered_won", False):
                    magnitude_results[magnitude]["wins"] += 1
                magnitude_results[magnitude]["total"] += 1

                # Create a copy without large text fields
                detail_copy = {
                    k: v
                    for k, v in detail.items()
                    if k not in ["steered_texts", "control_texts", "prompt"]
                }
                magnitude_results[magnitude]["details"].append(detail_copy)

            # Save magnitude breakdown for this topic
            with open(topic_dir / "by_magnitude.json", "w") as f:
                json.dump(magnitude_results, f, indent=2)
