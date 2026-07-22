"""
Text generation utilities for steering evaluation.

This module contains functions for generating human-readable text files
from steering evaluation results.
"""

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Dict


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
    text = text.replace("\\n", "\n")  # Convert \n to actual newlines
    text = text.replace("\\t", "\t")  # Convert \t to actual tabs
    text = text.replace('\\"', '"')  # Convert \" to quotes
    text = text.replace("\\'", "'")  # Convert \' to apostrophes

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


def generate_all_generations_text_file(
    final_dir: Path, run_id: str, results: Dict = None
) -> None:
    """
    Generate a comprehensive, human-readable text file containing all generations.

    Args:
        final_dir: Final directory containing the results
        run_id: Run ID for the evaluation
        results: Optional results dictionary for additional metadata
    """
    try:
        print("Generating comprehensive text file with all generations...")

        generations_dir = final_dir / "generations"
        if not generations_dir.exists():
            print(f"Warning: Generations directory not found: {generations_dir}")
            return

        # Find all topic directories
        topic_dirs = list(generations_dir.glob("topic_*"))
        if not topic_dirs:
            print("Warning: No topic directories found in generations folder")
            return

        # Sort topic directories numerically
        topic_dirs.sort(key=lambda x: int(x.name.split("_")[1]))

        # Generate timestamp
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # Start building the text content
        text_lines = [
            "STEERING EVALUATION GENERATIONS SUMMARY",
            "=======================================",
            f"Run ID: {run_id}",
            f"Date: {timestamp}",
            f"Total Topics: {len(topic_dirs)}",
            "",
        ]

        # Add overall statistics if available
        if results and "overall" in results:
            overall = results["overall"]
            total_trials = sum(
                len(list(topic_dir.glob("trial_*.json"))) for topic_dir in topic_dirs
            )
            text_lines.extend(
                [
                    "OVERALL STATISTICS:",
                    "-------------------",
                    f"Total Trials: {total_trials}",
                    f"Overall Win Rate: {overall['win_percentage']*100:.1f}% ± {overall['std_error']*100:.1f}%",
                    f"Total Wins: {overall['wins']}",
                    f"Total Evaluations: {overall['total']}",
                    "",
                ]
            )

        # Process each topic
        for topic_dir in topic_dirs:
            topic_id = int(topic_dir.name.split("_")[1])

            # Find all trial files for this topic
            trial_files = list(topic_dir.glob("trial_*.json"))
            trial_files.sort(key=lambda x: int(x.stem.split("_")[1]))

            if not trial_files:
                continue

            # Add topic header
            text_lines.extend(["=" * 80, f"TOPIC {topic_id}", "=" * 80, ""])

            # Load first trial to get topic summary
            try:
                with open(trial_files[0], "r") as f:
                    first_trial_data = json.load(f)
                    topic_summary = first_trial_data.get("topic_summary", f"Topic {topic_id}")
                    text_lines.extend([f"Topic Summary: {topic_summary}", ""])
            except Exception as e:
                print(f"Warning: Could not load topic summary for topic {topic_id}: {e}")

            # Add topic-level statistics if available
            if results and str(topic_id) in results:
                topic_result = results[str(topic_id)]
                text_lines.extend(
                    [
                        "TOPIC PERFORMANCE:",
                        "------------------",
                        f"Win Rate: {topic_result['win_percentage']*100:.1f}% ± {topic_result['std_error']*100:.1f}%",
                        f"Wins: {topic_result['wins']}/{topic_result['total']}",
                        "",
                    ]
                )

            # Process each trial
            for trial_file in trial_files:
                trial_num = int(trial_file.stem.split("_")[1])

                try:
                    with open(trial_file, "r") as f:
                        trial_data = json.load(f)

                    # Add trial header
                    text_lines.extend(
                        [
                            f"TRIAL {trial_num}:",
                            "-" * 10,
                            f"Prompt: \"{trial_data.get('prompt', 'Unknown')}\"",
                            "",
                        ]
                    )

                    # Add steered texts
                    text_lines.extend(["STEERED TEXTS:", "==============", ""])

                    steered_texts = trial_data.get("steered_texts", {})
                    magnitudes = trial_data.get("magnitudes", [])

                    for magnitude in magnitudes:
                        magnitude_str = str(magnitude)
                        if magnitude_str in steered_texts:
                            text = steered_texts[magnitude_str]
                            cleaned_text = clean_and_format_text(text)
                            text_lines.extend([f"Magnitude {magnitude}:", cleaned_text, ""])

                    # Add control texts
                    text_lines.extend(["CONTROL TEXTS:", "==============", ""])

                    control_texts = trial_data.get("control_texts", {})
                    for i, (key, text) in enumerate(control_texts.items()):
                        cleaned_text = clean_and_format_text(text)
                        text_lines.extend([f"Control {i}:", cleaned_text, ""])

                    # Add evaluation result
                    evaluation_result = trial_data.get("evaluation_result", {})
                    if evaluation_result:
                        steered_won = evaluation_result.get("steered_won", False)
                        result_symbol = "✓" if steered_won else "✗"
                        result_text = "STEERED WON" if steered_won else "CONTROL WON"

                        text_lines.extend(
                            [
                                "EVALUATION RESULT:",
                                "==================",
                                f"{result_symbol} {result_text}",
                                "",
                            ]
                        )

                        # Add details if available
                        if "selected_magnitude" in evaluation_result:
                            text_lines.append(
                                f"Selected Magnitude: {evaluation_result['selected_magnitude']}"
                            )
                        if "selected_index" in evaluation_result:
                            text_lines.append(
                                f"Selected Text Index: {evaluation_result['selected_index']}"
                            )
                        if "explanation" in evaluation_result:
                            explanation = clean_and_format_text(
                                evaluation_result["explanation"]
                            )
                            text_lines.extend(["Explanation:", explanation])

                        text_lines.append("")

                    # Add separator between trials
                    text_lines.extend(["-" * 40, ""])

                except Exception as e:
                    print(f"Warning: Could not process trial file {trial_file}: {e}")
                    text_lines.extend([f"TRIAL {trial_num}: [ERROR LOADING DATA]", ""])

        # Write the text file
        output_file = final_dir / "results" / "all_generations.txt"
        output_file.parent.mkdir(parents=True, exist_ok=True)

        with open(output_file, "w", encoding="utf-8") as f:
            f.write("\n".join(text_lines))

        print(f"✓ Generated comprehensive generations text file: {output_file}")

    except Exception as e:
        print(f"✗ Error generating all generations text file: {e}")
        import traceback

        traceback.print_exc()
