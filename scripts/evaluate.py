"""
This module evaluates a list of topic models that extend `TopicModelABC`.
"""

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
from configs.eval_config import corpus_config, eval_config, metrics_configs, model_configs
from utils import (
    display_alignment_metrics,
    get_coherence_npmi_inputs,
    merge_results_with_topic_judge_df,
)

from mechanistic_topic_models.config import MODELS_PATH
from mechanistic_topic_models.dataset import CorpusDataset
from mechanistic_topic_models.eval import (
    compute_npmi_coherence,
    compute_repeat_topics,
    compute_topic_diversity,
    compute_topical_alignment_metrics,
    get_coherence_ratings,
    get_intrusion_alternate_results,
    get_intrusion_results,
    get_topic_judge_results,
)
from mechanistic_topic_models.features.labels import Labels
from mechanistic_topic_models.topic_models import BERTopicModel, MBERTopicModel
from mechanistic_topic_models.topic_models.topic_model_abc import TopicModelABC
from mechanistic_topic_models.utilities import (
    MetricType,
    get_best_device,
    is_mechanistic_topic_model,
)


def evaluate_models(
    corpus_dataset: CorpusDataset,
    all_ground_truth_labels: Dict[str, list[int]],
    metrics_configs: list[Dict[str, Any]],
    model_configs: list[Dict[str, Any]],
    display_topics: bool = True,
) -> pd.DataFrame:
    """Evaluates models on the given dataset and displays the metrics and topics.

    This function trains the models defined in `model_configs`, evaluates their clustering
    performance against the ground truth labels (possibly multiple per dataset), and displays the topics.

    Args:
        corpus_dataset (CorpusDataset): The corpus dataset.
        all_ground_truth_labels (Dict[str, list[int]]): A dictionary of ground truth labels for the documents. Can be multiple per dataset (e.g., for multiple levels of granularity).
        metrics_configs (list[Dict[str, Any]]): The metrics configurations.
        model_configs (list[Dict[str, Any]]): The saved model configurations.
        display_topics (bool): Whether to display the topics. Default is True.

    Returns:
        pd.DataFrame: A DataFrame containing the evaluation results for each model.
    """
    saved_models = load_saved_models(model_configs)
    all_results = []
    using_mtm_filter = False
    # Rearrange metrics_configs as a dict with the MetricType as key.
    metrics_configs = {
        cf["metric"]: {k: v for k, v in cf.items() if k != "metric"} for cf in metrics_configs
    }
    print("\n" + ("=" * 25))
    print("Running evaluations...")
    print("=" * 25)

    for i, (model_config, model) in enumerate(zip(model_configs, saved_models)):
        if is_mechanistic_topic_model(model) and "filter_top_indices" in model_config:
            if (
                model_config["model_tag"] == "mallet_mechanistic"
                or model_config["model_tag"] == "saetm_bernoulli"
            ):
                using_mtm_filter = True
            model_results_tag = model_config["model_tag"] + "_filter"
            model.set_intrusion_top_indices_to_filter(
                **model_config["filter_top_indices"],
            )
        else:
            model_results_tag = model_config["model_tag"]

        model_results = {
            "model_tag": model_results_tag,
            "run_name": model_config["run_name"],
            "model_name": model.__class__.__name__,
        }
        print(f"\n[{i+1}/{len(saved_models)}] Evaluating model: {model_results_tag}")

        for label_identifier, ground_truth_labels in all_ground_truth_labels.items():
            if MetricType.ALIGNMENT in metrics_configs.keys():
                print(f"Label identifier: {label_identifier}")
                metrics = compute_topical_alignment_metrics(
                    model,
                    ground_truth_labels,
                    **metrics_configs[MetricType.ALIGNMENT],
                )
                display_alignment_metrics(metrics)

                identifier_name = "" if label_identifier is None else f"_{label_identifier}"

                for metric_name, (metric_value_mean, metric_value_std) in metrics.items():
                    model_results[f"{metric_name}{identifier_name}"] = metric_value_mean
                    model_results[f"{metric_name}{identifier_name}_std"] = metric_value_std

        if MetricType.DIVERSITY in metrics_configs.keys():
            top_k = metrics_configs[MetricType.DIVERSITY].get("top_k", 25)
            print()
            if not isinstance(top_k, list):
                top_k = [top_k]

            for k in top_k:
                topic_diversity = compute_topic_diversity(model, top_k=k)
                print(f"Topic diversity (k={k}): {topic_diversity:.2f}")
                model_results[f"topic_diversity_{k}"] = topic_diversity

        if MetricType.COHERENCE_NPMI in metrics_configs.keys():
            top_k = metrics_configs[MetricType.COHERENCE_NPMI].get("top_k", 10)
            topic_word_distributions, counts_matrix, top_word_indices = (
                get_coherence_npmi_inputs(
                    model, top_k, corpus_config, metrics_configs[MetricType.COHERENCE_NPMI]
                )
            )

            npmi_coherence = compute_npmi_coherence(
                topic_word_distributions,
                counts_matrix,
                top_k=top_k,
                top_word_indices=top_word_indices,
            )
            print(f"NPMI coherence (k={top_k}): {npmi_coherence:.2f}")
            model_results[f"npmi_coherence_{top_k}"] = npmi_coherence

        if MetricType.REPEAT_TOPICS in metrics_configs.keys():
            top_k = metrics_configs[MetricType.REPEAT_TOPICS].get("top_k", 10)

            if isinstance(model, BERTopicModel) or isinstance(model, MBERTopicModel):
                topic_descriptions = model.get_topic_descriptions(top_k=top_k)
            else:
                topic_descriptions = None

            print()
            repeat_topics_results = compute_repeat_topics(
                model.predict_topic_vocab_distributions().cpu().numpy(),
                topic_descriptions=topic_descriptions,
                **metrics_configs[MetricType.REPEAT_TOPICS],
            )
            repeat_topic_groups = repeat_topics_results["groups"]
            num_non_unique_topics = repeat_topics_results["num_non_unique_topics"]
            print(f"Num. non-unique topics: {num_non_unique_topics}/{model.num_topics}")
            print(f"Num. repeat topics groups: {len(repeat_topic_groups)}")
            model_results["repeat_topics_groups"] = repeat_topic_groups
            model_results["num_non_unique_topics"] = num_non_unique_topics

        if MetricType.INTRUSION_ALTERNATE in metrics_configs.keys():
            top_k = metrics_configs[MetricType.INTRUSION_ALTERNATE].get("top_k", 10)
            print()
            intrusion_results = get_intrusion_alternate_results(
                model,
                **metrics_configs[MetricType.INTRUSION_ALTERNATE],
            )
            model_results["intrusion_alt_ids"] = intrusion_results

        if MetricType.COHERENCE_RATING in metrics_configs.keys():
            top_k = metrics_configs[MetricType.COHERENCE_RATING].get("top_k", 10)
            print()
            coherence_ratings = get_coherence_ratings(
                model,
                **metrics_configs[MetricType.COHERENCE_RATING],
            )
            mean_coherence_rating = np.mean(coherence_ratings)
            model_results["coherence_ratings"] = coherence_ratings
            model_results["coherence_ratings_mean"] = mean_coherence_rating

            print(f"Mean coherence rating (k={top_k}): {mean_coherence_rating:.2f}")

        if MetricType.INTRUSION in metrics_configs.keys():
            top_k = metrics_configs[MetricType.INTRUSION].get("top_k", 10)
            print()
            intrusion_results = get_intrusion_results(
                model,
                **metrics_configs[MetricType.INTRUSION],
            )
            intrusion_results_all = [
                intrusion_results.get(i, -1) for i in range(model.num_topics)
            ]
            mean_intrusion_score = np.mean(np.array(list(intrusion_results.values())))
            model_results["intrusion_scores"] = intrusion_results_all
            model_results["intrusion_scores_mean"] = mean_intrusion_score

            print(f"Mean intrusion score (k={top_k}): {mean_intrusion_score:.2f}")

        if display_topics:
            print("Displaying topics...")
            model.display_topics()

        all_results.append(model_results)

    results_df = pd.DataFrame(all_results)

    if MetricType.TOPIC_JUDGE in metrics_configs.keys():
        models_dict = {
            model_config["model_tag"]: model
            for model_config, model in zip(model_configs, saved_models)
        }

        topic_judge_config = metrics_configs[MetricType.TOPIC_JUDGE]
        topic_judge_df = get_topic_judge_results(
            corpus_dataset,
            models_dict,
            **topic_judge_config,
        )
        print(topic_judge_df)
        print(f"Winning model: {topic_judge_df.iloc[0]['model_name']}")

        if using_mtm_filter:
            topic_judge_df["model_name"] = topic_judge_df["model_name"].replace(
                "mallet_mechanistic", "mallet_mechanistic_filter"
            )
            topic_judge_df["model_name"] = topic_judge_df["model_name"].replace(
                "saetm_bernoulli", "saetm_bernoulli_filter"
            )

        results_df = merge_results_with_topic_judge_df(results_df, topic_judge_df)

    return results_df


def load_saved_models(model_configs: list[Dict[str, Any]]) -> list[TopicModelABC]:
    """Loads the saved models from the given model configurations.

    Args:
        model_configs (list[Dict[str, Any]]): The saved model configurations.

    Returns:
        list[TopicModelABC]: A list of the saved models.
    """
    saved_models = []

    for model_config in model_configs:
        checkpoint_dir = MODELS_PATH / model_config["model_tag"]
        model = model_config["model"].load_checkpointed_model(
            checkpoint_dir, model_config["run_name"], get_best_device()
        )
        saved_models.append(model)

    return saved_models


def run_evaluation_with_configs(
    corpus_config: Dict[str, Any],
    eval_config: Dict[str, Any],
    metrics_configs: list[Dict[str, Any]],
    model_configs: list[Dict[str, Any]],
) -> None:
    """Runs evaluation with the given corpus and model evaluation configurations.

    Args:
        corpus_config (Dict[str, Any]): The corpus configurations.
        eval_config (Dict[str, Any]): The evaluation configuration.
        metrics_configs (list[Dict[str, Any]]): The metrics configurations.
        model_configs (list[Dict[str, Any]]): The saved model configurations.

    Returns:
        None
    """
    corpus_path = (
        Path(corpus_config["corpus_base_path"])
        / corpus_config["data_source"].name.lower()
        / "train"
    )

    if corpus_config["corpus_subset_size"] is not None:
        corpus_path = corpus_path / f"subset_{corpus_config['corpus_subset_size']}"
    else:
        corpus_path = corpus_path / "all"

    if not corpus_path.exists():
        raise ValueError(
            f"Corpus path {corpus_path} does not exist. It should match the corpus prepared in training."
        )

    print(f"Data source: {corpus_config['data_source'].name.lower()}")
    corpus_dataset = CorpusDataset(corpus_path)

    if corpus_config["soup_nuts_base_dir"] is not None:
        soup_nuts_dir = (
            Path(corpus_config["soup_nuts_base_dir"])
            / corpus_config["data_source"].name.lower()
        )
        with open(soup_nuts_dir / "train.metadata.jsonl") as f:
            soup_nuts_filenames = [json.loads(line)["id"] for line in f]

        corpus_dataset.set_remap_index(soup_nuts_filenames)

    all_ground_truth_labels = {}

    for label_identifier in corpus_config["label_identifiers"]:
        labels = Labels(label_identifier)
        dataset_with_labels = corpus_dataset.with_feature("labels", labels)
        dataset_with_labels.precompute_features()
        all_ground_truth_labels[label_identifier] = labels.get_all()

    print(f"Running evaluation for {len(model_configs)} models...")

    results_df = evaluate_models(
        corpus_dataset=corpus_dataset,
        all_ground_truth_labels=all_ground_truth_labels,
        metrics_configs=metrics_configs,
        model_configs=model_configs,
        display_topics=eval_config["display_topics"],
    )

    if "results_save_filename" in eval_config and eval_config["results_save_filename"]:
        results_save_filename = Path(eval_config["results_save_filename"])
        results_save_filename.parent.mkdir(parents=True, exist_ok=True)
        results_df.to_csv(results_save_filename, index=False)

        print(f"\nResults saved to {results_save_filename}")


if __name__ == "__main__":
    run_evaluation_with_configs(corpus_config, eval_config, metrics_configs, model_configs)
