import argparse
import json
import os
from pathlib import Path
from typing import Optional

import pandas as pd
from sweep_agent_config import (
    MODELS_PATH,
    corpus_config,
    model_configs,
)
from utils import display_alignment_metrics, get_coherence_npmi_inputs

import mechanistic_topic_models.topic_models as tm
from mechanistic_topic_models.dataset import CorpusDataset
from mechanistic_topic_models.eval import (
    compute_npmi_coherence,
    compute_repeat_topics,
    compute_topic_diversity,
    compute_topical_alignment_metrics,
    get_coherence_ratings,
    get_intrusion_results,
)
from mechanistic_topic_models.features.labels import Labels
from mechanistic_topic_models.utilities import (
    Corpus,
    build_activations_config,
    get_best_device,
)

SEED_LIST = [15, 533, 2422, 7026, 9361]
LLM_MODEL_NAME = "gpt-4.1-2025-04-14"


def write_to_csv(results: dict, filepath: Path):
    if not filepath.exists():
        columns = list(results.keys())
        pd.DataFrame(columns=columns).to_csv(filepath, index=False)
        print(f"Created new CSV file: {filepath}")

    existing_columns = pd.read_csv(filepath, nrows=0).columns.tolist()
    aligned_results = {col: results.get(col, None) for col in existing_columns}
    df = pd.DataFrame([aligned_results])
    df.to_csv(filepath, mode="a", header=False, index=False)


def evaluate_models_and_save(
    models_dict: dict[str, "TopicModelABC"],
    save_filepath: Path,
    corpus_dataset: CorpusDataset,
    soup_nuts_dir: Path,
    ground_truth_labels: Optional[list[int]],
    activations_config: dict[str, any],
    discrete_quantile: float,
    run_llm_evaluations: bool = False,
) -> pd.DataFrame:
    all_results = []

    print("\n" + ("=" * 25))
    print("Running evaluations...")
    print("=" * 25)

    for i, (run_name, model) in enumerate(models_dict.items()):
        print(f"\n[{i+1}/{len(models_dict)}] Evaluating model: {run_name}")

        results = {
            "run_name": run_name,
            "model_name": model.__class__.__name__,
            "seed": int(run_name.split("_")[-1][1:]),
        }

        # == 1. EVALUATION METRICS COMPUTED IN TRAINING ==
        topic_word_distributions = model.predict_topic_vocab_distributions().cpu()

        if ground_truth_labels is not None:
            alignment_metrics = compute_topical_alignment_metrics(
                model, ground_truth_labels, cluster_type="max_topic"
            )
            display_alignment_metrics(alignment_metrics)

        topic_word_distributions, counts_matrix, top_word_indices = get_coherence_npmi_inputs(
            model,
            10,
            corpus_dataset,
            soup_nuts_dir,
            activations_config,
            discrete_quantile,
        )
        npmi_coherence_10 = compute_npmi_coherence(
            topic_word_distributions,
            counts_matrix,
            top_k=10,
            top_word_indices=top_word_indices,
        )
        topic_diversity_10 = compute_topic_diversity(model, top_k=10)
        topic_diversity_25 = compute_topic_diversity(model, top_k=25)
        topic_quality = npmi_coherence_10 * topic_diversity_25

        if isinstance(model, tm.BERTopicModel) or isinstance(model, tm.MBERTopicModel):
            topic_descriptions = model.get_topic_descriptions(top_k=10)
            num_actual_topics = len(model.bertopic.get_topics())

            if num_actual_topics < model.num_topics:
                print(
                    f"Warning: The model found {num_actual_topics} topics, which is less than the requested {model.num_topics} topics. Setting topic quality to 0."
                )
                topic_quality = 0.0
        else:
            topic_descriptions = None

        print(f"NPMI coherence (k=10): {npmi_coherence_10:.2f}")
        print(f"Topic diversity (k=10): {topic_diversity_10:.2f}")
        print(f"Topic diversity (k=25): {topic_diversity_25:.2f}")
        print(f"Topic quality: {topic_quality:.2f}")

        repeat_topics_results = compute_repeat_topics(
            topic_word_distributions.numpy(), topic_descriptions=topic_descriptions
        )
        repeat_topic_groups = repeat_topics_results["groups"]
        num_non_unique_topics = repeat_topics_results["num_non_unique_topics"]

        print(f"Num. non-unique topics: {num_non_unique_topics}/{model.num_topics}")
        print(f"Repeat topics groups: {repeat_topic_groups}")

        # Update the evaluation metrics results dict
        results.update(
            {
                "run_name": run_name,
                "topic_diversity_10": topic_diversity_10,
                "topic_diversity_25": topic_diversity_25,
                "npmi_coherence_10": npmi_coherence_10,
                "topic_quality": topic_quality,
                "num_non_unique_topics": num_non_unique_topics,
                "num_repeat_topic_groups": len(repeat_topic_groups),
                "repeat_topic_groups": str(repeat_topic_groups),
            }
        )

        # If ground truth exists, update the results with each alignment metric
        if ground_truth_labels is not None:
            alignment_results = {
                f"{metric_name}": avg_value
                for metric_name, (avg_value, _) in alignment_metrics.items()
            }
            results.update(alignment_results)

        # == 2. LLM-AS-JUDGE EVALUATION METRICS ==
        if not run_llm_evaluations:
            write_to_csv(results, save_filepath)
            all_results.append(results)
            continue

        model.set_intrusion_top_indices_to_filter(
            top_k=12,
            llm_model_name=LLM_MODEL_NAME,
            num_jobs=30,
        )

        ratings = get_coherence_ratings(
            model,
            top_k=10,
            llm_model_name=LLM_MODEL_NAME,
            temperature=0.0,
            num_jobs=30,
        )
        avg_rating = sum(ratings) / len(ratings)
        print(f"Average coherence rating (k=10): {avg_rating:.2f}")

        if topic_quality > 0.0:
            intrusion_scores = get_intrusion_results(
                model,
                top_k=10,
                num_intrusion_examples=25,
                llm_model_name=LLM_MODEL_NAME,
                temperature=0.0,
                num_jobs=30,
            )
            all_intrusion_scores = list(intrusion_scores.values())
            avg_intrusion_score = sum(all_intrusion_scores) / len(all_intrusion_scores)
        else:
            intrusion_scores = {}
            avg_intrusion_score = 0.0

        print(f"Average intrusion score (k=10): {avg_intrusion_score:.2f}")

        results.update(
            {
                "coherence_ratings": ratings,
                "intrusion_scores": intrusion_scores,
                "avg_coherence_rating": avg_rating,
                "avg_intrusion_score": avg_intrusion_score,
            }
        )

        # == 3. Write the results to the CSV ==
        write_to_csv(results, save_filepath)
        all_results.append(results)

    return pd.DataFrame(all_results)


if __name__ == "__main__":
    model_tags = [config["model_tag"] for config in model_configs]
    data_sources = ["news20", "wiki", "bills", "goemotions", "poemsum"]
    data_source_to_label_identifiers = {
        "news20": None,
        "bills": "subtopic",
        "wiki": "subcategory",
        "goemotions": "emotions",
    }

    parser = argparse.ArgumentParser(
        description="Evaluate all trained models using all seeds from the best hparams file."
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        required=True,
        help="Directory path to load the best hparams JSON file.",
    )
    parser.add_argument(
        "--data_source",
        type=str,
        required=True,
        choices=data_sources,
        help="Name of the data source",
    )
    parser.add_argument(
        "--num_topics",
        type=int,
        default=100,
        help="Number of topics to use",
    )
    parser.add_argument(
        "--run_llm_evaluations",
        action="store_true",
        help="Whether to run LLM-as-judge evaluations.",
    )
    parser.add_argument(
        "--append_to_existing",
        action="store_true",
        help="Whether to append to an existing results CSV file.",
    )
    parser.add_argument(
        "--model_tags", nargs="+", default=None, help="Optional list of model tags to run"
    )
    args = parser.parse_args()

    print(
        f"Running: {args.data_source} {args.num_topics}t | llm-as-judge: {'yes' if args.run_llm_evaluations else 'no'} | append: {'yes' if args.append_to_existing else 'no'}"
    )

    results_filepath = Path(args.results_dir) / f"{args.data_source}_{args.num_topics}t.json"
    save_filepath = (
        results_filepath.parent.parent / f"{args.data_source}_{args.num_topics}t.csv"
    )

    if save_filepath.exists():
        if args.append_to_existing:
            results_df = pd.read_csv(save_filepath)
            existing_run_names = set(results_df["run_name"]) if not results_df.empty else set()
            print(f"Skipping {len(existing_run_names)} existing runs from {save_filepath}")
        else:
            print(f"Results file {save_filepath} already exists. Exiting.")
            exit(0)

    with open(results_filepath) as f:
        all_best_hparams = json.load(f)

    # 1. Create and load everything needed for evaluation
    data_source = Corpus[args.data_source.upper()]
    entity_name = os.environ.get("WANDB_ENTITY", None)

    corpus_split_path = corpus_config["corpus_base_path"] / args.data_source / "train" / "all"
    corpus_splits = {
        "train": CorpusDataset(corpus_split_path),
    }
    soup_nuts_dir = corpus_config["soup_nuts_base_dir"] / args.data_source

    with open(soup_nuts_dir / "train.metadata.jsonl") as f:
        soup_nuts_filenames = [json.loads(line)["id"] for line in f]

    corpus_splits["train"].set_remap_index(soup_nuts_filenames)

    if args.data_source in data_source_to_label_identifiers:
        labels = Labels(data_source_to_label_identifiers[args.data_source])
        dataset_with_labels = corpus_splits["train"].with_feature("labels", labels)
        dataset_with_labels.precompute_features()
        ground_truth_labels = labels.get_all()
    else:
        ground_truth_labels = None

    layer_id, average_l0 = 10, 113

    activations_config = build_activations_config(
        layer_id=layer_id,
        average_l0=average_l0,
        output_type="res",
        num_features="16k",
    )

    model_tag_to_class = {config["model_tag"]: config["model"] for config in model_configs}

    # 2. Check that all the checkpointed models exist
    model_tags, run_names = [], []

    if args.model_tags is not None:
        print(f"Provided model tags: {args.model_tags}")

    for model_tag, best_hparams in all_best_hparams.items():
        if args.model_tags is not None and model_tag not in args.model_tags:
            print(f"Skipping {model_tag}...")
            continue
        for seed in SEED_LIST:
            run_name = f"{args.data_source}_{args.num_topics}t_{model_tag}_s{seed}"
            run_dir = MODELS_PATH / model_tag / run_name

            if not run_dir.exists():
                print(f"Warning: {run_name} does not exist. Skipping...")
                continue

            if args.append_to_existing and run_name in existing_run_names:
                print(f"Skipping existing run: {run_name}")
                continue

            model_tags.append(model_tag)
            run_names.append(run_name)

    # 3. Load the checkpointed models
    models_dict = {}
    device = get_best_device()

    for i, (model_tag, run_name) in enumerate(zip(model_tags, run_names)):
        model_class = model_tag_to_class[model_tag]
        model = model_class.load_checkpointed_model(MODELS_PATH / model_tag, run_name, device)
        models_dict[run_name] = model

    # 4. Run the evaluation
    results_df = evaluate_models_and_save(
        models_dict,
        save_filepath,
        corpus_splits["train"],
        soup_nuts_dir,
        ground_truth_labels,
        activations_config,
        0.8,
        args.run_llm_evaluations,
    )
