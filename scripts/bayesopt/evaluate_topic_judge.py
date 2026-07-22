import argparse
import json
import re
from pathlib import Path

import pandas as pd
from sweep_agent_config import (
    MODELS_PATH,
    corpus_config,
    model_configs,
)

from mechanistic_topic_models.dataset import CorpusDataset
from mechanistic_topic_models.eval import get_topic_judge_results
from mechanistic_topic_models.utilities import Corpus, Criteria, get_best_device

LLM_MODEL_NAME = "gpt-4.1-2025-04-14"


def evaluate_topic_judge_and_save(
    models_dict: dict[str, "TopicModelABC"],
    save_dir: Path,
    corpus_dataset: CorpusDataset,
) -> list[pd.DataFrame]:
    dfs = []

    for summarize_topics, dirname in zip([False, True], ["top_features", "summaries"]):
        df = get_topic_judge_results(
            corpus_dataset,
            models_dict,
            Criteria.ALL_MEANINGS,
            summarize_topics=summarize_topics,
            allow_ties=True,
            remove_outliers=True,
            num_comparisons_each=100,
            llm_model_name=LLM_MODEL_NAME,
            temperature=0.0,
            num_jobs=30,
            seed=42,
            save_path=save_dir / dirname,
        )
        df.to_csv(save_dir / dirname / "results.csv", index=False)
        print(df)
        dfs.append(df)

    return dfs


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
        description="Run topic judge evaluations for the best model seeds according to the results CSV."
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        required=True,
        help="Directory path to load the results CSV.",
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
        "--model_tags", nargs="+", default=None, help="Optional list of model tags to run"
    )
    args = parser.parse_args()

    print(f"Running: {args.data_source} {args.num_topics}t")

    results_filepath = Path(args.results_dir) / f"{args.data_source}_{args.num_topics}t.csv"
    save_dir = results_filepath.parent / f"{args.data_source}_{args.num_topics}t_judge"

    if save_dir.exists() and any(save_dir.iterdir()):
        print(f"Directory {save_dir} already exists and is not empty. Exiting.")
        exit(0)

    save_dir.mkdir(parents=True, exist_ok=True)

    # 1. Create and load everything needed for evaluation
    data_source = Corpus[args.data_source.upper()]

    corpus_split_path = corpus_config["corpus_base_path"] / args.data_source / "train" / "all"
    corpus_splits = {
        "train": CorpusDataset(corpus_split_path),
    }
    soup_nuts_dir = corpus_config["soup_nuts_base_dir"] / args.data_source

    with open(soup_nuts_dir / "train.metadata.jsonl") as f:
        soup_nuts_filenames = [json.loads(line)["id"] for line in f]

    corpus_splits["train"].set_remap_index(soup_nuts_filenames)

    results_df = pd.read_csv(results_filepath)
    model_tag_pattern = re.compile(r"^.*?\d+t_(.*?)_s\d+$")
    results_df["model_tag"] = results_df["run_name"].apply(
        lambda x: model_tag_pattern.match(x).group(1) if model_tag_pattern.match(x) else None
    )

    if args.model_tags is not None:
        model_tags = args.model_tags
        print(f"Provided model tags: {model_tags}")
    else:
        model_tags = results_df["model_tag"].unique().tolist()
        print(f"Extracted model tags from results df: {' '.join(model_tags)}")

    # 2. Find the best seeds for each model tag
    best_run_names = {}
    max_width = max(len(model_tag) for model_tag in model_tags)
    print("=== Best seeds & topic quality ===")

    for model_tag in model_tags:
        model_results = results_df[results_df["model_tag"] == model_tag]
        if model_results.empty:
            print(f"{model_tag}: No results found.")
            continue

        best_seed_row = model_results.loc[model_results["topic_quality"].idxmax()]
        best_seed = int(best_seed_row["seed"])
        best_topic_quality = best_seed_row["topic_quality"]
        best_run_names[model_tag] = best_seed_row["run_name"]
        print(f"{model_tag:<{max_width + 1}}: {best_seed:<6} {best_topic_quality:.3f}")

    # 3. Load the checkpointed models
    model_tag_to_class = {config["model_tag"]: config["model"] for config in model_configs}
    models_dict = {}
    device = get_best_device()

    for model_tag in best_run_names.keys():
        run_name = best_run_names[model_tag]
        model_class = model_tag_to_class[model_tag]
        model = model_class.load_checkpointed_model(MODELS_PATH / model_tag, run_name, device)
        models_dict[model_tag] = model

        model.set_intrusion_top_indices_to_filter(
            top_k=12,
            llm_model_name=LLM_MODEL_NAME,
            num_jobs=30,
        )

    # 4. Run the evaluation
    results_df = evaluate_topic_judge_and_save(
        models_dict,
        save_dir,
        corpus_splits["train"],
    )
