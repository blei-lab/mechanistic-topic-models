import argparse
import json
import os
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import scipy.sparse as sp
import torch
import wandb
from sweep_agent_config import (
    MODELS_PATH,
    corpus_config,
    filtered_feature_ids_configs,
    model_configs,
)
from utils import display_alignment_metrics, init_param_names, training_param_names

import mechanistic_topic_models.topic_models as tm
from mechanistic_topic_models.dataset import CorpusDataset
from mechanistic_topic_models.eval import (
    compute_npmi_coherence,
    compute_repeat_topics,
    compute_topic_diversity,
    compute_topical_alignment_metrics,
)
from mechanistic_topic_models.features.labels import Labels
from mechanistic_topic_models.utilities import (
    Corpus,
    build_activations_config,
    is_mechanistic_topic_model,
)


def train_model_closure(
    model_config: dict[str, any],
    corpus_splits: dict[str, CorpusDataset],
    soup_nuts_dir: Path,
    ground_truth_labels: Optional[list[int]],
    activations_config: dict[str, any],
    filtered_feature_ids_configs: list[dict[str, any]],
) -> Callable:
    def train_model():
        print("\n" + ("=" * 25))
        print(f"Training model: {model_config['model_tag']}")
        print("=" * 25)

        run = wandb.init()

        # Generate and set the global seed
        seed = np.random.randint(1, 10000)
        print(f"Using random seed: {seed}")

        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        # Set the init modifications the model config
        init_args = model_config["init_args"]
        init_args["num_documents"] = len(corpus_splits["train"])

        # Set the training modifications the model config
        training_args = model_config["training_args"]
        training_args["soup_nuts_dir"] = soup_nuts_dir
        training_args["corpus_dataset"] = corpus_splits["train"]
        training_args["checkpoint_dir"] = MODELS_PATH / model_config["model_tag"]
        training_args["run_name"] = wandb.run.name
        training_args["use_wandb"] = True
        training_args["wandb_project"] = run.project
        training_args["seed"] = seed

        if is_mechanistic_topic_model(model_config["model"]):
            filtered_feature_ids_dict = {}
            for config in filtered_feature_ids_configs:
                filtered_feature_ids_dict[config["name"]] = config["feature"](
                    activations_config["gemma_model_id"],
                    activations_config["sae_id"],
                    **config["init_args"],
                )
            training_args["filtered_feature_ids_dict"] = filtered_feature_ids_dict
            training_args["activations_config"] = activations_config

        # Set the init/training sweep parameters
        for param_name, value in run.config.items():
            # Exception for the mallet models to make them compatible with the sweep
            if (
                model_config["model"]
                in {tm.MalletLDABagOfFeaturesModel, tm.MalletLDATopicModel}
            ) and (param_name in {"alpha", "beta"}):
                training_args[param_name] = value
                continue
            if param_name in init_param_names:
                init_args[param_name] = value
            elif param_name in training_param_names:
                training_args[param_name] = value
            else:
                raise ValueError(f"Unknown parameter: {param_name}")

        # Log extra config information
        extra_config = {
            "model_name": model_config["model"].__name__,
            "model_tag": model_config["model_tag"],
        }
        wandb.config.update(extra_config)

        # Initialize and train the model
        model = model_config["model"](**init_args)
        model.fit(**training_args)

        # Compute the evaluation metrics
        topic_word_distributions = model.predict_topic_vocab_distributions().cpu()

        if ground_truth_labels is not None:
            alignment_metrics = compute_topical_alignment_metrics(
                model, ground_truth_labels, cluster_type="max_topic"
            )
            display_alignment_metrics(alignment_metrics)

        if is_mechanistic_topic_model(model):
            counts_matrix = model._counts
        elif soup_nuts_dir is not None:
            counts_matrix = torch.tensor(
                sp.load_npz(soup_nuts_dir / "train.dtm.npz").toarray()
            )
        else:
            raise ValueError("Currently only soup_nuts dtms are supported.")

        if isinstance(model, tm.BERTopicModel) or isinstance(model, tm.MBERTopicModel):
            topic_descriptions = model.get_topic_descriptions(top_k=10)
            top_word_indices = model.get_top_word_indices(top_k=10)
        else:
            topic_descriptions = None
            top_word_indices = None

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
            num_actual_topics = len(model.bertopic.get_topics())
            if num_actual_topics < model.num_topics:
                print(
                    f"Warning: The model found {num_actual_topics} topics, which is less than the requested {model.num_topics} topics. Setting topic quality to 0."
                )
                topic_quality = 0.0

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

        # If ground truth exists, log each alignment metric
        if ground_truth_labels is not None:
            alignment_log = {
                f"{metric_name}": avg_value
                for metric_name, (avg_value, _) in alignment_metrics.items()
            }
            wandb.log(alignment_log)

        # Log the remaining evaluation metrics
        wandb.log(
            {
                "topic_diversity_10": topic_diversity_10,
                "topic_diversity_25": topic_diversity_25,
                "npmi_coherence_10": npmi_coherence_10,
                "topic_quality": topic_quality,
                "num_non_unique_topics": num_non_unique_topics,
                "num_repeat_topic_groups": len(repeat_topic_groups),
                "repeat_topic_groups": str(repeat_topic_groups),
            }
        )

        # Print the topics
        model.display_topics()

        # Return topic quality as the optimization metric
        return topic_quality

    return train_model


if __name__ == "__main__":
    model_tags = [config["model_tag"] for config in model_configs]
    data_sources = ["news20", "wiki", "bills", "goemotions", "poemsum"]
    data_source_to_label_identifiers = {
        "news20": None,
        "bills": "subtopic",
        "wiki": "subcategory",
        "goemotions": "emotions",
    }

    parser = argparse.ArgumentParser(description="Run an agent for an existing W&B sweep.")
    parser.add_argument("--sweep_id", type=str, required=True, help="The sweep ID to use")
    parser.add_argument(
        "--project_name",
        type=str,
        help="Optional custom name for the project",
    )
    parser.add_argument("--count", type=int, required=True, help="Number of runs to execute")
    parser.add_argument(
        "--model_tag",
        type=str,
        required=True,
        choices=model_tags,
        help="Tag specify the config of the model to train",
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
    args = parser.parse_args()

    data_source = Corpus[args.data_source.upper()]
    entity_name = os.environ.get("WANDB_ENTITY", None)
    project_name = f"mtm_bayesopt_{args.data_source}_{args.num_topics}t"

    if args.project_name:
        project_name += f"_{args.project_name}"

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

    for model_config in model_configs:
        if model_config["model_tag"] == args.model_tag:
            break

    agent_function = train_model_closure(
        model_config,
        corpus_splits,
        soup_nuts_dir,
        ground_truth_labels,
        activations_config,
        filtered_feature_ids_configs,
    )

    wandb.agent(
        args.sweep_id,
        function=agent_function,
        entity=entity_name,
        project=project_name,
        count=args.count,
    )
