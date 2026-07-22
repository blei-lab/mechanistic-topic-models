"""
This module trains a list of topic models that extend `TopicModelABC` on a given dataset. Post training, we compute the topical alignment metrics and display the topic interpretations.
"""

import json
from pathlib import Path
from typing import Any, Dict, Optional, Union

import scipy.sparse as sp
import torch
import wandb
from configs.train_config import (
    activations_config,
    corpus_config,
    filtered_feature_ids_configs,
    model_configs,
)
from utils import (
    display_alignment_metrics,
    make_corpus_split_path,
    prepare_agnews_corpus,
    prepare_goemotions_corpus,
    prepare_news20_corpus,
    prepare_poemsum_corpus,
    prepare_wiki_or_bills_corpus,
    prepare_writing_prompts_corpus,
    prepare_yelp_corpus,
)

from mechanistic_topic_models.config import MODELS_PATH
from mechanistic_topic_models.dataset import CorpusDataset
from mechanistic_topic_models.eval import (
    compute_npmi_coherence,
    compute_repeat_topics,
    compute_topic_diversity,
    compute_topical_alignment_metrics,
)
from mechanistic_topic_models.features.labels import Labels
from mechanistic_topic_models.topic_models import BERTopicModel, MBERTopicModel
from mechanistic_topic_models.utilities import (
    Corpus,
    is_mechanistic_topic_model,
    uses_validation_split,
)


def train_models(
    data_source: Corpus,
    corpus_splits: Dict[str, CorpusDataset],
    ground_truth_labels: Optional[list[int]],
    activations_config: Dict[str, Any],
    model_configs: list[Dict[str, Any]],
    filtered_feature_ids_configs: list[Dict[str, Any]],
    soup_nuts_dir: Optional[Union[Path, str]] = None,
) -> None:
    """Trains the models specified in the `model_configs` list and displays the alignment metrics and learned topics post training.

    Each model is trained on the provided dataset using its corresponding initialization
    and training arguments.

    Args:
        data_source (Corpus): The dataset source.
        corpus_splits (Dict[str, CorpusDataset]): The dataset splits for training and validation (called 'test').
        ground_truth_labels (Optional[list[int]]): The ground truth labels for the documents. If None, do not compute topical alignment metrics.
        activations_config (Dict[str, Any]): The activations configuration.
        model_configs (list[Dict[str, Any]]): The model configurations.
        filtered_feature_ids_configs (list[Dict[str, Any]]): The filtered feature IDs configurations.

    Returns:
        None
    """
    for model_config in model_configs:
        print("\n" + ("=" * 25))
        print(f"Training model: {model_config['model_tag']}")
        print("=" * 25)
        init_args = model_config["init_args"]
        init_args["num_documents"] = len(corpus_splits["train"])

        model = model_config["model"](**init_args)
        training_args = model_config["training_args"]
        training_args["soup_nuts_dir"] = soup_nuts_dir
        training_args["corpus_dataset"] = corpus_splits["train"]
        if uses_validation_split(model):
            training_args["corpus_valid_dataset"] = corpus_splits["test"]

        if is_mechanistic_topic_model(model):
            filtered_feature_ids_dict = {}
            for config in filtered_feature_ids_configs:
                filtered_feature_ids_dict[config["name"]] = config["feature"](
                    activations_config["gemma_model_id"],
                    activations_config["sae_id"],
                    **config["init_args"],
                )
            training_args["filtered_feature_ids_dict"] = filtered_feature_ids_dict
            training_args["activations_config"] = activations_config

        if model_config["use_train_checkpointing"]:
            training_args["checkpoint_dir"] = MODELS_PATH / model_config["model_tag"]

        model.fit(**training_args)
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
                sp.load_npz(Path(soup_nuts_dir) / "train.dtm.npz").toarray()
            )
        else:
            raise ValueError("Currently only soup_nuts dtms are supported.")

        if isinstance(model, BERTopicModel) or isinstance(model, MBERTopicModel):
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

        if "use_wandb" in training_args and training_args["use_wandb"]:
            wandb.run.summary["model_name"] = model_config["model"].__name__
            wandb.run.summary["data_source"] = data_source.name.lower()
            wandb.run.summary["soup_nuts_dir"] = str(soup_nuts_dir)

            if ground_truth_labels is not None:
                for metric_name, (avg_value, _) in alignment_metrics.items():
                    wandb.run.summary[f"eval/{metric_name}"] = avg_value

            wandb.run.summary["eval/topic_diversity_10"] = topic_diversity_10
            wandb.run.summary["eval/topic_diversity_25"] = topic_diversity_25
            wandb.run.summary["eval/npmi_coherence_10"] = npmi_coherence_10
            wandb.run.summary["eval/topic_quality"] = topic_quality
            wandb.run.summary["eval/num_non_unique_topics"] = num_non_unique_topics
            wandb.run.summary["eval/num_repeat_topic_groups"] = len(repeat_topic_groups)
            wandb.run.summary["eval/repeat_topic_groups"] = str(repeat_topic_groups)

        model.display_topics()


def gather_data(
    corpus_config: Dict[str, Any], use_test_split: bool = False
) -> Dict[str, CorpusDataset]:
    """Preprocesses the corpus data and returns the dataset splits.

    This function initializes the corpus dataset, performs preprocessing,
    and saves the raw text and labels (if applicable) to disk.

    Arguments:
        corpus_config (Dict[str, Any]): The corpus configuration.
        use_test_split (bool): Whether to use a separate test split.

    Returns:
        Dict[str, CorpusDataset]: The processed corpus dataset splits.
    """
    data_source = corpus_config["data_source"]
    corpus_path = Path(corpus_config["corpus_base_path"]) / data_source.name.lower()
    train_subset_size = corpus_config["corpus_subset_size"]

    hf_datasets = {Corpus.NEWS20, Corpus.YELP, Corpus.AGNEWS}
    if data_source in hf_datasets:
        raw_data_path = None
    else:
        raw_data_path = Path(corpus_config["raw_data_base_path"]) / data_source.name.lower()
        if not raw_data_path.exists():
            raise ValueError(f"Raw data path {raw_data_path} does not exist.")

    if corpus_config["overwrite_existing"]:
        if data_source == Corpus.NEWS20:
            prepare_news20_corpus(
                corpus_path=corpus_path,
                train_subset_size=train_subset_size,
                use_test_split=use_test_split,
                min_characters=corpus_config[Corpus.NEWS20]["min_characters"],
            )
        elif data_source == Corpus.BILLS or data_source == Corpus.WIKI:
            prepare_wiki_or_bills_corpus(
                corpus_path=corpus_path,
                data_source=data_source,
                raw_data_path=raw_data_path,
                train_subset_size=train_subset_size,
                use_test_split=use_test_split,
            )
        elif data_source == Corpus.POEMSUM:
            prepare_poemsum_corpus(
                corpus_path=corpus_path,
                raw_data_path=raw_data_path,
                train_subset_size=train_subset_size,
                use_test_split=use_test_split,
            )
        elif data_source == Corpus.GOEMOTIONS:
            prepare_goemotions_corpus(
                corpus_path=corpus_path,
                raw_data_path=raw_data_path,
                train_subset_size=train_subset_size,
                use_test_split=use_test_split,
            )
        elif data_source == Corpus.YELP:
            prepare_yelp_corpus(
                corpus_path=corpus_path,
                train_subset_size=train_subset_size,
                use_test_split=use_test_split,
            )
        elif data_source == Corpus.AGNEWS:
            prepare_agnews_corpus(
                corpus_path=corpus_path,
                train_subset_size=train_subset_size,
                use_test_split=use_test_split,
            )
        elif data_source == Corpus.WRITING_PROMPTS:
            prepare_writing_prompts_corpus(
                corpus_path=corpus_path,
                raw_data_path=raw_data_path,
                train_subset_size=train_subset_size,
                use_test_split=use_test_split,
            )
        else:
            raise ValueError(f"Dataset {data_source.name.lower()} not recognized.")

    splits = {
        "train": CorpusDataset(make_corpus_split_path(corpus_path, "train", train_subset_size))
    }
    if use_test_split:
        splits["test"] = CorpusDataset(make_corpus_split_path(corpus_path, "test", None))

    return splits


def run_train_with_configs(
    corpus_config: Dict[str, Any],
    activations_config: Dict[str, Any],
    model_configs: list[Dict[str, Any]],
    filtered_feature_ids_configs: list[Dict[str, Any]],
) -> None:
    """Runs model training with the given configurations. We gather the data, then call the main training function.

    Args:
        corpus_config (Dict[str, Any]): The corpus configuration.
        activations_config (Dict[str, Any]): The activations configuration.
        model_configs (list[Dict[str, Any]]): The model evaluation configurations.
        filtered_feature_ids_configs (list[Dict[str, Any]]): The filtered feature IDs configurations.

    Returns:
        None
    """
    use_test_split = any(
        uses_validation_split(model_config["model"]) for model_config in model_configs
    )
    corpus_splits = gather_data(corpus_config, use_test_split)

    if corpus_config["soup_nuts_base_dir"] is not None:
        soup_nuts_dir = (
            Path(corpus_config["soup_nuts_base_dir"])
            / corpus_config["data_source"].name.lower()
        )
        split_names = ["train", "test"] if use_test_split else ["train"]

        for split in split_names:
            with open(soup_nuts_dir / f"{split}.metadata.jsonl") as f:
                soup_nuts_filenames = [json.loads(line)["id"] for line in f]

            corpus_splits[split].set_remap_index(soup_nuts_filenames)
    else:
        soup_nuts_dir = None

    if corpus_config["use_labels"]:
        labels = Labels(corpus_config["label_identifier"])
        dataset_with_labels = corpus_splits["train"].with_feature("labels", labels)
        dataset_with_labels.precompute_features()
        ground_truth_labels = labels.get_all()
        print(f"Label identifier: {corpus_config['label_identifier']}")
    else:
        ground_truth_labels = None

    train_models(
        data_source=corpus_config["data_source"],
        corpus_splits=corpus_splits,
        ground_truth_labels=ground_truth_labels,
        activations_config=activations_config,
        model_configs=model_configs,
        filtered_feature_ids_configs=filtered_feature_ids_configs,
        soup_nuts_dir=soup_nuts_dir,
    )


if __name__ == "__main__":
    run_train_with_configs(
        corpus_config, activations_config, model_configs, filtered_feature_ids_configs
    )
