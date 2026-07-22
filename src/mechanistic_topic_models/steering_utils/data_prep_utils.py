import json
from collections import defaultdict
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from jaxtyping import Float
from sklearn.datasets import fetch_20newsgroups

from mechanistic_topic_models.dataset.constants import PATH_LABELS, PATH_RAW_TEXT
from mechanistic_topic_models.utilities import Corpus


def empty_dir(path):
    if path.exists():
        for file in path.iterdir():
            if file.is_file():
                file.unlink()
            else:
                empty_dir(file)
                file.rmdir()
    else:
        path.mkdir(parents=True, exist_ok=True)


def prepare_news20_corpus(
    corpus_path: Path,
    subset_size: Optional[int] = None,
    min_characters: int = 0,
    seed: int = 0,
):
    """Prepares the 20 Newsgroups corpus, downloading the data from sklearn.

    Args:
        corpus_path: The path to save the prepared corpus.
        subset_size: The number of documents to use.
        min_characters: The minimum number of characters a document must have to be included.
        seed: The random seed to use for selecting a subset of documents.
    """
    newsgroups_train = fetch_20newsgroups(
        subset="train", remove=("headers", "footers", "quotes")
    )
    data = newsgroups_train["data"]
    filenames = newsgroups_train["filenames"]
    labels = newsgroups_train["target"]

    empty_dir(corpus_path)
    (corpus_path / PATH_RAW_TEXT).mkdir(parents=True, exist_ok=True)
    (corpus_path / PATH_LABELS).mkdir(parents=True, exist_ok=True)
    labels_data = {}

    # If we use a subset, select a random subset of example indices.
    if subset_size is not None:
        np.random.seed(seed)
        indices = np.random.permutation(len(data))
    else:
        indices = np.arange(len(data))

    # Filter out documents with less than min_characters characters.
    data_filtered, filenames_filtered, labels_filtered = [], [], []

    for i in range(len(data)):
        if len(data[indices[i]]) < min_characters:
            continue

        data_filtered.append(data[indices[i]])
        filenames_filtered.append(filenames[indices[i]])
        labels_filtered.append(labels[indices[i]])

        if subset_size is not None and len(data_filtered) >= subset_size:
            break

    for i in range(len(data_filtered)):
        # format: <index>_<newsgroup>_<post_id>
        filename = f'{i}_{"_".join(filenames_filtered[i].split("/")[-2:])}'
        with open(corpus_path / PATH_RAW_TEXT / filename, "w") as f:
            f.write(data_filtered[i])
        labels_data[filename] = int(labels_filtered[i])

    with open(corpus_path / PATH_LABELS / ".labels.json", "w") as f:
        f.write(json.dumps(labels_data))

    print(f"Prepared corpus of size {len(data_filtered)}, min characters={min_characters}.")


def prepare_wiki_or_bills_corpus(
    corpus_path: Path,
    data_source: Corpus,
    raw_data_path: Path,
    subset_size: Optional[int] = None,
    seed: int = 0,
):
    """Prepares the Wiki or Bills corpus from the downloaded data saved on disk.

    Args:
        corpus_path: The path to save the prepared corpus.
        data_source: The enum of the dataset to prepare. Either Corpus.WIKI or Corpus.BILLS.
        raw_data_path: The path to the raw data folder. It can be downloaded from https://github.com/ahoho/topics.
        all: If True, use all documents.
        subset_size: The number of documents to use.
        seed: The random seed to use for selecting a subset of documents.
    """
    if data_source not in [Corpus.WIKI, Corpus.BILLS]:
        raise ValueError(f"Invalid dataset name: {data_source.name.lower()}")

    docs, filenames, labels = [], [], defaultdict(list)
    if data_source == Corpus.WIKI:
        doc_identifier = "text"
        label_identifiers = ["supercategory", "category", "subcategory"]
    else:
        doc_identifier = "summary"
        label_identifiers = ["topic", "subtopic"]

    with open(raw_data_path / "train.metadata.jsonl", "r") as f:
        for line in f:
            data = json.loads(line)
            docs.append(data[doc_identifier])
            filenames.append(data["id"])
            for label_identifier in label_identifiers:
                labels[label_identifier].append(data[label_identifier])

    empty_dir(corpus_path)

    (corpus_path / PATH_RAW_TEXT).mkdir(parents=True, exist_ok=True)
    labels_data = {k: {} for k in label_identifiers}

    # If we use a subset, select a random subset of example indices.
    if subset_size is not None:
        np.random.seed(seed)
        indices = np.random.permutation(len(docs))
    else:
        indices = np.arange(len(docs))

    for i in range(len(docs)):
        if subset_size is not None and i >= subset_size:
            break

        # format: <index>_<id>
        filename = f"{i}_{filenames[indices[i]].replace('/', '-')}.txt"
        with open(corpus_path / PATH_RAW_TEXT / filename, "w") as f:
            f.write(docs[indices[i]])
        for label_identifier in label_identifiers:
            labels_data[label_identifier][filename] = labels[label_identifier][indices[i]]

    for label_identifier in label_identifiers:
        labels_dir = corpus_path / PATH_LABELS / f"identifier_{label_identifier}"
        labels_dir.mkdir(parents=True, exist_ok=True)
        with open(labels_dir / ".labels.json", "w") as f:
            f.write(json.dumps(labels_data[label_identifier]))

    print(f"Prepared corpus of size {i}. Label identifiers: {label_identifiers}.")


def prepare_poemsum_corpus(
    corpus_path: Path,
    raw_data_path: Path,
    subset_size: Optional[int] = None,
    seed: int = 0,
):
    """Prepares the PoemSum corpus from the downloaded data saved on disk.

    Args:
        corpus_path: The path to save the prepared corpus.
        raw_data_path: The path to the raw data folder. It can be downloaded from https://github.com/Ridwan230/PoemSum.
    """
    df = pd.read_csv(raw_data_path / "poemsum_train.csv")

    empty_dir(corpus_path)
    (corpus_path / PATH_RAW_TEXT).mkdir(parents=True, exist_ok=True)

    if subset_size is not None:
        np.random.seed(seed)
        indices = np.random.permutation(len(df))[:subset_size]
    else:
        indices = np.arange(len(df))

    for i in indices:
        doc = df.iloc[i]["ctext"]
        author = df.iloc[i]["Poet"].split()[-1].lower()
        filename = f"{i}_{author}.txt"
        with open(corpus_path / PATH_RAW_TEXT / filename, "w") as f:
            f.write(doc)

    print(f"Prepared corpus of size {len(indices)}.")


def prepare_goemotions_corpus(
    corpus_path: Path,
    raw_data_path: Path,
    subset_size: Optional[int] = None,
    seed: int = 0,
):
    """Prepares the GoEmotions dataset from the downloaded data saved on disk.

    Args:
        corpus_path: The path to save the prepared corpus.
        raw_data_path: The path to the raw data folder. It can be downloaded from https://github.com/google-research/google-research/tree/master/goemotions.
    """
    empty_dir(corpus_path)
    (corpus_path / PATH_RAW_TEXT).mkdir(parents=True, exist_ok=True)
    label_identifiers = ["emotions", "emotions_broad"]
    labels_data = {k: {} for k in label_identifiers}

    # broad emotions: happiness, anger, surprise, sadness, disgust, fear, neutral
    # name -> (specific emotion label, broad emotion label)
    emotion_mapping = {
        "admiration": (0, 0),
        "amusement": (1, 0),
        "anger": (2, 1),
        "annoyance": (3, 1),
        "approval": (4, 0),
        "caring": (5, 0),
        "confusion": (6, 2),
        "curiosity": (7, 2),
        "desire": (8, 0),
        "disappointment": (9, 3),
        "disapproval": (10, 1),
        "disgust": (11, 4),
        "embarrassment": (12, 5),
        "excitement": (13, 0),
        "fear": (14, 5),
        "gratitude": (15, 0),
        "grief": (16, 3),
        "joy": (17, 0),
        "love": (18, 0),
        "nervousness": (19, 5),
        "optimism": (20, 0),
        "pride": (21, 0),
        "realization": (22, 2),
        "relief": (23, 0),
        "remorse": (24, 3),
        "sadness": (25, 3),
        "surprise": (26, 2),
        "neutral": (27, 6),
    }
    label_to_emotion = {v[0]: k for k, v in emotion_mapping.items()}
    df = pd.read_csv(raw_data_path / "train.tsv", sep="\t", names=["text", "emotion", "id"])

    if subset_size is not None:
        np.random.seed(seed)
        indices = np.random.permutation(len(df))[:subset_size]
    else:
        indices = np.arange(len(df))

    for i in indices:
        row_emotion_label = int(df.iloc[i]["emotion"].split(",")[0])
        row_emotion = label_to_emotion[row_emotion_label]
        filename = f"{i}_{row_emotion}.txt"
        labels_data["emotions"][filename] = row_emotion_label
        labels_data["emotions_broad"][filename] = emotion_mapping[row_emotion][1]
        with open(corpus_path / PATH_RAW_TEXT / filename, "w") as f:
            f.write(df.iloc[i]["text"])

    for label_identifier in label_identifiers:
        labels_dir = corpus_path / PATH_LABELS / f"identifier_{label_identifier}"
        labels_dir.mkdir(parents=True, exist_ok=True)
        with open(labels_dir / ".labels.json", "w") as f:
            f.write(json.dumps(labels_data[label_identifier]))

    print(f"Prepared corpus of size {len(indices)}. Label identifiers: {label_identifiers}.")


def prepare_yelp_corpus(
    corpus_path: Path,
    subset_size: Optional[int] = 10_000,
    seed: int = 0,
):
    """Prepares the Yelp Polarity corpus, downloading the data from HuggingFace.

    Args:
        corpus_path: The path to save the prepared corpus.
        subset_size: The number of documents to use. Defaults to 10,000.
        seed: The random seed to use for selecting a subset of documents.
    """
    from datasets import load_dataset

    dataset = load_dataset("fancyzhx/yelp_polarity", split="train")

    label_to_sentiment = {0: "negative", 1: "positive"}

    empty_dir(corpus_path)
    (corpus_path / PATH_RAW_TEXT).mkdir(parents=True, exist_ok=True)
    label_identifiers = ["sentiment"]
    labels_data = {k: {} for k in label_identifiers}

    if subset_size is not None:
        np.random.seed(seed)
        indices = np.random.permutation(len(dataset))[:subset_size]
    else:
        indices = np.arange(len(dataset))

    for i, idx in enumerate(indices):
        row = dataset[int(idx)]
        sentiment = label_to_sentiment[row["label"]]
        filename = f"{i}_{sentiment}.txt"
        labels_data["sentiment"][filename] = row["label"]
        with open(corpus_path / PATH_RAW_TEXT / filename, "w") as f:
            f.write(row["text"])

    for label_identifier in label_identifiers:
        labels_dir = corpus_path / PATH_LABELS / f"identifier_{label_identifier}"
        labels_dir.mkdir(parents=True, exist_ok=True)
        with open(labels_dir / ".labels.json", "w") as f:
            f.write(json.dumps(labels_data[label_identifier]))

    print(f"Prepared corpus of size {len(indices)}. Label identifiers: {label_identifiers}.")


def prepare_agnews_corpus(
    corpus_path: Path,
    subset_size: Optional[int] = 10_000,
    seed: int = 0,
):
    """Prepares the AG News corpus, downloading the data from HuggingFace.

    Args:
        corpus_path: The path to save the prepared corpus.
        subset_size: The number of documents to use. Defaults to 10,000.
        seed: The random seed to use for selecting a subset of documents.
    """
    from datasets import load_dataset

    dataset = load_dataset("fancyzhx/ag_news", split="train")

    label_to_category = {0: "world", 1: "sports", 2: "business", 3: "sci_tech"}

    empty_dir(corpus_path)
    (corpus_path / PATH_RAW_TEXT).mkdir(parents=True, exist_ok=True)
    label_identifiers = ["category"]
    labels_data = {k: {} for k in label_identifiers}

    if subset_size is not None:
        np.random.seed(seed)
        indices = np.random.permutation(len(dataset))[:subset_size]
    else:
        indices = np.arange(len(dataset))

    for i, idx in enumerate(indices):
        row = dataset[int(idx)]
        category = label_to_category[row["label"]]
        filename = f"{i}_{category}.txt"
        labels_data["category"][filename] = row["label"]
        with open(corpus_path / PATH_RAW_TEXT / filename, "w") as f:
            f.write(row["text"])

    for label_identifier in label_identifiers:
        labels_dir = corpus_path / PATH_LABELS / f"identifier_{label_identifier}"
        labels_dir.mkdir(parents=True, exist_ok=True)
        with open(labels_dir / ".labels.json", "w") as f:
            f.write(json.dumps(labels_data[label_identifier]))

    print(f"Prepared corpus of size {len(indices)}. Label identifiers: {label_identifiers}.")


def display_alignment_metrics(metrics: dict[str, Tuple[Float]]) -> None:
    """Displays topical alignment metrics for a given model.

    The metrics evaluate how well the document clusters (as determined by the model)
    align with the ground truth labels using various clustering metrics.

    Args:
        metrics (Dict[str, Tuple[Float]]): A dictionary of the average and standard deviation of each metric.

    Returns:
        None
    """
    for metric_name, (average_value, std_value) in metrics.items():
        label = metric_name.replace("_", " ").capitalize()
        # TODO: Hardcode for now, to keep consistency with w&b logging.
        if label == "Normalized mutual info score":
            label = "Mutual info score"
        print(f"{label:24} {average_value:0.3f} ({std_value:0.2f})")


def make_grid_search_model_configs(
    model_configs: list[dict[str, any]], num_topics_list: list[int], seed_list: list[int]
) -> list[dict[str, any]]:
    """Augments the model configurations list to include a grid search over hyperparameters.

    Assumes the existing model configurations are the base configurations for the grid search, with 25 topics and seed 1.

    Args:
        model_configs (list[dict[str, any]]): The model configurations.
        num_topics_list (list[int]): The list of number of topics to use.
        seed_list (list[int]): The list of seeds to use.

    Returns:
        list[dict[str, any]]: The augmented list of model configurations.
    """
    from copy import deepcopy

    augmented_model_configs = []

    for model_cf in model_configs:
        original_run_name = model_cf["run_name"]
        for num_topics in num_topics_list:
            new_run_name = original_run_name.replace("25t_", f"{num_topics}t_")
            for seed in seed_list:
                model_cf_copy = deepcopy(model_cf)
                model_cf_copy["run_name"] = new_run_name.replace("_s1", f"_s{seed}")
                augmented_model_configs.append(model_cf_copy)

    return augmented_model_configs


def merge_results_with_topic_judge_df(
    results_df: pd.DataFrame, topic_judge_df: pd.DataFrame
) -> pd.DataFrame:
    results_df = pd.merge(
        results_df,
        topic_judge_df.rename(
            columns={
                col: f"topic_judge_{col}"
                for col in topic_judge_df.columns
                if col != "model_name"
            }
        ),
        how="left",
        left_on="model_tag",
        right_on="model_name",
    )
    return results_df
