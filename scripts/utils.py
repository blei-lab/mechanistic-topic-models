import json
from collections import defaultdict
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from jaxtyping import Float
from sklearn.datasets import fetch_20newsgroups
from tqdm import tqdm

from mechanistic_topic_models.dataset import CorpusDataset
from mechanistic_topic_models.dataset.constants import PATH_LABELS, PATH_RAW_TEXT
from mechanistic_topic_models.features import SAEActivationsSumDiscrete
from mechanistic_topic_models.topic_models import BERTopicModel, MBERTopicModel
from mechanistic_topic_models.utilities import Corpus, is_mechanistic_topic_model
from mechanistic_topic_models.utilities.model_utilities import get_activations_kwargs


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


def make_corpus_split_path(
    corpus_path: Path, split: str, subset_size: Optional[int] = None
) -> Path:
    if split not in ["train", "test"]:
        raise ValueError(f"Invalid split name: {split}")
    if subset_size is not None and split != "train":
        raise ValueError("Subset size can only be specified for the train split.")

    corpus_split_path = corpus_path / split

    if split == "train":
        if subset_size is not None:
            corpus_split_path = corpus_split_path / f"subset_{subset_size}"
        else:
            corpus_split_path = corpus_split_path / "all"

    return corpus_split_path


def prepare_news20_corpus(
    corpus_path: Path,
    train_subset_size: Optional[int] = None,
    use_test_split: bool = False,
    min_characters: int = 0,
    seed: int = 0,
):
    """Prepares the 20 Newsgroups corpus, downloading the data from sklearn.

    Args:
        corpus_path: The path to save the prepared corpus.
        train_subset_size: The number of train documents to use.
        use_test_split: Whether to prepare the test split or not.
        min_characters: The minimum number of characters a document must have to be included.
        seed: The random seed to use for selecting a subset of documents.
    """

    def prepare_split(split):
        subset_size = train_subset_size if split == "train" else None
        corpus_split_path = make_corpus_split_path(corpus_path, split, subset_size)

        newsgroups_split = fetch_20newsgroups(
            subset=split, remove=("headers", "footers", "quotes")
        )

        data = newsgroups_split["data"]
        filenames = newsgroups_split["filenames"]
        labels = newsgroups_split["target"]

        empty_dir(corpus_split_path)
        (corpus_split_path / PATH_RAW_TEXT).mkdir(parents=True, exist_ok=True)
        (corpus_split_path / PATH_LABELS).mkdir(parents=True, exist_ok=True)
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

        for i in tqdm(range(len(data_filtered)), desc=f"Writing {split} corpus"):
            # format: <index>_<newsgroup>_<post_id>
            filename = f'{i}_{"_".join(filenames_filtered[i].split("/")[-2:])}'
            with open(corpus_split_path / PATH_RAW_TEXT / filename, "w") as f:
                f.write(data_filtered[i])
            labels_data[filename] = int(labels_filtered[i])

        with open(corpus_split_path / PATH_LABELS / ".labels.json", "w") as f:
            f.write(json.dumps(labels_data))

        print(
            f"Prepared {split} corpus of size {len(data_filtered)}, min characters={min_characters}."
        )

    prepare_split("train")
    if use_test_split:
        prepare_split("test")


def prepare_wiki_or_bills_corpus(
    corpus_path: Path,
    data_source: Corpus,
    raw_data_path: Path,
    train_subset_size: Optional[int] = None,
    use_test_split: bool = False,
    seed: int = 0,
):
    """Prepares the Wiki or Bills corpus from the downloaded data saved on disk.

    Args:
        corpus_path: The path to save the prepared corpus.
        data_source: The enum of the dataset to prepare. Either Corpus.WIKI or Corpus.BILLS.
        raw_data_path: The path to the raw data folder. It can be downloaded from https://github.com/ahoho/topics.
        train_subset_size: The number of train documents to use.
        use_test_split: Whether to prepare the test split or not.
        seed: The random seed to use for selecting a subset of documents.
    """
    if data_source not in [Corpus.WIKI, Corpus.BILLS]:
        raise ValueError(f"Invalid dataset name: {data_source.name.lower()}")

    if data_source == Corpus.WIKI:
        doc_identifier = "text"
        label_identifiers = ["supercategory", "category", "subcategory"]
    else:
        doc_identifier = "summary"
        label_identifiers = ["topic", "subtopic"]

    def prepare_split(split):
        subset_size = train_subset_size if split == "train" else None
        corpus_split_path = make_corpus_split_path(corpus_path, split, subset_size)

        docs, filenames, labels = [], [], defaultdict(list)

        with open(raw_data_path / f"{split}.metadata.jsonl", "r") as f:
            for line in f:
                data = json.loads(line)
                docs.append(data[doc_identifier])
                filenames.append(data["id"])
                for label_identifier in label_identifiers:
                    labels[label_identifier].append(data[label_identifier])

        empty_dir(corpus_split_path)

        (corpus_split_path / PATH_RAW_TEXT).mkdir(parents=True, exist_ok=True)
        labels_data = {k: {} for k in label_identifiers}

        # If we use a subset, select a random subset of example indices.
        if subset_size is not None:
            np.random.seed(seed)
            indices = np.random.permutation(len(docs))
        else:
            indices = np.arange(len(docs))

        for i in tqdm(range(len(docs)), desc=f"Writing {split} corpus"):
            if subset_size is not None and i >= subset_size:
                break

            # format: <index>_<id>
            filename = f"{i}_{filenames[indices[i]].replace('/', '-')}.txt"
            with open(corpus_split_path / PATH_RAW_TEXT / filename, "w") as f:
                f.write(docs[indices[i]])
            for label_identifier in label_identifiers:
                labels_data[label_identifier][filename] = labels[label_identifier][indices[i]]

        for label_identifier in label_identifiers:
            labels_dir = corpus_split_path / PATH_LABELS / f"identifier_{label_identifier}"
            labels_dir.mkdir(parents=True, exist_ok=True)
            with open(labels_dir / ".labels.json", "w") as f:
                f.write(json.dumps(labels_data[label_identifier]))

        print(f"Prepared {split} corpus of size {i}. Label identifiers: {label_identifiers}.")

    prepare_split("train")
    if use_test_split:
        prepare_split("test")


def prepare_poemsum_corpus(
    corpus_path: Path,
    raw_data_path: Path,
    train_subset_size: Optional[int] = None,
    use_test_split: bool = False,
    seed: int = 0,
):
    """Prepares the PoemSum corpus from the downloaded data saved on disk.

    Args:
        corpus_path: The path to save the prepared corpus.
        raw_data_path: The path to the raw data folder. It can be downloaded from https://github.com/Ridwan230/PoemSum.
        train_subset_size: The number of train documents to use.
        use_test_split: Whether to prepare the test split or not.
        seed: The random seed to use for selecting a subset of documents.
    """

    def prepare_split(split):
        subset_size = train_subset_size if split == "train" else None
        corpus_split_path = make_corpus_split_path(corpus_path, split, subset_size)

        df = pd.read_csv(raw_data_path / f"poemsum_{split}.csv")

        empty_dir(corpus_split_path)
        (corpus_split_path / PATH_RAW_TEXT).mkdir(parents=True, exist_ok=True)

        if subset_size is not None:
            np.random.seed(seed)
            indices = np.random.permutation(len(df))[:subset_size]
        else:
            indices = np.arange(len(df))

        for i in tqdm(indices, desc=f"Writing {split} corpus"):
            doc = df.iloc[i]["ctext"]
            author = df.iloc[i]["Poet"].split()[-1].lower()
            filename = f"{i}_{author}.txt"
            with open(corpus_split_path / PATH_RAW_TEXT / filename, "w") as f:
                f.write(doc)

        print(f"Prepared {split} corpus of size {len(indices)} (no labels).")

    prepare_split("train")
    if use_test_split:
        prepare_split("test")


def prepare_goemotions_corpus(
    corpus_path: Path,
    raw_data_path: Path,
    train_subset_size: Optional[int] = None,
    use_test_split: bool = False,
    seed: int = 0,
):
    """Prepares the GoEmotions dataset from the downloaded data saved on disk.

    Args:
        corpus_path: The path to save the prepared corpus.
        raw_data_path: The path to the raw data folder. It can be downloaded from https://github.com/google-research/google-research/tree/master/goemotions.
        train_subset_size: The number of train documents to use.
        use_test_split: Whether to prepare the test split or not.
        seed: The random seed to use for selecting a subset of documents.
    """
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

    def prepare_split(split):
        subset_size = train_subset_size if split == "train" else None
        corpus_split_path = make_corpus_split_path(corpus_path, split, subset_size)

        df = pd.read_csv(
            raw_data_path / f"{split}.tsv", sep="\t", names=["text", "emotion", "id"]
        )

        empty_dir(corpus_split_path)
        (corpus_split_path / PATH_RAW_TEXT).mkdir(parents=True, exist_ok=True)
        label_identifiers = ["emotions", "emotions_broad"]
        labels_data = {k: {} for k in label_identifiers}

        if subset_size is not None:
            np.random.seed(seed)
            indices = np.random.permutation(len(df))[:subset_size]
        else:
            indices = np.arange(len(df))

        for i in tqdm(indices, desc=f"Writing {split} corpus"):
            row_emotion_label = int(df.iloc[i]["emotion"].split(",")[0])
            row_emotion = label_to_emotion[row_emotion_label]
            filename = f"{i}_{row_emotion}.txt"
            labels_data["emotions"][filename] = row_emotion_label
            labels_data["emotions_broad"][filename] = emotion_mapping[row_emotion][1]
            with open(corpus_split_path / PATH_RAW_TEXT / filename, "w") as f:
                f.write(df.iloc[i]["text"])

        for label_identifier in label_identifiers:
            labels_dir = corpus_split_path / PATH_LABELS / f"identifier_{label_identifier}"
            labels_dir.mkdir(parents=True, exist_ok=True)
            with open(labels_dir / ".labels.json", "w") as f:
                f.write(json.dumps(labels_data[label_identifier]))

        print(
            f"Prepared {split} corpus of size {len(indices)}. Label identifiers: {label_identifiers}."
        )

    prepare_split("train")
    if use_test_split:
        prepare_split("test")


def prepare_yelp_corpus(
    corpus_path: Path,
    train_subset_size: Optional[int] = 10_000,
    use_test_split: bool = False,
    seed: int = 0,
):
    """Prepares the Yelp Polarity corpus, downloading the data from HuggingFace.

    Args:
        corpus_path: The path to save the prepared corpus.
        train_subset_size: The number of train documents to use. Defaults to 10,000.
        use_test_split: Whether to prepare the test split or not.
        seed: The random seed to use for selecting a subset of documents.
    """
    from datasets import load_dataset

    label_to_sentiment = {0: "negative", 1: "positive"}
    label_identifiers = ["sentiment"]

    def prepare_split(split):
        subset_size = train_subset_size if split == "train" else None
        corpus_split_path = make_corpus_split_path(corpus_path, split, subset_size)

        dataset = load_dataset("fancyzhx/yelp_polarity", split=split)

        empty_dir(corpus_split_path)
        (corpus_split_path / PATH_RAW_TEXT).mkdir(parents=True, exist_ok=True)
        labels_data = {k: {} for k in label_identifiers}

        if subset_size is not None:
            np.random.seed(seed)
            indices = np.random.permutation(len(dataset))[:subset_size]
        else:
            indices = np.arange(len(dataset))

        for i, idx in tqdm(
            enumerate(indices), total=len(indices), desc=f"Writing {split} corpus"
        ):
            row = dataset[int(idx)]
            sentiment = label_to_sentiment[row["label"]]
            filename = f"{i}_{sentiment}.txt"
            labels_data["sentiment"][filename] = row["label"]
            with open(corpus_split_path / PATH_RAW_TEXT / filename, "w") as f:
                f.write(row["text"])

        for label_identifier in label_identifiers:
            labels_dir = corpus_split_path / PATH_LABELS / f"identifier_{label_identifier}"
            labels_dir.mkdir(parents=True, exist_ok=True)
            with open(labels_dir / ".labels.json", "w") as f:
                f.write(json.dumps(labels_data[label_identifier]))

        print(
            f"Prepared {split} corpus of size {len(indices)}. Label identifiers: {label_identifiers}."
        )

    prepare_split("train")
    if use_test_split:
        prepare_split("test")


def prepare_agnews_corpus(
    corpus_path: Path,
    train_subset_size: Optional[int] = 10_000,
    use_test_split: bool = False,
    seed: int = 0,
):
    """Prepares the AG News corpus, downloading the data from HuggingFace.

    Args:
        corpus_path: The path to save the prepared corpus.
        train_subset_size: The number of train documents to use. Defaults to 10,000.
        use_test_split: Whether to prepare the test split or not.
        seed: The random seed to use for selecting a subset of documents.
    """
    from datasets import load_dataset

    label_to_category = {0: "world", 1: "sports", 2: "business", 3: "sci_tech"}
    label_identifiers = ["category"]

    def prepare_split(split):
        subset_size = train_subset_size if split == "train" else None
        corpus_split_path = make_corpus_split_path(corpus_path, split, subset_size)

        dataset = load_dataset("fancyzhx/ag_news", split=split)

        empty_dir(corpus_split_path)
        (corpus_split_path / PATH_RAW_TEXT).mkdir(parents=True, exist_ok=True)
        labels_data = {k: {} for k in label_identifiers}

        if subset_size is not None:
            np.random.seed(seed)
            indices = np.random.permutation(len(dataset))[:subset_size]
        else:
            indices = np.arange(len(dataset))

        for i, idx in tqdm(
            enumerate(indices), total=len(indices), desc=f"Writing {split} corpus"
        ):
            row = dataset[int(idx)]
            category = label_to_category[row["label"]]
            filename = f"{i}_{category}.txt"
            labels_data["category"][filename] = row["label"]
            with open(corpus_split_path / PATH_RAW_TEXT / filename, "w") as f:
                f.write(row["text"])

        for label_identifier in label_identifiers:
            labels_dir = corpus_split_path / PATH_LABELS / f"identifier_{label_identifier}"
            labels_dir.mkdir(parents=True, exist_ok=True)
            with open(labels_dir / ".labels.json", "w") as f:
                f.write(json.dumps(labels_data[label_identifier]))

        print(
            f"Prepared {split} corpus of size {len(indices)}. Label identifiers: {label_identifiers}."
        )

    prepare_split("train")
    if use_test_split:
        prepare_split("test")


def prepare_writing_prompts_corpus(
    corpus_path: Path,
    raw_data_path: Path,
    train_subset_size: Optional[int] = 10_000,
    use_test_split: bool = False,
    seed: int = 0,
):
    """Prepares the Writing Prompts dataset from the downloaded data saved on disk.

    Args:
        corpus_path: The path to save the prepared corpus.
        raw_data_path: The path to the raw data folder. It can be downloaded from https://www.kaggle.com/datasets/ratthachat/writing-prompts.
        train_subset_size: The number of train documents to use. Defaults to 10,000.
        use_test_split: Whether to prepare the test split or not.
        seed: The random seed to use for selecting a subset of documents.
    """
    # build a translate map for single-char replacements
    translation_map = str.maketrans(
        {
            "“": '"',
            "”": '"',
            "…": "...",
        }
    )

    def clean_story(text: str) -> str:
        # 1) strip out all <newline> tags
        text = text.replace("<newline> ", "").replace("<newline>", "")
        # 2) normalize the two-char quotes
        text = text.replace("``", '"').replace("''", '"')
        # 3) translate curly quotes & ellipsis in one pass
        return text.translate(translation_map)

    def prepare_split(split):
        subset_size = train_subset_size if split == "train" else None
        corpus_split_path = make_corpus_split_path(corpus_path, split, subset_size)

        with open(raw_data_path / f"{split}.wp_target") as f:
            stories = [line.strip() for line in f.readlines()]

        empty_dir(corpus_split_path)
        (corpus_split_path / PATH_RAW_TEXT).mkdir(parents=True, exist_ok=True)

        if subset_size is not None:
            np.random.seed(seed)
            indices = np.random.permutation(len(stories))[:subset_size]
        else:
            indices = np.arange(len(stories))

        for i, idx in tqdm(
            enumerate(indices), total=len(indices), desc=f"Writing {split} corpus"
        ):
            filename = f"{i:06d}.txt"
            with open(corpus_split_path / PATH_RAW_TEXT / filename, "w") as f:
                f.write(clean_story(stories[idx]))

        print(f"Prepared {split} corpus of size {len(indices)} (no labels).")

    prepare_split("train")
    if use_test_split:
        prepare_split("test")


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
    model_configs: list[dict[str, any]],
    num_topics_list: list[int],
    seed_list: list[int],
    is_eval: bool = False,
) -> list[dict[str, any]]:
    """Augments the model configurations list to include a grid search over hyperparameters.

    Assumes the existing model configurations are the base configurations for the grid search, with 25 topics and seed 1.

    Args:
        model_configs (list[dict[str, any]]): The model configurations.
        num_topics_list (list[int]): The list of number of topics to use.
        seed_list (list[int]): The list of seeds to use.
        is_eval (bool): Whether the model configurations are for evaluation or not.

    Returns:
        list[dict[str, any]]: The augmented list of model configurations.
    """
    from copy import deepcopy

    augmented_model_configs = []

    for model_cf in model_configs:
        if is_eval:
            original_run_name = model_cf["run_name"]
        else:
            original_run_name = model_cf["training_args"]["run_name"]

        for num_topics in num_topics_list:
            new_run_name = original_run_name.replace("25t_", f"{num_topics}t_")

            for seed in seed_list:
                model_cf_copy = deepcopy(model_cf)

                if is_eval:
                    model_cf_copy["run_name"] = new_run_name.replace("_s1", f"_s{seed}")
                else:
                    model_cf_copy["training_args"]["run_name"] = new_run_name.replace(
                        "_s1", f"_s{seed}"
                    )
                    model_cf_copy["init_args"]["num_topics"] = num_topics
                    model_cf_copy["training_args"]["seed"] = seed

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


def get_coherence_npmi_inputs(
    model: "TopicModelABC", top_k: int, corpus_config: dict, metrics_config: dict
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gets the inputs for computing NPMI coherence.

    Args:
        model: The topic model instance.
        top_k: The number of top words to consider for each topic.
        corpus_config: The configuration dictionary for the corpus.
        metrics_config: The configuration dictionary for the metric.

    Returns:
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor]: A tuple containing:
            - topic_word_distributions: A tensor of shape [num_topics, vocab_size] with topic-word distributions. Not used for BERTopic and MBERTopic models.
            - counts_matrix: A tensor of shape [num_docs, vocab_size] with document-term counts.
            - top_word_indices: A tensor of shape [num_topics, top_k] with indices of the top words for each topic. Only used for BERTopic and MBERTopic models.
    """
    topic_word_distributions = model.predict_topic_vocab_distributions().cpu()

    if is_mechanistic_topic_model(model):
        corpus_path = (
            Path(corpus_config["corpus_base_path"]) / corpus_config["data_source"].name.lower()
        )
        corpus_dataset = CorpusDataset(
            make_corpus_split_path(corpus_path, "train", corpus_config["corpus_subset_size"])
        )
        feature_name = "sae_activations_sum_discrete"
        activations_kwargs = get_activations_kwargs(
            metrics_config["activations_config"],
            feature_name,
        )

        if corpus_config["soup_nuts_dir"] is not None:
            with open(Path(corpus_config["soup_nuts_dir"]) / "train.metadata.jsonl") as f:
                soup_nuts_filenames = [json.loads(line)["id"] for line in f]
            corpus_dataset.set_remap_index(soup_nuts_filenames)

        sae_activations_sum_discrete = SAEActivationsSumDiscrete(
            **activations_kwargs,
            quantile=metrics_config["discrete_quantile"],
        )
        dataset_with_feature = corpus_dataset.with_feature(
            feature_name, sae_activations_sum_discrete
        )
        dataset_with_feature.precompute_features()
        all_data = sae_activations_sum_discrete.read_batch_from_cache(
            range(len(dataset_with_feature))
        )
        counts_matrix = torch.stack(all_data)[:, model.feature_ids]
    elif corpus_config["soup_nuts_dir"] is not None:
        counts_matrix = torch.tensor(
            sp.load_npz(Path(corpus_config["soup_nuts_dir"]) / "train.dtm.npz").toarray()
        )
    else:
        raise ValueError("Currently only soup_nuts dtms are supported.")

    if isinstance(model, BERTopicModel) or isinstance(model, MBERTopicModel):
        top_word_indices = model.get_top_word_indices(top_k=top_k)
    else:
        top_word_indices = None

    return topic_word_distributions, counts_matrix, top_word_indices
