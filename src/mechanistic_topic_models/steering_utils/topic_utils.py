"""
Topic utilities for steering evaluation.

This module contains functions for working with topics and their features.
"""

from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from mechanistic_topic_models.dataset import CorpusDataset
from mechanistic_topic_models.steering_utils.data_prep_utils import (
    prepare_goemotions_corpus,
    prepare_news20_corpus,
    prepare_poemsum_corpus,
    prepare_wiki_or_bills_corpus,
)
from mechanistic_topic_models.topic_interpreters.topic_summarization import (
    summarize_topics_with_llm,
)
from mechanistic_topic_models.topic_models import (
    BagOfSAEFeaturesTopicModel,
    BERTopicModel,
    BetaBernoulliModel,
    DirichletVAE,
    EmbeddedTopicModel,
    MalletLDABagOfFeaturesModel,
    SklearnLDABagOfFeaturesModel,
)
from mechanistic_topic_models.topic_models.topic_model_abc import TopicModelABC
from mechanistic_topic_models.utilities import Corpus

# Model class mapping for the factory function
MODEL_CLASS_MAPPING = {
    "MalletLDABagOfFeaturesModel": MalletLDABagOfFeaturesModel,
    "SklearnLDABagOfFeaturesModel": SklearnLDABagOfFeaturesModel,
    "BERTopicModel": BERTopicModel,
    "BagOfSAEFeaturesTopicModel": BagOfSAEFeaturesTopicModel,
    "BetaBernoulliModel": BetaBernoulliModel,
    "DirichletVAE": DirichletVAE,
    "EmbeddedTopicModel": EmbeddedTopicModel,
}


def load_topic_model(model_path: str, model_name: str, model_class_name: str) -> TopicModelABC:
    """
    Load a topic model of the specified class type.

    Args:
        model_path: Path to the saved_models directory
        model_name: Name of the model folder (e.g., "mallet_mechanistic_wiki_100t_10l_disc_0.8q_4ke_15kv_mdf_s3")
        model_class_name: Name of the model class (e.g., "MalletLDABagOfFeaturesModel")

    Returns:
        Loaded topic model instance

    Raises:
        ValueError: If the model class name is not recognized
    """
    if model_class_name not in MODEL_CLASS_MAPPING:
        available_classes = list(MODEL_CLASS_MAPPING.keys())
        raise ValueError(
            f"Model class for steering not found '{model_class_name}'. Available classes: {available_classes}"
        )

    model_class = MODEL_CLASS_MAPPING[model_class_name]
    return model_class.load_checkpointed_model(Path(model_path), model_name)


def get_topic_summaries_batch(
    topic_ids: list, topic_descriptions: dict, topics_data: dict
) -> dict:
    """
    Get summaries for multiple topics at once by passing their feature descriptions to ChatGPT.

    Args:
        topic_ids: List of topic IDs to summarize
        topic_descriptions: Dictionary mapping topic IDs to feature descriptions
        topics_data: Dictionary containing topic feature IDs and magnitudes

    Returns:
        Dictionary mapping topic IDs to summaries
    """
    # Prepare feature descriptions for all topics
    all_feature_descriptions = []

    for topic_id in topic_ids:
        features_descs_for_this_topic = []
        for feature_id in topics_data[topic_id]["ids"]:
            features_descs_for_this_topic.append(topic_descriptions[feature_id.item()])
        all_feature_descriptions.append(features_descs_for_this_topic)

    # Use the topic summarization module to get summaries for all topics at once
    summaries = summarize_topics_with_llm(
        all_feature_descriptions,
        feature_type="feature",
        summary_length=25,
        summary_unit="words",
    )
    print("Summaries generated for all topics.")
    print("Summaries:", summaries)
    # Map topic IDs to summaries
    return {topic_id: summary for topic_id, summary in zip(topic_ids, summaries)}


def load_topics_data(
    topic_id: int, model_path: str, model_name: str, model_class_name: str, k: int = 20
) -> dict:
    """
    Returns the top K features for the specified topic.

    Args:
        topic_id: The index of the topic
        model_path: Path to the saved_models directory
        model_name: Name of the model folder
        model_class_name: Name of the model class
        k: Number of top features to return

    Returns:
        A dictionary mapping topic_id to feature IDs and relative magnitudes
    """
    model = load_topic_model(model_path, model_name, model_class_name)

    # Get the topic → word distribution matrix and pick the row for this topic
    topic_word_mat = model.predict_topic_vocab_distributions()
    topic_vec = topic_word_mat[topic_id]  # shape: (n_features,)

    # Find the top‐k indices in descending order
    desc_order = np.argsort(-topic_vec)  # indices that would sort topic_vec high → low
    topk_idxs = desc_order[:k]

    # Grab their IDs and magnitudes
    feature_ids = np.array(model.feature_ids)  # ensure numpy array for fancy‐indexing
    topk_feature_ids = feature_ids[topk_idxs]  # shape: (k,)
    topk_magnitudes = topic_vec[topk_idxs]  # shape: (k,)

    print(f"Top {k} feature ids for topic {topic_id}: {topk_feature_ids}")

    return {
        topic_id: {
            "ids": torch.tensor(topk_feature_ids),
            "rel_magnitudes": torch.tensor(topk_magnitudes),
        }
    }


def get_all_topic_ids(model_path: str, model_name: str, model_class_name: str) -> List[int]:
    """
    Get all topic IDs from the model.

    Args:
        model_path: Path to the saved_models directory
        model_name: Name of the model folder
        model_class_name: Name of the model class

    Returns:
        List of all topic IDs
    """
    model = load_topic_model(model_path, model_name, model_class_name)

    # Get the number of topics from the model
    num_topics = model.num_topics

    # Return a list of all topic IDs (0 to num_topics-1)
    return list(range(num_topics))


def gather_data(corpus_config: Dict[str, Any]) -> Path:
    """Preprocesses the corpus data and returns the corpus path.

    This function initializes the corpus dataset, performs preprocessing,
    and generates the required document features.

    Arguments:
        corpus_config (Dict[str, Any]): The corpus configuration.

    Returns:
        Path: The path to the preprocessed corpus.
    """
    data_source = corpus_config["data_source"]
    corpus_path = Path(corpus_config["corpus_base_path"]) / data_source.name.lower()
    corpus_path.mkdir(parents=True, exist_ok=True)

    if corpus_config["corpus_subset_size"] is not None:
        corpus_path = corpus_path / f"subset_{corpus_config['corpus_subset_size']}"
    else:
        corpus_path = corpus_path / "all"

    if data_source == Corpus.NEWS20:
        raw_data_path = None
    else:
        raw_data_path = Path(corpus_config["raw_data_base_path"]) / data_source.name.lower()
        if not raw_data_path.exists():
            raise ValueError(f"Raw data path {raw_data_path} does not exist.")

    if corpus_config["overwrite_existing"]:
        if data_source == Corpus.NEWS20:
            prepare_news20_corpus(
                corpus_path=corpus_path,
                subset_size=corpus_config["corpus_subset_size"],
                min_characters=corpus_config[Corpus.NEWS20]["min_characters"],
            )
        elif data_source == Corpus.BILLS or data_source == Corpus.WIKI:
            prepare_wiki_or_bills_corpus(
                corpus_path=corpus_path,
                data_source=data_source,
                raw_data_path=raw_data_path,
                subset_size=corpus_config["corpus_subset_size"],
            )
        elif data_source == Corpus.POEMSUM:
            prepare_poemsum_corpus(
                corpus_path=corpus_path,
                raw_data_path=raw_data_path,
                subset_size=corpus_config["corpus_subset_size"],
            )
        elif data_source == Corpus.GOEMOTIONS:
            prepare_goemotions_corpus(
                corpus_path=corpus_path,
                raw_data_path=raw_data_path,
                subset_size=corpus_config["corpus_subset_size"],
            )
        else:
            raise ValueError(f"Dataset {data_source.name.lower()} not recognized.")

    return corpus_path


def get_top_documents_for_topic(
    topic_id: int,
    model_path: str,
    model_name: str,
    model_class_name: str,
    topic_matrix_path: str,
    doc_indices_path: str,
    topic_keys_path: str,
    remapping_path: str,
    corpus_config: dict,
    k: int = 20,
    max_num_docs_per_topic: int = 10,
    threshold: float = 0.4,
    char_limit: int = None,
) -> List[str]:
    """
    Returns the top K documents that exhibit the specified topic.

    Args:
        topic_id: The index of the topic (column in the topic matrix)
        model_path: Path to the saved_models directory
        model_name: Name of the model folder
        model_class_name: Name of the model class
        k: Number of top documents to return
        topic_matrix_path: Path to the file containing the topic-document matrix
        doc_indices_path: Path to the file containing document indices
        topic_keys_path: Path to the file containing topic keys
        remapping_path: Path to the file containing document remapping
        corpus_config: Configuration for the corpus
        char_limit: Character limit for document truncation (None = use full document)

    Returns:
        A list of strings containing the top K documents for the specified topic
    """
    model = load_topic_model(model_path, model_name, model_class_name)
    doc_topics_mat = model.doc_topic_distributions

    topic_scores = list(
        zip([i for i in range(len(doc_topics_mat))], doc_topics_mat[:, topic_id])
    )

    # Sort documents by the topic score in descending order
    sorted_docs = sorted(topic_scores, key=lambda x: x[1], reverse=True)

    # Get the top documents based on a threshold
    thresholded_sorted_docs = [doc for doc in sorted_docs if doc[1] > threshold]
    # if there's less than max_num_docs_per_topic documents above the threshold, use the top K instead
    if len(thresholded_sorted_docs) >= max_num_docs_per_topic:
        sorted_docs = sorted_docs[:max_num_docs_per_topic]
    else:  # len(thresholded_sorted_docs) < k:
        sorted_docs = sorted_docs[:k]

    # Get the top K document indices
    top_k_indices = [int(doc_idx) for doc_idx, _ in sorted_docs]

    print("Top K document indices for topic {}: {}".format(topic_id, top_k_indices))

    # Load contents of remapping_path as a list with readlines
    with open(remapping_path, "r") as infile:
        remapping = infile.readlines()
    remapping = [line.strip() for line in remapping]

    # Prepare or retrieve the corpus
    corpus_path = gather_data(corpus_config)
    corpus_dataset = CorpusDataset(corpus_path)

    # Retrieve the actual document content
    top_k_docs = []
    for doc_idx in top_k_indices:
        # Find the document file
        doc = corpus_dataset.__getitem__(idx=doc_idx)

        # Apply character limit if specified
        if char_limit is None:
            top_k_docs.append(doc)  # Use full document
        else:
            top_k_docs.append(doc[0:char_limit])  # Truncate to char_limit

    return top_k_docs
