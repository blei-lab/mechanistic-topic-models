from typing import Any, Callable, List, Optional, Tuple, Union

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from torch.utils.data import Dataset as TorchDataset


def get_top_words(
    beta: np.ndarray, vocab: List[str], num_top_words: int, verbose: bool = False
) -> List[str]:
    """
    Extract top words for each topic based on the topic-word distribution matrix.

    Args:
        beta (np.ndarray): Topic-word distribution matrix. Shape: (num_topics, vocab_size)
        vocab (List[str]): List of vocabulary words
        num_top_words (int): Number of top words to extract per topic
        verbose (bool): Whether to print topics to console

    Returns:
        List[str]: List of strings, each containing space-separated top words for a topic
    """
    topic_str_list = list()
    for i, topic_dist in enumerate(beta):
        topic_words = np.array(vocab)[np.argsort(topic_dist)][: -(num_top_words + 1) : -1]
        topic_str = " ".join(topic_words)
        topic_str_list.append(topic_str)
        if verbose:
            print("Topic {}: {}".format(i, topic_str))

    return topic_str_list


class DocEmbedModel:
    """
    Document embedding model wrapper.

    This class provides a consistent interface for document embedding models,
    supporting both sentence-transformers models and custom embedding models.

    Args:
        model (Union[str, Callable]): Either a model name from sentence-transformers
                                     or a callable model with an encode method
        device (str): Device to run the model on ('cpu' or 'cuda')
        normalize_embeddings (bool): Whether to normalize embeddings to unit length
        verbose (bool): Whether to show progress bars during encoding
    """

    def __init__(
        self,
        model: Union[str, Callable] = "all-MiniLM-L6-v2",
        device: str = "cpu",
        normalize_embeddings: bool = False,
        verbose: bool = False,
    ):
        self.verbose = verbose
        self.normalize_embeddings = normalize_embeddings

        if isinstance(model, str):
            self.model = SentenceTransformer(model, device=device)
        else:
            self.model = model

    def encode(self, docs: List[str]) -> np.ndarray:
        """
        Encode documents into embeddings.

        Args:
            docs (List[str]): List of document texts to encode

        Returns:
            np.ndarray: Document embeddings. Shape: (len(docs), embedding_dim)
        """
        embeddings = self.model.encode(
            docs,
            show_progress_bar=self.verbose,
            normalize_embeddings=self.normalize_embeddings,
        )
        return embeddings


class DataIterator:
    """
    Iterator for batching document data during training.

    This class handles batching of bag-of-words representations and document
    embeddings, with support for low-memory operation.

    Args:
        bow (Union[np.ndarray, torch.Tensor]): Bag-of-words matrix.
                                              Shape: (n_docs, vocab_size)
        doc_embeddings (Union[np.ndarray, torch.Tensor]): Document embeddings.
                                                         Shape: (n_docs, embed_dim)
        batch_size (int): Size of batches to yield
        device (str): Device to load tensors to ('cpu' or 'cuda')
        low_memory (bool): If True, keep data on CPU and only move batches to device
        shuffle (bool): Whether to shuffle data before batching
    """

    def __init__(
        self,
        bow: Union[np.ndarray, torch.Tensor],
        doc_embeddings: Union[np.ndarray, torch.Tensor],
        batch_size: int,
        device: str,
        low_memory: bool = False,
        shuffle: bool = True,
    ):
        self.doc_embeddings = torch.tensor(doc_embeddings, dtype=torch.float32)
        self.low_memory = low_memory
        self.shuffle = shuffle
        self.batch_size = batch_size

        if low_memory:
            # Keep data on CPU if in low memory mode
            self.bow = bow
        else:
            # If memory is enough, convert to tensors and move to device
            self.bow = torch.tensor(bow.toarray(), dtype=torch.float32).to(device)
            self.doc_embeddings = self.doc_embeddings.to(device)

    def __iter__(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Iterate through batches of data.

        Yields:
            Tuple[torch.Tensor, torch.Tensor]:
                - batch_bow: Batch of bag-of-words vectors. Shape: (batch_size, vocab_size)
                - batch_doc_embed: Batch of document embeddings. Shape: (batch_size, embed_dim)
        """
        num_samples = self.bow.shape[0]
        indices = np.arange(num_samples)

        if self.shuffle:
            np.random.shuffle(indices)

        # Generate batches
        for start_idx in range(0, num_samples, self.batch_size):
            batch_indices = indices[start_idx : start_idx + self.batch_size]

            if self.low_memory:
                # Convert sparse matrix to dense tensor for the current batch
                batch_bow = torch.tensor(
                    self.bow[batch_indices].toarray(), dtype=torch.float32
                )
            else:
                # Extract batch from already converted tensor
                batch_bow = self.bow[batch_indices]

            batch_doc_embed = self.doc_embeddings[batch_indices]

            yield batch_bow, batch_doc_embed


class Dataset:
    """
    Dataset class for FASTopic model.

    This class handles preprocessing of documents, computing document embeddings,
    and creating data loaders for training.

    Args:
        docs (List[str]): List of document texts
        doc_embedder (Callable): Document embedding model
        preprocess (Callable): Preprocessing function or class
        batch_size (int): Batch size for training
        device (str): Device to load data to ('cpu' or 'cuda')
        low_memory (bool): If True, use low memory mode
        preset_doc_embeddings (Optional[np.ndarray]): Pre-computed document embeddings
    """

    def __init__(
        self,
        docs: List[str],
        doc_embedder: Callable,
        preprocess: Callable,
        batch_size: int = 200,
        device: str = "cpu",
        low_memory: bool = False,
        preset_doc_embeddings: Optional[np.ndarray] = None,
    ):
        # Preprocess documents to get bag-of-words and vocabulary
        rst = preprocess.preprocess(docs)
        self.train_bow = rst["train_bow"]  # Shape: (n_docs, vocab_size)
        self.vocab = rst["vocab"]  # List of vocabulary words

        self.vocab_size = len(self.vocab)

        # Get document embeddings
        if preset_doc_embeddings is None:
            self.doc_embeddings = doc_embedder.encode(docs)  # Shape: (n_docs, embed_dim)
        else:
            self.doc_embeddings = preset_doc_embeddings

        self.doc_embed_size = self.doc_embeddings.shape[1]

        # Create data loader
        self.dataloader = DataIterator(
            self.train_bow, self.doc_embeddings, batch_size, device, low_memory
        )


def check_fitted(model: Any) -> bool:
    """
    Check if the model has been fitted.

    Args:
        model: FASTopic model instance

    Returns:
        bool: True if the model has been fitted, False otherwise
    """
    return model.beta is not None


def assert_fitted(model: Any) -> None:
    """
    Assert that the model has been fitted.

    Args:
        model: FASTopic model instance

    Raises:
        ValueError: If the model has not been fitted
    """
    msg = "This %(name)s instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator."

    if not check_fitted(model):
        raise ValueError(msg % {"name": type(model).__name__})


class FastopicDataset(TorchDataset):
    """
    PyTorch Dataset for MFASTopic model.

    This dataset handles feature counts and document embeddings for training.
    Data is kept on CPU and only moved to the specified device when accessed.

    Args:
        feature_counts (torch.Tensor): Document-feature count matrix
        doc_embeddings (torch.Tensor): Document embeddings
    """

    def __init__(self, feature_counts: torch.Tensor, doc_embeddings: torch.Tensor):
        self.feature_counts = feature_counts
        self.doc_embeddings = doc_embeddings

    def __len__(self):
        return self.feature_counts.shape[0]

    def __getitem__(self, idx):
        return self.feature_counts[idx], self.doc_embeddings[idx]
