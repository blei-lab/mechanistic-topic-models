import time
from typing import Dict, Optional

import torch
from torch import nn

from ._embedding_modes import EmbeddingModeBase
from ._ETP import ETP
from .logging_utils import get_logger

# Set up logger
logger = get_logger("MFASTopic.fastopic", "WARNING")


class fastopic(nn.Module):
    """
    This module implements the core FASTopic model which uses optimal transport
    to align document embeddings with topic embeddings, and topic embeddings with
    word embeddings. The model learns topic and word embeddings that minimize
    transport costs while maintaining semantic relationships.

    Args:
        num_topics (int): Number of topics to learn
        embedding_mode (EmbeddingModeBase): The embedding mode that defines how embeddings
                                           are initialized and how distances are computed
        theta_temp (float): Temperature parameter for softmax when computing document-topic
                           distributions during inference
        DT_alpha (float): Regularization parameter for document-topic transport plan
        TW_alpha (float): Regularization parameter for topic-word transport plan
    """

    def __init__(
        self,
        num_topics: int,
        embedding_mode: EmbeddingModeBase,
        theta_temp: float = 1.0,
        DT_alpha: float = 0.001,
        TW_alpha: float = 0.001,
        sinkhorn_stop_threshold: float = 1e-4,
    ):
        super().__init__()

        self.num_topics = num_topics
        self.embedding_mode = embedding_mode
        self.DT_alpha = DT_alpha
        self.TW_alpha = TW_alpha
        self.theta_temp = theta_temp
        self.sinkhorn_stop_threshold = sinkhorn_stop_threshold

        self.epsilon = 1e-12  # Small constant to prevent numerical issues

    def init(
        self,
        vocab_size: int,
        embed_size: int,
        log_sinkhorn_metrics: bool = False,
    ):
        """
        Initialize model parameters using the embedding mode.

        Args:
            vocab_size (int): Size of the vocabulary
            embed_size (int): Dimension of the embedding vectors
        """
        logger.info(
            f"Initializing fastopic model with vocab_size={vocab_size}, embed_size={embed_size}"
        )

        # Initialize parameters using embedding mode
        parameters = self.embedding_mode.init_parameters(
            self.num_topics, vocab_size, embed_size
        )

        logger.debug("Setting model parameters from embedding mode")

        # Set parameters as nn.Parameter or buffer based on learnable flag
        self.topic_embeddings = nn.Parameter(parameters["topic_embeddings"])
        self.topic_weights = nn.Parameter(parameters["topic_weights"])

        if parameters["word_embeddings_learnable"]:
            self.word_embeddings = nn.Parameter(parameters["word_embeddings"])
        else:
            self.register_buffer("word_embeddings", parameters["word_embeddings"])

        self.word_weights = nn.Parameter(parameters["word_weights"])

        # Initialize Entropic Transport Plan modules
        logger.debug(
            f"Initializing ETP modules with DT_alpha={self.DT_alpha}, TW_alpha={self.TW_alpha}, stopThr={self.sinkhorn_stop_threshold}"
        )
        self.DT_ETP = ETP(
            self.DT_alpha,
            init_b_dist=self.topic_weights,
            stopThr=self.sinkhorn_stop_threshold,
            log_metrics=log_sinkhorn_metrics,
            metric_prefix="DT/",
        )
        self.TW_ETP = ETP(
            self.TW_alpha,
            init_b_dist=self.word_weights,
            stopThr=self.sinkhorn_stop_threshold,
            log_metrics=log_sinkhorn_metrics,
            metric_prefix="TW/",
        )

    def get_transp_DT(self, doc_embeddings: torch.Tensor) -> torch.Tensor:
        """
        Get the document-topic transport plan.

        Args:
            doc_embeddings (torch.Tensor): Document embeddings. Shape: (n_docs, embed_dim)

        Returns:
            numpy.ndarray: Document-topic transport plan. Shape: (n_docs, num_topics)
        """
        topic_embeddings = self.topic_embeddings.detach().to(doc_embeddings.device)

        # Prepare embeddings using the embedding mode
        prepared_doc_embeddings = self.embedding_mode.prepare_doc_embeddings(doc_embeddings)
        prepared_topic_embeddings = self.embedding_mode.prepare_topic_embeddings(
            topic_embeddings
        )

        distance_matrix = self.embedding_mode.compute_distance(
            prepared_doc_embeddings, prepared_topic_embeddings
        )
        _, transp = self.DT_ETP(distance_matrix)

        return transp.detach().cpu().numpy()

    def get_beta(self) -> torch.Tensor:
        """
        Get the topic-word distribution matrix (beta).

        Returns:
            torch.Tensor: Topic-word distribution matrix. Shape: (num_topics, vocab_size)
        """
        # Prepare embeddings using the embedding mode
        prepared_topic_embeddings = self.embedding_mode.prepare_topic_embeddings(
            self.topic_embeddings
        )
        prepared_word_embeddings = self.embedding_mode.prepare_word_embeddings(
            self.word_embeddings
        )

        distance_matrix = self.embedding_mode.compute_distance(
            prepared_topic_embeddings, prepared_word_embeddings
        )
        _, transp_TW = self.TW_ETP(distance_matrix)
        # Use transport plan as beta
        beta = transp_TW * transp_TW.shape[0]

        return beta

    def get_theta(
        self, doc_embeddings: torch.Tensor, train_doc_embeddings: torch.Tensor
    ) -> torch.Tensor:
        """
        Get the document-topic distribution matrix (theta) for inference.

        This method computes document-topic distributions using a softmax over
        negative distances between document and topic embeddings.

        Args:
            doc_embeddings (torch.Tensor): Document embeddings. Shape: (n_docs, embed_dim)
            train_doc_embeddings (torch.Tensor): Training document embeddings.
                                                Shape: (n_train_docs, embed_dim)

        Returns:
            torch.Tensor: Document-topic distribution matrix. Shape: (n_docs, num_topics)
        """
        topic_embeddings = self.topic_embeddings.detach().to(doc_embeddings.device)

        # Prepare embeddings using the embedding mode
        prepared_doc_embeddings = self.embedding_mode.prepare_doc_embeddings(doc_embeddings)
        prepared_train_doc_embeddings = self.embedding_mode.prepare_doc_embeddings(
            train_doc_embeddings
        )
        prepared_topic_embeddings = self.embedding_mode.prepare_topic_embeddings(
            topic_embeddings
        )

        # Compute pairwise distances using embedding mode
        dist = self.embedding_mode.compute_distance(
            prepared_doc_embeddings, prepared_topic_embeddings
        )
        train_dist = self.embedding_mode.compute_distance(
            prepared_train_doc_embeddings, prepared_topic_embeddings
        )

        # Apply softmax with temperature
        exp_dist = torch.exp(-dist / self.theta_temp)
        exp_train_dist = torch.exp(-train_dist / self.theta_temp)

        # Normalize to get document-topic distributions
        theta = exp_dist / (exp_train_dist.sum(0))
        theta = theta / theta.sum(1, keepdim=True)

        return theta

    def forward(
        self,
        train_bow: torch.Tensor,
        doc_embeddings: torch.Tensor,
        training_step: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass for training the FASTopic model.

        This method computes:
        1. Document-topic transport plan using ETP
        2. Topic-word transport plan using ETP
        3. Reconstructed document-word distributions
        4. Loss based on reconstruction and transport costs

        Args:
            train_bow (torch.Tensor): Bag-of-words representation of documents.
                                     Shape: (batch_size, vocab_size)
            doc_embeddings (torch.Tensor): Document embeddings.
                                          Shape: (batch_size, embed_dim)

        Returns:
            Dict[str, torch.Tensor]: Dictionary containing the loss and timing information
        """
        # Prepare embeddings using the embedding mode
        prepared_doc_embeddings = self.embedding_mode.prepare_doc_embeddings(doc_embeddings)
        prepared_topic_embeddings = self.embedding_mode.prepare_topic_embeddings(
            self.topic_embeddings
        )
        prepared_word_embeddings = self.embedding_mode.prepare_word_embeddings(
            self.word_embeddings
        )

        # Compute document-topic transport plan and loss
        logger.debug("Computing document-topic transport plan")
        start_time_DT = time.time()
        dt_distance_matrix = self.embedding_mode.compute_distance(
            prepared_doc_embeddings, prepared_topic_embeddings
        )
        loss_DT, transp_DT = self.DT_ETP(dt_distance_matrix, training_step)
        time_DT = time.time() - start_time_DT

        # Compute topic-word transport plan and loss
        logger.debug("Computing topic-word transport plan")
        start_time_TW = time.time()
        tw_distance_matrix = self.embedding_mode.compute_distance(
            prepared_topic_embeddings, prepared_word_embeddings
        )
        loss_TW, transp_TW = self.TW_ETP(tw_distance_matrix, training_step)
        time_TW = time.time() - start_time_TW

        # Total Entropic Transport Plan loss
        loss_ETP = loss_DT + loss_TW
        logger.debug(
            f"ETP losses - DT: {loss_DT:.4f}, TW: {loss_TW:.4f}, Total: {loss_ETP:.4f}"
        )

        # Scale transport plans to get document-topic and topic-word distributions
        theta = transp_DT * transp_DT.shape[0]  # Shape: (batch_size, num_topics)
        beta = transp_TW * transp_TW.shape[0]  # Shape: (num_topics, vocab_size)

        # Dual Semantic-relation Reconstruction (DSR)
        start_time_DSR = time.time()
        recon = torch.matmul(theta, beta)  # Shape: (batch_size, vocab_size)
        loss_DSR = -(train_bow * (recon + self.epsilon).log()).sum(axis=1).mean()
        time_DSR = time.time() - start_time_DSR
        logger.debug(f"DSR loss: {loss_DSR:.4f}")

        # Total loss
        loss = loss_DSR + loss_ETP
        logger.debug(f"Total loss: {loss:.4f}")

        rst_dict = {
            "loss": loss,
            "loss_DSR": loss_DSR,
            "loss_DT": loss_DT,
            "loss_TW": loss_TW,
            "time_DSR": torch.tensor(time_DSR, device=loss.device),
            "time_DT": torch.tensor(time_DT, device=loss.device),
            "time_TW": torch.tensor(time_TW, device=loss.device),
        }

        return rst_dict
