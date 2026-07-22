from pathlib import Path
from typing import Sequence, Tuple, Union

import numpy as np
import torch

from mechanistic_topic_models.dataset.h5_handler._base_h5_reader import BaseH5Reader
from mechanistic_topic_models.dataset.h5_handler._base_h5_writer import BaseH5Writer

# name shared between reader and writer
TENSOR_DATASET_NAME = "data"
TENSOR_LENGTHS_NAME = "lengths"


class FixedLength1DTensorH5Reader(BaseH5Reader):
    """
    HDF5 reader for 1d tensors of fixed size for document representation.
    E.g. 1d tensors of shape (num_features) where num_features is fixed across documents, like bag-of-words.
    """

    def read_data(
        self, idx: int, return_lengths: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        dataset = self.hf[TENSOR_DATASET_NAME]
        if idx < 0 or idx >= dataset.shape[0]:
            raise IndexError(
                f"Index {idx} out of bounds for dataset of size {dataset.shape[0]}"
            )
        data = torch.tensor(dataset[idx])
        if return_lengths:
            lengths = torch.tensor(self.hf[TENSOR_LENGTHS_NAME][idx])
            return data, lengths
        return data


class FixedLength1DTensorH5Writer(BaseH5Writer):
    """
    HDF5 writer for 1D tensors of fixed size representing aggregated document features.
    For example, each row could be the mean of a variable-length sequence of features.
    The original lengths of the sequences (used to compute the aggregate) are recorded in a separate
    "lengths" dataset.
    """

    def __init__(self, h5_file_path: Path, tensor_length: int):
        super().__init__(h5_file_path)
        self.tensor_length = tensor_length

    def initialize_datasets(self):
        # Create dataset for the aggregated tensor data.
        self.hf.create_dataset(
            TENSOR_DATASET_NAME,
            shape=(0, self.tensor_length),  # Start with zero rows.
            maxshape=(None, self.tensor_length),  # Allow unlimited rows.
            dtype="float32",  # Fixed-length float32.
            chunks=(1, self.tensor_length),  # One entry per chunk.
        )
        # Create a separate dataset for storing the original sequence lengths.
        self.hf.create_dataset(
            TENSOR_LENGTHS_NAME,
            shape=(0,),  # Start with zero entries.
            maxshape=(None,),  # Allow unlimited rows.
            dtype="int32",  # Record lengths as integers.
            chunks=(1,),  # One length per chunk.
        )

    def write_data(
        self,
        data: Union[np.ndarray, torch.Tensor],
        lengths: Union[np.ndarray, torch.Tensor, Sequence[int]],
    ):
        """
        Write the aggregated tensor data along with the original lengths of each data row.

        Args:
            data: A 2D tensor (or array) of shape (batch_size, tensor_length) containing aggregated features.
            lengths: A 1D array-like of shape (batch_size,) containing the original length for each data row.
        """
        if data.shape[1] != self.tensor_length:
            raise ValueError("The data to write does not match the specified tensor length.")
        if data.shape[0] != len(lengths):
            raise ValueError("The number of lengths must match the number of data rows.")

        # Convert tensors to numpy arrays if needed.
        data = data.numpy() if isinstance(data, torch.Tensor) else data
        lengths = lengths.numpy() if isinstance(lengths, torch.Tensor) else np.array(lengths)

        tensor_dataset = self.hf[TENSOR_DATASET_NAME]
        lengths_dataset = self.hf[TENSOR_LENGTHS_NAME]
        current_size = tensor_dataset.shape[0]

        # Extend both datasets to accommodate the new data.
        tensor_dataset.resize(current_size + data.shape[0], axis=0)
        lengths_dataset.resize(current_size + data.shape[0], axis=0)

        # Write the aggregated tensor and the corresponding lengths.
        tensor_dataset[current_size:] = data
        lengths_dataset[current_size:] = lengths
