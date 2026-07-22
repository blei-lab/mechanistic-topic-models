from typing import Union

import h5py
import numpy as np
import torch
from jaxtyping import Float

from mechanistic_topic_models.dataset.h5_handler._base_h5_reader import BaseH5Reader
from mechanistic_topic_models.dataset.h5_handler._base_h5_writer import BaseH5Writer

# names shared between reader and writer
SHAPE_DATASET_NAME = "shapes"
TENSOR_DATASET_NAME = "data"


class VariableLength2DTensorH5Reader(BaseH5Reader):
    """
    HDF5 reader for data with 2d tensors of variable size on the first dimension.
    E.g. 2d tensors of shape (num_tokens, num_features) where num_tokens varies across documents.
    """

    def read_data(self, idx: int) -> Float[torch.Tensor, "n_tokens n_features"]:
        tensor_dataset = self.hf[TENSOR_DATASET_NAME]
        shapes_dataset = self.hf[SHAPE_DATASET_NAME]

        flattened_data = tensor_dataset[idx]
        num_tokens, data_length = shapes_dataset[idx]

        doc_data = flattened_data.reshape(num_tokens, data_length)
        return torch.tensor(doc_data)


class VariableLength2DTensorH5Writer(BaseH5Writer):
    """
    HDF5 writer for data with 2d tensors of variable size on the first dimension.
    E.g. 2d tensors of shape (num_tokens, num_features) where num_tokens varies across documents.
    """

    def initialize_datasets(self):
        self.hf.create_dataset(
            TENSOR_DATASET_NAME,
            shape=(0,),  # Start with zero rows
            maxshape=(None,),  # Allow unlimited rows
            dtype=h5py.vlen_dtype(np.dtype(np.float32)),  # Variable-length float32
            chunks=(1,),  # Store one entry per chunk
        )
        self.hf.create_dataset(
            SHAPE_DATASET_NAME, shape=(0, 2), maxshape=(None, 2), dtype=np.int32
        )

    def write_data(
        self,
        data: Float[Union[np.ndarray, torch.Tensor], "batch_size n_tokens n_features"],
        padding_mask: Float[Union[np.ndarray, torch.Tensor], "batch_size n_tokens"],
    ):
        """
        Write data with variable shapes to the HDF5 file.

        Args:
            data (np.ndarray | torch.Tensor): The tensor to write.
            padding_mask (np.ndarray | torch.Tensor): The padding mask of the data.
        """
        tensor_dataset = self.hf[TENSOR_DATASET_NAME]
        shapes_dataset = self.hf[SHAPE_DATASET_NAME]

        data = data.numpy() if isinstance(data, torch.Tensor) else data
        padding_mask = (
            padding_mask.numpy() if isinstance(padding_mask, torch.Tensor) else padding_mask
        )
        current_size = tensor_dataset.shape[0]
        tensor_dataset.resize(current_size + len(data), axis=0)
        shapes_dataset.resize(shapes_dataset.shape[0] + len(data), axis=0)

        for idx, document_data in enumerate(data):
            # Remove padding using the mask

            document_data = document_data[padding_mask[idx] > 0]
            # Store flattened tensor
            tensor_dataset[current_size + idx] = document_data.flatten()
            # Store original shape
            shapes_dataset[current_size + idx] = document_data.shape
