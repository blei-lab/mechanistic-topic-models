from abc import ABC, abstractmethod
from pathlib import Path

import h5py


class BaseH5Writer(ABC):
    """
    Base class for managing HDF5 write operations.

    Args:
        h5_file_path (Path): Path to the HDF5 file.
    """

    def __init__(self, h5_file_path: Path):
        self.h5_file_path = h5_file_path
        self.hf = None

    @abstractmethod
    def initialize_datasets(self):
        """
        Initialize the datasets in the HDF5 file.
        Should only be called if the datasets do not already exist.
        """
        pass

    def open(self):
        """
        Open the HDF5 file in append mode. Create if it doesn't exist.
        """
        exists = self.h5_file_path.exists()
        self.hf = h5py.File(self.h5_file_path, "a")
        if not exists:
            self.initialize_datasets()

    def close(self):
        """
        Close the HDF5 file.
        """
        if self.hf:
            self.hf.close()
            self.hf = None

    def __enter__(self):
        """
        Context manager entry point. Opens the HDF5 file.
        """
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """
        Context manager exit point. Ensures the HDF5 file is closed.
        """
        self.close()
