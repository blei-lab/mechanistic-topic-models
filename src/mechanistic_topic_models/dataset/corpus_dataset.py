import json
from pathlib import Path
from typing import Union

from torch.utils.data import Dataset

from mechanistic_topic_models.dataset.constants import PATH_INDEX, PATH_RAW_TEXT
from mechanistic_topic_models.dataset.corpus_dataset_with_features import (
    CorpusDatasetWithFeatures,
)


class CorpusDataset(Dataset):
    """
    Main dataset class for interacting with a text corpus.

    It can be augmented with additional document features using `with_features`.

    Args:
        corpus_path (str or Path): The path to the directory containing the corpus.
            The directory must contain a subdirectory named 'raw_text' containing the text
            documents, with one file per document.
        overwrite_index (bool): Whether to overwrite the index if it already exists.
    """

    def __init__(self, corpus_path: Union[str, Path], overwrite_index: bool = False):
        """
        The constructor for the CorpusDataset class.

        Args:
            corpus_path (str or Path): The path to the directory containing the corpus.
            overwrite_index (bool): Whether to overwrite the index if it already exists. (TODO: why is this needed?)
        Raises:
            ValueError: If the corpus path is not a directory
        """
        corpus_path = Path(corpus_path)
        self.corpus_path = corpus_path
        self.raw_text_path = corpus_path / PATH_RAW_TEXT
        self.index_path = corpus_path / PATH_INDEX
        self._check_folder_structure()

        self.index = None
        self._remap_index = None

        if (not self.index_path.exists()) or overwrite_index:
            print("Index path did not exist or is being overwritten. Creating index...")
            self._build_and_write_index()
        else:
            self._read_and_check_index()

    def with_feature(self, name, feature: "BaseFeature") -> "CorpusDatasetWithFeatures":
        """
        Returns a CorpusDatasetWithFeature object that includes the given feature.

        A distinct object is created to avoid modifying the original CorpusDataset
        object if it is given to multiple models, each requiring different features.

        Args:
            name: The name of the feature.
            feature: The feature to include.
        """
        new_dataset = CorpusDatasetWithFeatures(self)
        new_dataset.with_feature(name, feature)
        return new_dataset

    @property
    def remap_index(self) -> dict[int, int]:
        """
        The remap index maps symbolic indices to the true indices.

        For example, the corpus could have 100 documents, but a subset of 20 are used in the model. The remap index maps symbolic indices [0, 1, ... 19] to the original indices.
        """
        return self._remap_index

    def set_remap_index(self, filenames: list[str]) -> None:
        """
        Set the remap index for the dataset.

        Args:
            filenames: A list of ordered filenames to be used as the symbolic dataset.
        """
        inverted_index = {v: k for k, v in self.index.items()}
        self._remap_index = {}

        for i, filepath in enumerate(filenames):
            filename = Path(filepath).name
            if filename not in self.index.values():
                raise ValueError(
                    f"Filename {filename} not found in index. "
                    "Please ensure the filenames are correct."
                )
            self._remap_index[i] = inverted_index[filename]

        print(f"Set remap index, mapping {len(filenames)}/{len(self.index)} of the documents.")

    def remap_indices(self, indices: list[int]) -> list[int]:
        """
        Remaps the indices to the original index.

        Args:
            indices: A list of indices to be remapped.

        Returns:
            A list of remapped indices.
        """
        if self._remap_index is None:
            raise ValueError("Remap index is not set. Please set it before using this method.")
        return [self._remap_index[i] for i in indices]

    def _check_folder_structure(self):
        if not self.corpus_path.is_dir():
            raise ValueError(
                f"Corpus path must be a directory - the provided path is {self.corpus_path}"
            )
        if not self.raw_text_path.is_dir():
            raise ValueError(
                f"Corpus path must contain a 'raw_text' subdirectory containing the text documents"
                f" - the provided path is {self.raw_text_path}"
            )

    def _build_and_write_index(self):
        """
        Builds an index of all the corpus files in the `raw_text` directory.
        Assigns an index to each file in the directory (excluding hidden files).
        The order of the index is arbitrary and not guaranteed to be consistent across runs.
        """
        self.index = {}

        # build index from all files in the path:
        i = 0
        for file in self.raw_text_path.iterdir():
            if file.is_file() and not file.name.startswith("."):
                self.index[i] = file.name
                i += 1

        self._write_index()

    def _write_index(self):
        # write index to file
        with open(self.index_path, "w") as file:
            file.write(json.dumps(self.index, indent=4))

        # shared cluster: set permissions to read/write for all users
        self.index_path.chmod(0o666)

    def _read_and_check_index(self):
        self.index = {}
        with open(self.index_path, "r") as file:
            self.index = json.loads(file.read())

        self.index = {int(k): v for k, v in self.index.items()}

        # check if all files in the index exist
        for file_name in self.index.values():
            if not (self.raw_text_path / file_name).exists():
                raise ValueError(
                    f"File {file_name} in index does not exist. Check the {self.raw_text_path}"
                    f" directory or consider rebuilding the index."
                )

    def get_file_name(self, idx: int):
        if self._remap_index is not None:
            idx = self.remap_indices([idx])[0]

        return self.index[idx]

    def get_document_text(self, idx: int):
        file_name = self.get_file_name(idx)
        with open(self.raw_text_path / file_name, "r") as file:
            document = file.read()
        return document

    def __getitem__(self, idx: int):
        if self._remap_index is not None:
            idx = self.remap_indices([idx])[0]

        return self.get_document_text(idx)

    def __len__(self):
        if self._remap_index is not None:
            return len(self._remap_index)
        else:
            return len(self.index)
