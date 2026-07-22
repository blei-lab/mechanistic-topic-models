import json

from typing_extensions import override

from mechanistic_topic_models.features import BaseFeature
from mechanistic_topic_models.features.constants import PATH_LABELS


class Labels(BaseFeature):
    """
    The corpus directory should contain a `labels` folder with either:
       a) a .labels.json file
       b) if there are multiple label identifiers, subfolders called `identifier_{label_identifier}`, each containing a .labels.json file.
    """

    def __init__(self, identifier: str = None):
        super().__init__()
        self.identifier = identifier
        self.labels = None

    @property
    def attributes_to_cache(self) -> list:
        return [] if self.identifier is None else ["identifier"]

    @property
    def feature_name(self):
        return "labels"

    @override
    def read_batch_from_cache(self, indices):
        if self.labels is None:
            self._precompute()
        return [self.labels[self.corpus_dataset.get_file_name(idx)] for idx in indices]

    def _read_batch_from_cache_remapped(self, indices):
        raise NotImplementedError(
            "This method should not be called. Use read_batch_from_cache instead."
        )

    def _precompute(self):
        """
        Labels do not need to be precomputed. They are just loaded for fast access later.
        """
        if not (self.cache_path / PATH_LABELS).exists():
            raise ValueError(
                f"The dataset does not have a {PATH_LABELS} file for label identifier {self.identifier}."
            )
        with open(self.cache_path / PATH_LABELS) as f:
            self.labels = json.load(f)
