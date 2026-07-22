from typing_extensions import override

from mechanistic_topic_models.features import BaseFeature


class RawText(BaseFeature):
    """
    Raw text of each document.
    """

    @override
    def read_batch_from_cache(self, indices):
        return [self.corpus_dataset.get_document_text(idx) for idx in indices]

    def _read_batch_from_cache_remapped(self, indices):
        raise NotImplementedError(
            "This method should not be called. Use read_batch_from_cache instead."
        )

    @property
    def feature_name(self):
        return "raw_text"

    @property
    def attributes_to_cache(self) -> list:
        return []

    def _precompute(self):
        """
        Raw text does not need to be precomputed.
        """
        pass
