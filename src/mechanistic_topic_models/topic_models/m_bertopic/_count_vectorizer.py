import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer
from typing_extensions import override


class MBERTopicCountVectorizer(CountVectorizer):
    """
    Custom CountVectorizer wrapper for MBERTopic.
    """

    def __init__(
        self,
        counts: list[list[int]],
        feature_ids: list[int],
    ):
        self.counts = counts
        self.feature_ids = feature_ids

        self._counts = sp.csr_matrix(counts)
        self.vocabulary_ = [str(fid) for fid in feature_ids]

        super().__init__()

    @override
    def fit_transform(self, raw_documents, y=None) -> sp.csr_matrix:
        """
        Transform the raw documents into a document-term matrix.
        Called by BERTopic during training to obtain class counts for c-TF-IDF.

        Args:
            raw_documents (iterable): An iterable of raw "documents".
                Each document is assumed to be a stringified list of one or more indices.

        Returns:
            scipy.sparse.csr_matrix: Document-term matrix.
        """
        all_class_counts = []

        for raw_document in raw_documents:
            indices = [int(i) for i in raw_document.split()]
            class_counts = self._counts[indices, :].sum(axis=0)
            class_counts = sp.csr_matrix(class_counts)
            all_class_counts.append(class_counts)

        all_class_counts = sp.vstack(all_class_counts)
        return all_class_counts

    @override
    def transform(self, raw_documents) -> sp.csr_matrix:
        """
        Transform the raw documents into a document-term matrix.
        Called by BERTopic after training to extract representative documents for each topic.

        Args:
            raw_documents (iterable): An iterable of raw "documents".
                Each document is assumed to be a stringified integer representing an index.

        Returns:
            scipy.sparse.csr_matrix: Document-term matrix.
        """
        selected_indices = [int(i) for i in raw_documents]
        return self._counts[selected_indices, :]

    @override
    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        """Get output feature names for transformation.

        Args:
            input_features: array-like of str or None, default=None
                Not used, present here for API consistency by convention.

        Returns:
            feature_names_out : ndarray of str objects
                Transformed feature names.
        """
        return np.array(self.vocabulary_)

    @override
    def get_params(self, deep=True):
        """
        Get parameters for this estimator. Overridden to preserve compatibility with
        BERTopic's `save_tf_idf_config` method.

        Parameters
        ----------
        deep : bool, default=True
            If True, will return the parameters for this estimator and
            contained subobjects that are estimators.

        Returns
        -------
        params : dict
            Parameter names mapped to their values.
        """
        out = dict()
        for key in self._get_param_names():
            value = getattr(self, key)
            if deep and hasattr(value, "get_params") and not isinstance(value, type):
                deep_items = value.get_params().items()
                out.update((key + "__" + k, val) for k, val in deep_items)
            out[key] = value

        # Add dummy parameters to match BERTopic's expected format
        out["tokenizer"] = None
        out["preprocessor"] = None
        out["dtype"] = None
        out["analyzer"] = None

        return out
