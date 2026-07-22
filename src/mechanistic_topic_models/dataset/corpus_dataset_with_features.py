from torch.utils.data import Dataset


class CorpusDatasetWithFeatures(Dataset):
    """
    Dataset returning a dictionary of the requested features for each document.
    The keys are the feature names.
    """

    def __init__(self, corpus_dataset):
        self.corpus_dataset = corpus_dataset
        self.features = {}

    def __len__(self):
        return len(self.corpus_dataset)

    def __getitem__(self, idx):
        return {key: feature[idx] for key, feature in self.features.items()}

    @property
    def remap_index(self):
        return self.corpus_dataset.remap_index

    def precompute_features(self):
        for feature in self.features.values():
            feature.bind_to_corpus_dataset(self.corpus_dataset)
            feature.precompute_if_not_cached()

    def with_feature(self, name, feature: "BaseFeature") -> "CorpusDatasetWithFeatures":
        self.features[name] = feature
        return self
