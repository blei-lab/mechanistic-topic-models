from torch.utils.data import DataLoader

from mechanistic_topic_models.dataset.h5_handler import VariableLength2DTensorH5Reader
from mechanistic_topic_models.features._base_feature import BaseFeature
from mechanistic_topic_models.features.constants import PATH_LLM_ACTIVATIONS
from mechanistic_topic_models.utilities.llm_utilities import (
    compute_and_save_llm_activations_in_batches,
)


class LLMActivations(BaseFeature):
    """
    LLM activations for each document.
    """

    def __init__(
        self,
        gemma_model_id: str,
        hf_gemma_model_path: str,
        layer_id: int,
        output_type: str,
        batch_size: int = 1,
    ):
        super().__init__()
        self.gemma_model_id = gemma_model_id
        self.hf_gemma_model_path = hf_gemma_model_path
        self.layer_id = layer_id
        self.output_type = output_type
        self.batch_size = batch_size

    @property
    def feature_name(self):
        return "llm_activations"

    @property
    def attributes_to_cache(self) -> list:
        return ["gemma_model_id", "layer_id", "output_type"]

    def _read_batch_from_cache_remapped(self, indices):
        llm_activations_path = self.cache_path / PATH_LLM_ACTIVATIONS
        with VariableLength2DTensorH5Reader(llm_activations_path) as reader:
            return [reader.read_data(idx) for idx in indices]

    def _precompute(self):
        data_loader = DataLoader(
            self.corpus_dataset,
            batch_size=self.batch_size,
            shuffle=False,
        )
        compute_and_save_llm_activations_in_batches(
            self.hf_gemma_model_path,
            self.layer_id,
            self.output_type,
            data_loader,
            self.cache_path / PATH_LLM_ACTIVATIONS,
        )
