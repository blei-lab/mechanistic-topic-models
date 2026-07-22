import json

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from mechanistic_topic_models.config import FEATURES_BASE_PATH, SAE_VOCABULARY_AUG_FILE_NAME
from mechanistic_topic_models.dataset.h5_handler import (
    FixedLength1DTensorH5Reader,
    FixedLength1DTensorH5Writer,
)
from mechanistic_topic_models.features import BaseFeature, LLMActivations
from mechanistic_topic_models.features.constants import PATH_SAE_ACTIVATIONS_SUM_DISCRETE
from mechanistic_topic_models.utilities.sae_utilities import load_sparse_autoencoder
from mechanistic_topic_models.utilities.utils import (
    get_best_device,
    get_padded_and_mask,
    offload_from_gpu,
)


class SAEActivationsSumDiscrete(BaseFeature):
    """
    SAE activations for each document. A transform is applied to the activations to make them discrete, then the sum of the activations is taken for each document.

    Args:
        batch_size (int): Batch size for computing SAE activations.
        device (str): Device to use for computing SAE activations.
            Default is "auto" to use the best available device.
    """

    def __init__(
        self,
        gemma_model_id: str,
        hf_gemma_model_path: str,
        layer_id: int,
        output_type: str,
        sae_id: str,
        hf_repo_id: str,
        hf_filename: str,
        batch_size=10,
        device="auto",
        quantile: float = 0.9,
        return_lengths: bool = False,
    ):
        super().__init__()
        self.gemma_model_id = gemma_model_id
        self.hf_gemma_model_path = hf_gemma_model_path
        self.layer_id = layer_id
        self.output_type = output_type
        self.sae_id = sae_id
        self.hf_repo_id = hf_repo_id
        self.hf_filename = hf_filename
        self.quantile = quantile

        self.batch_size = batch_size
        if device == "auto":
            device = get_best_device()

        self.device = device
        self.feature_descriptions_aug_path = (
            FEATURES_BASE_PATH / gemma_model_id / sae_id / SAE_VOCABULARY_AUG_FILE_NAME
        )
        self.return_lengths = return_lengths

    @property
    def feature_name(self):
        return "sae_activations_sum_discrete"

    @property
    def attributes_to_cache(self) -> list:
        return ["gemma_model_id", "sae_id", "quantile"]

    def _read_batch_from_cache_remapped(self, indices):
        sae_activations_path = self.cache_path / PATH_SAE_ACTIVATIONS_SUM_DISCRETE
        with FixedLength1DTensorH5Reader(sae_activations_path) as reader:
            return [
                reader.read_data(idx, return_lengths=self.return_lengths) for idx in indices
            ]

    def _precompute(self):
        """
        Precompute and save SAE activations for the entire corpus.
        It will create large files.
        """
        if not self.feature_descriptions_aug_path.exists():
            raise FileNotFoundError(
                f"Augmented feature descriptions not found at {self.feature_descriptions_aug_path}. Please manually run the relevant notebooks in `notebooks/sae_features_exploration/`."
            )

        file_path = self.cache_path / PATH_SAE_ACTIVATIONS_SUM_DISCRETE
        sae = load_sparse_autoencoder(self.hf_repo_id, self.hf_filename)
        sae = sae.to(self.device)
        sae.eval()

        with open(self.feature_descriptions_aug_path, "r") as file:
            features_aug = json.load(file)
            # We do this because there are sometimes a few missing features.
            feature_quantiles = torch.zeros(sae.d_sae).cpu()
            for feature in features_aug.values():
                feature_quantiles[feature["index"]] = feature[f"quantile_{self.quantile}"]

        llm_key = "llm"
        llm_activations = LLMActivations(
            self.gemma_model_id, self.hf_gemma_model_path, self.layer_id, self.output_type
        )
        corpus_dataset_with_llm = self.corpus_dataset.with_feature(llm_key, llm_activations)
        corpus_dataset_with_llm.precompute_features()

        def collate_fn(batch):
            return get_padded_and_mask([b[llm_key] for b in batch])

        data_loader = DataLoader(
            corpus_dataset_with_llm,
            # batch_size=self.batch_size,
            batch_size=1,
            shuffle=False,
            collate_fn=collate_fn,
        )
        pbar = tqdm(data_loader)
        pbar.set_description("Computing SAE activations")
        feature_quantiles = feature_quantiles.unsqueeze(0).unsqueeze(0)

        for batch in pbar:
            with torch.no_grad():
                llm_activations, _ = batch
                llm_activations = llm_activations.half().to(self.device)
                sae_activations = sae.encode(llm_activations).cpu()
                # Remove the first token because the SAE was not trained on it
                sae_activations = sae_activations[:, 1:, :]
                sae_activations_sum = torch.where(
                    sae_activations > feature_quantiles, 1, 0
                ).sum(dim=1)
                lengths = sae_activations_sum.sum(dim=-1)

                with FixedLength1DTensorH5Writer(file_path, sae.d_sae) as writer:
                    writer.write_data(sae_activations_sum, lengths)

        # Offload SAE from GPU after processing
        offload_from_gpu(sae)
