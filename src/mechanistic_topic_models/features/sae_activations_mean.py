import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from mechanistic_topic_models.dataset.h5_handler import (
    FixedLength1DTensorH5Reader,
    FixedLength1DTensorH5Writer,
)
from mechanistic_topic_models.features import BaseFeature, LLMActivations
from mechanistic_topic_models.features.constants import PATH_SAE_ACTIVATIONS_MEAN
from mechanistic_topic_models.utilities.sae_utilities import load_sparse_autoencoder
from mechanistic_topic_models.utilities.utils import (
    get_best_device,
    get_padded_and_mask,
    mean_with_padding,
    offload_from_gpu,
)


class SAEActivationsMean(BaseFeature):
    """
    Mean of SAE activations for each document.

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
        batch_size=2,
        device="auto",
    ):
        super().__init__()
        self.gemma_model_id = gemma_model_id
        self.hf_gemma_model_path = hf_gemma_model_path
        self.layer_id = layer_id
        self.output_type = output_type
        self.sae_id = sae_id
        self.hf_repo_id = hf_repo_id
        self.hf_filename = hf_filename

        self.batch_size = batch_size
        if device == "auto":
            device = get_best_device()
        self.device = device

    @property
    def feature_name(self):
        return "sae_activations_mean"

    @property
    def attributes_to_cache(self) -> list:
        return ["gemma_model_id", "sae_id"]

    def _read_batch_from_cache_remapped(self, indices):
        file_path = self.cache_path / PATH_SAE_ACTIVATIONS_MEAN
        with FixedLength1DTensorH5Reader(file_path) as reader:
            return [reader.read_data(idx) for idx in indices]

    # TODO: This is a temporary fix to get the lengths of the activations.
    def read_batch_and_lengths_from_cache(self, indices):
        if len(indices) == 0:
            return [], []

        if self.corpus_dataset.remap_index is not None:
            indices = self.corpus_dataset.remap_indices(indices)

        file_path = self.cache_path / PATH_SAE_ACTIVATIONS_MEAN

        with FixedLength1DTensorH5Reader(file_path) as reader:
            data, lengths = zip(
                *[reader.read_data(idx, return_lengths=True) for idx in indices]
            )
            return list(data), list(lengths)

    def _precompute(self):
        """
        Precompute and save SAE mean activations for the entire corpus.
        It will create large files.
        """
        file_path = self.cache_path / PATH_SAE_ACTIVATIONS_MEAN
        sae = load_sparse_autoencoder(self.hf_repo_id, self.hf_filename)
        sae = sae.to(self.device)
        sae.eval()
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
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=collate_fn,
        )
        pbar = tqdm(data_loader)
        pbar.set_description("Computing SAE activations mean")
        for batch in pbar:
            with torch.no_grad():
                llm_activations, padding_mask = batch
                llm_activations = llm_activations.half().to(self.device)
                sae_activations = sae.encode(llm_activations).cpu()
                padding_mask = padding_mask.cpu()
                # Remove the first token because the SAE was not trained on it
                sae_activations = sae_activations[:, 1:, :]
                lengths = padding_mask[:, 1:].sum(dim=1)
                padding_mask = padding_mask[:, 1:].unsqueeze(-1)
                mean_sae_activations = mean_with_padding(sae_activations, padding_mask, dim=1)

                with FixedLength1DTensorH5Writer(
                    file_path, tensor_length=mean_sae_activations.shape[1]
                ) as writer:
                    writer.write_data(mean_sae_activations, lengths)

        # Offload SAE from GPU after processing
        offload_from_gpu(sae)
