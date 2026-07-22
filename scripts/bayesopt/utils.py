from pathlib import Path
from typing import Tuple

import torch
from scipy import sparse as sp

from mechanistic_topic_models.dataset import CorpusDataset
from mechanistic_topic_models.features import SAEActivationsSumDiscrete
from mechanistic_topic_models.topic_models import BERTopicModel, MBERTopicModel
from mechanistic_topic_models.utilities import is_mechanistic_topic_model
from mechanistic_topic_models.utilities.model_utilities import get_activations_kwargs

init_param_names = {
    "num_topics",
    "umap_num_neighbors",
    "umap_num_components",
    "min_topic_size",
    "alpha",
    "beta",
    "DT_alpha",
    "TW_alpha",
    "sinkhorn_stop_threshold",
    "continuous_use_counts_for_embeddings",
    "continuous_use_sentence_embeddings",
    "dropout",
    "decoder_dropout",
}

training_param_names = {
    "lr",
    "learning_rate",
    "warm_up_period",
    "use_rsvi",
    "wdecay",
    "weight_decay",
    "scheduler_type",
    "two_phase_training",
    "use_document_completion_valid",
    "num_epochs",
    "num_steps",
    "optimize_interval",
    "use_symmetric_alpha",
}


def display_alignment_metrics(metrics: dict[str, tuple[float]]) -> None:
    """Convenience function copied from scripts.utils."""
    for metric_name, (average_value, std_value) in metrics.items():
        label = metric_name.replace("_", " ").capitalize()
        # TODO: Hardcode for now, to keep consistency with w&b logging.
        if label == "Normalized mutual info score":
            label = "Mutual info score"
        print(f"{label:24} {average_value:0.3f} ({std_value:0.2f})")


def get_coherence_npmi_inputs(
    model: "TopicModelABC",
    top_k: int,
    corpus_dataset: CorpusDataset,
    soup_nuts_dir: Path,
    activations_config: dict[str, any],
    discrete_quantile: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    topic_word_distributions = model.predict_topic_vocab_distributions().cpu()

    if is_mechanistic_topic_model(model):
        feature_name = "sae_activations_sum_discrete"
        activations_kwargs = get_activations_kwargs(activations_config, feature_name)

        sae_activations_sum_discrete = SAEActivationsSumDiscrete(
            **activations_kwargs,
            quantile=discrete_quantile,
        )
        dataset_with_feature = corpus_dataset.with_feature(
            feature_name, sae_activations_sum_discrete
        )
        dataset_with_feature.precompute_features()
        all_data = sae_activations_sum_discrete.read_batch_from_cache(
            range(len(dataset_with_feature))
        )
        counts_matrix = torch.stack(all_data)[:, model.feature_ids]
    else:
        counts_matrix = torch.tensor(sp.load_npz(soup_nuts_dir / "train.dtm.npz").toarray())

    if isinstance(model, BERTopicModel) or isinstance(model, MBERTopicModel):
        top_word_indices = model.get_top_word_indices(top_k=top_k)
    else:
        top_word_indices = None

    return topic_word_distributions, counts_matrix, top_word_indices
