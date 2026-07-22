"""Configuration for steering evaluation, model, and corpus.

All parameters for model, corpus, and evaluation are collected here for
centralized management and reproducibility.
"""

from pathlib import Path

from mechanistic_topic_models.utilities import Corpus

DATASET_TO_USE = Corpus.WIKI


DATA_TO_PROMPT_START_CONFIG = {
    Corpus.NEWS20: "A news article about",
    Corpus.WIKI: "A wikipedia article about",
    Corpus.BILLS: "A bill about",
    Corpus.POEMSUM: "A poem about",
    Corpus.GOEMOTIONS: "A comment on a social media post about",
}


STEERING_CONFIG = {
    # Model configuration
    "gemma_model_id": "gemma-2-9b",
    "hf_gemma_model_path": "google/gemma-2-9b",
    "layer_id": 10,
    "average_l0": 113,
    "output_type": "res",
    "num_features": "16k",
    "sae_id": "10-gemmascope-res-16k",
    "hf_repo_id": "google/gemma-scope-9b-pt-res",
    "hf_filename": "layer_10/width_16k/average_l0_113/params.npz",
    # Corpus configuration
    "corpus_base_path": str(Path(__file__).parent.parent.parent / "data" / "corpus"),
    "raw_data_base_path": str(Path(__file__).parent.parent.parent / "raw_data"),
    "data_source": DATASET_TO_USE,
    "use_labels": True,
    "label_identifier": "subcategory",
    "corpus_subset_size": None,  # if None, use all documents
    "overwrite_existing": False,
    Corpus.NEWS20: {
        "min_characters": 20,
    },
    # Evaluation defaults
    "default_magnitudes": [10, 20, 40, 60, 80],
    "default_logprob_magnitudes": list(range(0, 50, 10)),
    "default_trials": 3,
    "default_max_workers": 42,
    "default_results_folder": "steering_evaluation_results",
    "default_temp_results_folder": "temp_steering_results",
    "default_log_prob_graphs": True,
    "default_intermediate_vectors": True,
    "default_documents": None,
    "default_pairwise": False,
    "default_save_generations": True,
    "default_prompt_template": DATA_TO_PROMPT_START_CONFIG[DATASET_TO_USE],
    "default_model_folder": "mallet_mechanistic_wiki_100t_10l_disc_0.8q_4ke_15kv_mdf_s3",
    "default_model_class": "MalletLDABagOfFeaturesModel",
    # Batch size configuration
    "default_generation_batch_size": 1,
    "default_logprob_batch_size": 32,
    # Text generation configuration
    "default_max_new_tokens": 50,
    "default_steered_temperature": 0.1,
    "default_control_temperature": 0.8,
    "default_evaluation_temperature": 0.2,
    # Topic and document configuration
    "default_top_features_per_topic": 10,
    "default_documents_per_topic_logprob": 3,
    # Document truncation configuration
    "default_document_char_limit": 150,  # Character limit for document truncation (None = use full document)
    # Feature ablation configuration
    "default_ablate_individual_features": False,  # Whether to ablate individual features vs single direction
    # Steering vector configuration
    "default_uniform_steering_vector": False,  # Whether to use uniform steering vectors (True) or topic model proportions (False)
    # Perplexity analysis configuration
    "default_run_perplexity_analysis": True,  # Whether to run perplexity analysis automatically
    "default_perplexity_batch_size": 32,  # Batch size for perplexity calculation
}
