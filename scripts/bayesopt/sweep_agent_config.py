from pathlib import Path

import mechanistic_topic_models.features.sae_filtered_feature_ids as ffid
import mechanistic_topic_models.topic_models as tm

BASE_PATH = Path(__file__).resolve().parent.parent.parent
# BASE_PATH = Path("/proj/sml_waldorf/projects/mechanistic_topic_models/")
MODELS_PATH = BASE_PATH / "saved_models_bayesopt"


corpus_config = {
    "corpus_base_path": BASE_PATH / "data" / "corpus",
    "raw_data_base_path": BASE_PATH / "raw_data",
    "soup_nuts_base_dir": BASE_PATH / "data" / "soup_nuts",
}


model_configs = [
    {
        "model": tm.MalletLDABagOfFeaturesModel,
        "model_tag": "mallet_mechanistic",
        "init_args": {},
        "training_args": {
            "num_epochs": 2000,
            "num_workers": 10,
            "optimize_interval": 0,
            "transform_sae_activations_discrete": True,
            "discrete_quantile": 0.8,
        },
    },
    {
        "model": tm.SklearnLDABagOfFeaturesModel,
        "model_tag": "sklearn_mechanistic",
        "init_args": {},
        "training_args": {
            "num_epochs": 2000,
            "num_workers": 10,
            "early_stopping_min_delta": 1e-3,
            "early_stopping_eval_every": 5,
            "transform_sae_activations_discrete": True,
            "discrete_quantile": 0.8,
        },
    },
    {
        "model": tm.SAETMBernoulliModel,
        "model_tag": "saetm_bernoulli",
        "init_args": {
            "kl_weight": 1.0,
            "sample_beta": False,
            "use_sae_encoder": True,
            # New hparams
            "kl_warmup_period": 100,
            "use_xavier_init": True,
            "use_dvae_encoder_bn": True,
            "use_decoder_bn": True,
            "use_map_estimate_beta": True,
            "use_post_sae_scale": False,
        },
        "training_args": {
            "num_epochs": 3000,
            "batch_size": 1024,
            "early_stopping_patience": 200,
            "discrete_quantile": 0.8,
            "track_images_every": 0,
            "two_phase_training": True,
        },
    },
    {
        "model": tm.MFASTopic,
        "model_tag": "mfastopic",
        "init_args": {},
        "training_args": {
            "batch_size": None,
            "discrete_quantile": 0.8,
            "log_sinkhorn_metrics": True,  # Enable detailed Sinkhorn monitoring
        },
    },
    {
        "model": tm.MBERTopicModel,
        "model_tag": "mbertopic",
        "init_args": {},
        "training_args": {
            "discrete_quantile": 0.8,
        },
    },
    {
        "model": tm.MalletLDATopicModel,
        "model_tag": "mallet_lda",
        "init_args": {},
        "training_args": {
            "num_epochs": 2000,
            "num_workers": 10,
            "optimize_interval": 0,
        },
    },
    {
        "model": tm.SklearnLDATopicModel,
        "model_tag": "sklearn_lda",
        "init_args": {},
        "training_args": {
            "num_epochs": 2000,
            "num_workers": 10,
            "early_stopping_min_delta": 1e-3,
            "early_stopping_eval_every": 5,
        },
    },
    {
        "model": tm.BERTopicModel,
        "model_tag": "bertopic",
        "init_args": {
            "embedding_model": "all-mpnet-base-v2",
        },
        "training_args": {},
    },
    {
        "model": tm.EmbeddedTopicModel,
        "model_tag": "etm",
        "init_args": {
            "train_embeddings": False,
        },
        "training_args": {
            "num_epochs": 3000,
            "num_workers": 10,
            "batch_size": 1024,
            "early_stopping_patience": 200,
        },
    },
    {
        "model": tm.FASTopicModel,
        "model_tag": "fastopic",
        "init_args": {
            "doc_embed_model": "all-mpnet-base-v2",
        },
        "training_args": {},
    },
    {
        "model": tm.DirichletVAE,
        "model_tag": "dirichlet_vae",
        "init_args": {},
        "training_args": {
            "num_workers": 10,
            "batch_size": 1024,
            "early_stopping_patience": 200,
        },
    },
]


filtered_feature_ids_configs = [
    {
        "feature": ffid.SAEPrefilteredFeatureIds,
        "name": "llm_prefilter",
        "init_args": {},
    },
    {
        "feature": ffid.SAEFilteredFeatureIdsByFracNonzero,
        "name": "frac_nonzero",
        "init_args": {
            "threshold": 0.01,
        },
    },
    {
        "feature": ffid.SAEFilteredFeatureIdsByMaxDocumentFrequency,
        "name": "max_df",
        "init_args": {
            "max_df": 0.9,
            "min_value": 10,
        },
    },
]
