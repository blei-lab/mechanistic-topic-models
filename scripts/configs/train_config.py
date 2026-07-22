import mechanistic_topic_models.features.sae_filtered_feature_ids as ffid
import mechanistic_topic_models.topic_models as tm
from mechanistic_topic_models.config import BASE_PATH
from mechanistic_topic_models.utilities import Corpus, build_activations_config

"""
This file specifies the model training configurations.
"""

corpus_config = {
    "corpus_base_path": BASE_PATH / "data" / "corpus",
    "raw_data_base_path": BASE_PATH / "raw_data",
    "soup_nuts_base_dir": None,
    "data_source": Corpus.NEWS20,
    "use_labels": True,
    "label_identifier": None,
    "corpus_subset_size": None,  # if None, use all documents
    "overwrite_existing": True,
    # Dataset-specific configurations
    Corpus.NEWS20: {
        "min_characters": 20,
    },
}

activations_config = build_activations_config(
    layer_id=10,
    average_l0=113,
    output_type="res",
    num_features="16k",
)

model_configs = [
    # {
    #    "model": tm.MalletLDABagOfFeaturesModel,
    #    "model_tag": "mallet_mechanistic",
    #    "use_train_checkpointing": False,
    #    "init_args": {
    #        "num_topics": 100,
    #    },
    #    "training_args": {
    #        "num_epochs": 2000,
    #        "num_workers": 10,
    #        "transform_sae_activations_discrete": True,
    #        "discrete_quantile": 0.8,
    #        "run_name": f"{corpus_config['data_source'].name.lower()}_100t_2ke",
    #    },
    # },
    {
        "model": tm.SklearnLDABagOfFeaturesModel,
        "model_tag": "sklearn_mechanistic",
        "use_train_checkpointing": False,
        "init_args": {
            "num_topics": 100,
        },
        "training_args": {
            "num_epochs": 2000,
            "num_workers": 10,
            "early_stopping_min_delta": 1e-3,
            "transform_sae_activations_discrete": True,
            "discrete_quantile": 0.8,
            "run_name": f"{corpus_config['data_source'].name.lower()}_100t_2ke",
        },
    },
    # {
    #    "model": tm.SAETMBernoulliModel,
    #    "model_tag": "saetm_bernoulli",
    #    "use_train_checkpointing": False,
    #    "init_args": {
    #        "num_topics": 100,
    #        "dropout": 0.1,
    #        "decoder_dropout": 0.025,
    #        "kl_weight": 1.0,
    #        "sample_beta": False,
    #        "use_sae_encoder": True,
    #        # New hparams
    #        "kl_warmup_period": 100,
    #        "use_xavier_init": True,
    #        "use_dvae_encoder_bn": True,
    #        "use_decoder_bn": True,
    #        "use_map_estimate_beta": True,
    #        "use_post_sae_scale": False,
    #    },
    #    "training_args": {
    #        "num_epochs": 3000,
    #        "batch_size": 1024,
    #        "learning_rate": 0.005,
    #        "scheduler_type": "cosine",
    #        "weight_decay": 1e-6,
    #        "early_stopping_patience": 200,
    #        "discrete_quantile": 0.8,
    #        "two_phase_training": True,
    #        "track_images_every": 0,
    #        "run_name": f"{corpus_config['data_source'].name.lower()}_100t_3ke",
    #    },
    # },
    # {
    #    "model": tm.MFASTopic,
    #    "model_tag": "mfastopic",
    #    "use_train_checkpointing": False,
    #    "init_args": {
    #        "num_topics": 100,
    #    },
    #    "training_args": {
    #        "num_steps": 200,
    #        "batch_size": 10_000,
    #        "discrete_quantile": 0.8,
    #        "log_sinkhorn_metrics": True,  # Enable detailed Sinkhorn monitoring
    #        "run_name": f"{corpus_config['data_source'].name.lower()}_100t_200s",
    #    },
    # },
    # {
    #     "model": tm.MBERTopicModel,
    #     "model_tag": "mbertopic",
    #     "use_train_checkpointing": False,
    #     "init_args": {
    #         "num_topics": 100,
    #     },
    #     "training_args": {
    #         "discrete_quantile": 0.8,
    #         "run_name": f"{corpus_config['data_source'].name.lower()}_100t",
    #     },
    # },
    # {
    #    "model": tm.MalletLDATopicModel,
    #    "model_tag": "mallet_lda",
    #    "use_train_checkpointing": False,
    #    "init_args": {
    #        "num_topics": 100,
    #    },
    #    "training_args": {
    #        "num_epochs": 2000,
    #        "num_workers": 10,
    #        "run_name": f"{corpus_config['data_source'].name.lower()}_100t_2ke",
    #    },
    # },
    # {
    #     "model": tm.SklearnLDATopicModel,
    #     "model_tag": "sklearn_lda",
    #     "use_train_checkpointing": False,
    #     "init_args": {
    #         "num_topics": 100,
    #     },
    #     "training_args": {
    #         "num_epochs": 2000,
    #         "num_workers": 10,
    #         "early_stopping_min_delta": 1e-3,
    #         "run_name": f"{corpus_config['data_source'].name.lower()}_100t_2ke",
    #     },
    # },
    # {
    #    "model": tm.BERTopicModel,
    #    "model_tag": "bertopic",
    #    "use_train_checkpointing": False,
    #    "init_args": {
    #        "num_topics": 100,
    #        "top_n_words": 25,
    #        "embedding_model": "all-mpnet-base-v2",
    #    },
    #    "training_args": {
    #        "run_name": f"{corpus_config['data_source'].name.lower()}_100t",
    #    },
    # },
    # {
    #    "model": tm.EmbeddedTopicModel,
    #    "model_tag": "etm",
    #    "use_train_checkpointing": False,
    #    "init_args": {
    #        "num_topics": 100,
    #        "train_embeddings": False,
    #    },
    #    "training_args": {
    #        "num_workers": 10,
    #        "batch_size": 1024,
    #        "run_name": f"{corpus_config['data_source'].name.lower()}_100t_1ke",
    #    },
    # },
    # {
    #     "model": tm.FASTopicModel,
    #     "model_tag": "fastopic",
    #     "use_train_checkpointing": False,
    #     "init_args": {
    #         "num_topics": 100,
    #         "doc_embed_model": "all-mpnet-base-v2",
    #     },
    #     "training_args": {
    #         "num_epochs": 200,
    #         "run_name": f"{corpus_config['data_source'].name.lower()}_100t_200e",
    #     },
    # },
    # {
    #    "model": tm.DirichletVAE,
    #    "model_tag": "dirichlet_vae",
    #    "use_train_checkpointing": False,
    #    "init_args": {
    #        "num_topics": 100,
    #    },
    #    "training_args": {
    #        "use_rsvi": True,
    #        "num_workers": 10,
    #        "batch_size": 1024,
    #        "wandb_project": "mtm_dirichlet_vae",
    #        "run_name": f"{corpus_config['data_source'].name.lower()}_100t_2ke",
    #    },
    # },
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
