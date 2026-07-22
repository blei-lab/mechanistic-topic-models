from mechanistic_topic_models import topic_models as tm
from mechanistic_topic_models.config import BASE_PATH
from mechanistic_topic_models.utilities import (
    Corpus,
    MetricType,
    build_activations_config,
)  # noqa: F401

"""
This file specifies the configuration for the evaluation of saved topic models.
The corpus_config must specify a corpus that matches the one used for training the models (label identifiers can differ).
"""

corpus_config = {
    "corpus_base_path": BASE_PATH / "data" / "corpus",
    "soup_nuts_base_dir": None,
    "data_source": Corpus.NEWS20,
    "label_identifiers": [None],
    # "label_identifiers": ["subtopic", "topic"],
    # "label_identifiers": ["subcategory", "category"],
    # "label_identifiers": ["emotions", "emotions_broad"],
    "corpus_subset_size": None,  # if None, use all documents
    "soup_nuts_dir": None,
}

eval_config = {
    "results_save_filename": BASE_PATH / "results" / "news20.csv",
    "display_topics": True,
}

metrics_configs = [
    {
        "metric": MetricType.ALIGNMENT,
        "cluster_type": "max_topic",
    },
    {
        "metric": MetricType.DIVERSITY,
        "top_k": 25,
    },
    {
        "metric": MetricType.COHERENCE_NPMI,
        "top_k": 10,
        "discrete_quantile": 0.8,
        "activations_config": build_activations_config(
            layer_id=10,
            average_l0=113,
            output_type="res",
            num_features="16k",
        ),
    },
    {
        "metric": MetricType.REPEAT_TOPICS,
        "repeat_threshold": 0.7,
    },
    # {
    #     "metric": MetricType.COHERENCE_RATING,
    #     "top_k": 10,
    #     "llm_model_name": "gpt-4.1-2025-04-14",
    #     "temperature": 0,
    #     "num_jobs": 1,
    # },
    # {
    #     "metric": MetricType.INTRUSION,
    #     "top_k": 10,
    #     "num_intrusion_examples": 10,
    #     "llm_model_name": "gpt-4.1-2025-04-14",
    #     "temperature": 0,
    #     "num_jobs": 1,
    # },
    # {
    #     "metric": MetricType.TOPIC_JUDGE,
    #     "comparison_criteria": Criteria.ALL_MEANINGS,
    #     "num_comparisons_each": 100,
    #     "llm_model_name": "gpt-4.1-2025-04-14",
    #     "temperature": 0,
    #     "num_jobs": 1,
    # },
]

model_configs = [
    # {
    #     "model": tm.MalletLDABagOfFeaturesModel,
    #     "model_tag": "mallet_mechanistic",
    #     "run_name": f"{corpus_config['data_source'].name.lower()}_100t_1e",
    # },
    {
        "model": tm.SklearnLDABagOfFeaturesModel,
        "model_tag": "sklearn_mechanistic",
        "run_name": f"{corpus_config['data_source'].name.lower()}_100t_2ke",
        "filter_top_indices": {
            "top_k": 12,
            "llm_model_name": "gpt-4.1-2025-04-14",
            "num_jobs": 1,
        },
    },
    # {
    #     "model": tm.SAETMBernoulliModel,
    #     "model_tag": "saetm_bernoulli",
    #     "run_name": f"{corpus_config['data_source'].name.lower()}_100t_1e",
    # },
    # {
    #     "model": tm.MFASTopic,
    #     "model_tag": "mfastopic",
    #     "run_name": f"{corpus_config['data_source'].name.lower()}_100t_200s",
    # },
    # {
    #     "model": tm.MBERTopicModel,
    #     "model_tag": "mbertopic",
    #     "run_name": f"{corpus_config['data_source'].name.lower()}_100t",
    # },
    # {
    #     "model": tm.MalletLDATopicModel,
    #     "model_tag": "mallet_lda",
    #     "run_name": f"{corpus_config['data_source'].name.lower()}_100t_1e",
    # },
    # {
    #     "model": tm.SklearnLDATopicModel,
    #     "model_tag": "sklearn_lda",
    #     "run_name": f"{corpus_config['data_source'].name.lower()}_100t_1e",
    # },
    # {
    #     "model": tm.BERTopicModel,
    #     "model_tag": "bertopic",
    #     "run_name": f"{corpus_config['data_source'].name.lower()}_100t",
    # },
    # {
    #     "model": tm.EmbeddedTopicModel,
    #     "model_tag": "etm",
    #     "run_name": f"{corpus_config['data_source'].name.lower()}_100t_1e",
    # },
    # {
    #     "model": tm.FASTopicModel,
    #     "model_tag": "fastopic",
    #     "run_name": f"{corpus_config['data_source'].name.lower()}_100t_1e",
    # },
    # {
    #     "model": tm.DirichletVAE,
    #     "model_tag": "dirichlet_vae",
    #     "run_name": f"{corpus_config['data_source'].name.lower()}_100t_1e",
    # },
]
