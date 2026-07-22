"""
This script defines and initializes a W&B sweep specifically for the SAETM Bernoulli model.
It optimizes hyperparameters to maximize topic quality (coherence * diversity).
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import wandb

from mechanistic_topic_models.dataset import CorpusDataset
from mechanistic_topic_models.eval import compute_topical_alignment_metrics
from mechanistic_topic_models.features.labels import Labels
from mechanistic_topic_models.topic_models.saetm_bernoulli.saetm_bernoulli import (
    SAETMBernoulliModel,
)
from mechanistic_topic_models.utilities import Corpus
from mechanistic_topic_models.utilities.utils import (
    compute_normalized_entropy,
    compute_topic_coherence,
    compute_topic_diversity,
)
from scripts.configs.train_config import (
    activations_config,
    corpus_config,
    filtered_feature_ids_configs,
    model_configs,
)
from scripts.utils import (
    display_alignment_metrics,
    prepare_goemotions_corpus,
    prepare_news20_corpus,
    prepare_poemsum_corpus,
    prepare_wiki_or_bills_corpus,
)

# Add the project root to the Python path
project_root = str(Path(__file__).resolve().parents[2])
if project_root not in sys.path:
    sys.path.insert(0, project_root)


def train_saetmb_with_wandb():
    """
    Training function that will be called by the W&B agent.
    Configures and trains a SAETM Bernoulli model with the hyperparameters
    provided by W&B, and logs metrics for the sweep.

    Uses a random seed for each run for variety in the optimization.

    Returns:
        float: Combined score (topic_coherence * topic_diversity)
    """
    # Initialize wandb run
    run = wandb.init()

    # Get hyperparameters from wandb (as a dictionary)
    config_dict = dict(wandb.config)

    # Generate a random seed for this run
    seed = np.random.randint(1, 10000)
    print(f"Using random seed: {seed}")

    # Set random seed for reproducibility
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Set PyTorch deterministic mode for better reproducibility
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Get dataset from config
    dataset_name = config_dict.get("dataset", "news20")

    # Set the appropriate corpus config based on dataset
    if dataset_name == "news20":
        corpus_config["data_source"] = Corpus.NEWS20
    elif dataset_name == "wiki":
        corpus_config["data_source"] = Corpus.WIKI
    elif dataset_name == "bills":
        corpus_config["data_source"] = Corpus.BILLS
    elif dataset_name == "goemotions":
        corpus_config["data_source"] = Corpus.GOEMOTIONS
    else:
        print(f"Warning: Unknown dataset {dataset_name}, defaulting to NEWS20")
        corpus_config["data_source"] = Corpus.NEWS20

    # Enable labels for computing NMI and purity metrics
    corpus_config["use_labels"] = True

    # Set the appropriate label identifier based on dataset
    if dataset_name == "news20":
        corpus_config["label_identifier"] = None
    elif dataset_name == "wiki":
        corpus_config["label_identifier"] = "subtopic"
    elif dataset_name == "bills":
        corpus_config["label_identifier"] = "subtopic"
    elif dataset_name == "goemotions":
        corpus_config["label_identifier"] = "identifier_emotions"

    print(f"Using dataset: {dataset_name}")

    # Prepare data
    corpus_path = gather_data(corpus_config)
    corpus_dataset = CorpusDataset(corpus_path)
    ground_truth_labels = None

    if corpus_config["use_labels"]:
        labels = Labels(corpus_config["label_identifier"])
        dataset_with_labels = corpus_dataset.with_feature("labels", labels)
        dataset_with_labels.precompute_features()
        ground_truth_labels = labels.get_all()
        print(f"Label identifier: {corpus_config['label_identifier']}")

    # Create model config with wandb hyperparameters
    # Specifically use the SAETM Bernoulli model configuration
    model_config = None
    for cfg in model_configs:
        if "saetm_bernoulli" in cfg.get("model_tag", "").lower():
            model_config = cfg.copy()
            break

    if model_config is None:
        # If no specific SAETM Bernoulli config found, use the first one
        model_config = model_configs[0].copy()

    # KL warmup period is now a fixed parameter in the config
    # No need to calculate it here

    # Update init_args with wandb hyperparameters
    init_args_update = {
        "num_topics": config_dict["num_topics"],
        "use_mean_normalization": config_dict["use_mean_normalization"],
        "scale_annealing_epochs": config_dict["scale_annealing_epochs"],
        "kl_weight": config_dict["kl_weight"],
        "kl_warmup_period": config_dict["kl_warmup_period"],  # Use fixed value from config
        "sparsity_penalty_weight": 0,  # Always have penalties be zero
        "entropy_penalty_weight": 0,  # Always have penalties be zero
        "orthogonality_penalty_weight": 0,  # Always have penalties be zero
        "decoder_dropout": config_dict["decoder_dropout"],  # Decoder dropout parameter
        "prior_method": "normal",  # Always use normal prior method
        "max_annealing_scale": config_dict["max_annealing_scale"],
        "use_sae_encoder": config_dict["use_sae_encoder"],
        "use_dirichlet_hyper_prior": False,  # Always set to False
        "use_xavier_init": config_dict["use_xavier_init"],  # Use fixed value from config
        "dropout": config_dict["dropout"],  # Encoder dropout parameter
        "use_dvae_encoder_bn": config_dict[
            "use_dvae_encoder_bn"
        ],  # Use fixed value from config
        "use_decoder_bn": config_dict["use_decoder_bn"],  # Test this parameter
        "num_mc_samples": 10,  # Always use 10 MC samples
        "use_map_estimate_beta": config_dict[
            "use_map_estimate_beta"
        ],  # Test MAP estimate for beta
        "use_post_sae_scale": config_dict[
            "use_post_sae_scale"
        ],  # Whether to use the scale value in the SAE decoder
        "sample_beta": config_dict["sample_beta"],  # Use fixed value from config
    }

    # Always add beta_prior_std as per user request
    if "beta_prior_std" in config_dict:
        init_args_update["beta_prior_std"] = config_dict["beta_prior_std"]

    model_config["init_args"].update(init_args_update)

    # Update training_args with wandb hyperparameters
    # Get the current wandb project name from the run
    wandb_project = run.project or "mtm_saetmb_sweep"

    # Create run name
    run_name = f"saetmb_sweep_{run.id}"

    model_config["training_args"].update(
        {
            "num_epochs": config_dict["num_epochs"],
            "learning_rate": config_dict["learning_rate"],
            "weight_decay": config_dict["weight_decay"],  # Add weight decay parameter
            "use_wandb": True,
            "wandb_project": wandb_project,
            "run_name": run_name,
            "two_phase_training": False,  # Enable two-phase training for better results
            "early_stopping_patience": 100,
            "scheduler_type": config_dict["scheduler_type"],  # Add scheduler type parameter
        }
    )

    # Initialize model - specifically SAETMBernoulliModel
    init_args = model_config["init_args"]
    init_args["num_documents"] = len(corpus_dataset)
    model = SAETMBernoulliModel(**init_args)

    # Train model
    training_args = model_config["training_args"]
    training_args["corpus_dataset"] = corpus_dataset

    if model_config["use_train_checkpointing"]:
        training_args["checkpoint_dir"] = Path("models") / "saetmb" / f"sweep_{run.id}"

    # Add filtered_feature_ids_dict and activations_config to training_args
    filtered_feature_ids_dict = {}
    for config in filtered_feature_ids_configs:
        filtered_feature_ids_dict[config["name"]] = config["feature"](
            activations_config["gemma_model_id"],
            activations_config["sae_id"],
            **config["init_args"],
        )
    training_args["filtered_feature_ids_dict"] = filtered_feature_ids_dict
    training_args["activations_config"] = activations_config

    # Train the model
    model.fit(**training_args)
    print(f"Model training completed with seed {seed}.")

    # Calculate and log metrics
    topic_proportions = model.predict_topics()
    print("Topic proportions calculated.")

    # Get the topic-word matrix and document-feature count matrix for coherence calculation
    topic_word_matrix = model.predict_topic_vocab_distributions()
    print("Topic-word matrix calculated.")
    feature_counts = model._counts  # This should be available after training
    print("Feature counts matrix calculated.")

    # Compute topic coherence
    topic_coherence = compute_topic_coherence(topic_word_matrix, feature_counts)
    print(f"Topic coherence calculated: {topic_coherence}")

    # Compute topic diversity
    topic_diversity = compute_topic_diversity(topic_word_matrix)
    print(f"Topic diversity calculated: {topic_diversity}")

    # Combined topic quality score (coherence * diversity)
    topic_quality = topic_coherence * topic_diversity
    print(f"Topic quality calculated: {topic_quality}")

    # Diversity metric (higher is better)
    entropy_diversity = compute_normalized_entropy(topic_proportions)
    print(f"Entropy diversity calculated: {entropy_diversity}")

    # Compute topical alignment metrics if ground truth labels are available
    if ground_truth_labels is not None:
        print("\nComputing topical alignment metrics...")
        try:
            # Compute alignment metrics using max_topic clustering
            alignment_metrics = compute_topical_alignment_metrics(
                model, ground_truth_labels, cluster_type="max_topic"
            )

            # Display the metrics
            print("\nTopical Alignment Metrics:")
            display_alignment_metrics(alignment_metrics)

            # Log alignment metrics to wandb
            for metric_name, (avg_value, _) in alignment_metrics.items():
                wandb.log({f"alignment/{metric_name}": avg_value})

            # Extract NMI and purity specifically for optimization
            nmi_score = alignment_metrics.get("normalized_mutual_info_score", (0.0, 0.0))[0]
            purity_score = alignment_metrics.get("purity_score", (0.0, 0.0))[0]

            print(f"NMI Score: {nmi_score:.4f}")
            print(f"Purity Score: {purity_score:.4f}")

            # Log NMI and purity as top-level metrics for easier tracking
            wandb.log({"nmi_score": nmi_score, "purity_score": purity_score})
        except Exception as e:
            print(f"Error computing topical alignment metrics: {e}")
            nmi_score = 0.0
            purity_score = 0.0
    else:
        print("\nSkipping topical alignment metrics - no ground truth labels available.")
        nmi_score = 0.0
        purity_score = 0.0

    # Log all metrics
    wandb.log(
        {
            "topic_coherence": topic_coherence,
            "topic_diversity": topic_diversity,
            "topic_quality": topic_quality,
            "entropy_diversity": entropy_diversity,
            "nmi_score": nmi_score,
            "purity_score": purity_score,
            "seed": seed,  # Log the seed used for this run
        }
    )

    # Display the topics
    print("\n" + "=" * 50)
    print(f"TOPICS FOR SEED {seed}:")
    print("=" * 50)
    model.display_topics(top_k=10)
    print("=" * 50 + "\n")

    # Return the topic quality as the optimization metric
    return topic_quality


def gather_data(corpus_config):
    """
    Preprocesses the corpus data and returns the corpus path.

    This function initializes the corpus dataset, performs preprocessing,
    and generates the required document features.

    Arguments:
        corpus_config (Dict[str, Any]): The corpus configuration.

    Returns:
        Path: The path to the preprocessed corpus.
    """
    data_source = corpus_config["data_source"]
    corpus_path = Path(corpus_config["corpus_base_path"]) / data_source.name.lower()
    if corpus_config["corpus_subset_size"] is not None:
        corpus_path = corpus_path / f"subset_{corpus_config['corpus_subset_size']}"
    else:
        corpus_path = corpus_path / "all"

    corpus_path.mkdir(parents=True, exist_ok=True)

    if corpus_config["overwrite_existing"]:
        if data_source == Corpus.NEWS20:
            prepare_news20_corpus(
                corpus_path=corpus_path,
                subset_size=corpus_config["corpus_subset_size"],
                min_characters=corpus_config[Corpus.NEWS20]["min_characters"],
            )
        elif data_source == Corpus.BILLS or data_source == Corpus.WIKI:
            prepare_wiki_or_bills_corpus(
                corpus_path=corpus_path,
                data_source=data_source,
                raw_data_path=corpus_config["raw_data_base_path"] / data_source.name.lower(),
                subset_size=corpus_config["corpus_subset_size"],
            )
        elif data_source == Corpus.POEMSUM:
            prepare_poemsum_corpus(
                corpus_path=corpus_path,
                raw_data_path=corpus_config["raw_data_base_path"] / data_source.name.lower(),
                subset_size=corpus_config["corpus_subset_size"],
            )
        elif data_source == Corpus.GOEMOTIONS:
            prepare_goemotions_corpus(
                corpus_path=corpus_path,
                raw_data_path=corpus_config["raw_data_base_path"] / data_source.name.lower(),
                subset_size=corpus_config["corpus_subset_size"],
            )
        else:
            raise ValueError(f"Dataset {data_source.name.lower()} not recognized.")

    return corpus_path


def define_saetmb_sweep_config():
    """
    Define the W&B sweep configuration specifically for SAETM Bernoulli.

    Returns:
        dict: W&B sweep configuration
    """
    sweep_config = {
        # use random search for hyperparameter optimization
        "method": "random",
        "metric": {
            "name": "topic_quality",  # Primary optimization metric
            "goal": "maximize",  # We want to maximize this score
        },
        "parameters": {
            # Fixed parameters (not swept)
            "num_topics": {
                "value": 100  # Always use 100 topics
            },
            "use_mean_normalization": {
                "value": False  # Fixed as per user request
            },
            "use_sae_encoder": {
                "value": True  # Fixed as per user request
            },
            "num_epochs": {
                "value": 3000  # Fixed as per user request
            },
            "kl_warmup_period": {
                "value": 100  # Fixed as per user request
            },
            "sample_beta": {
                "value": False  # Fixed as per user request
            },
            "use_xavier_init": {
                "value": True  # Fixed as per user request
            },
            "use_dvae_encoder_bn": {
                "values": [True, True, True, False, False],  # Test this parameter
            },
            # Parameters to sweep
            "scale_annealing_epochs": {
                "value": 1000  # Fixed as per user request
            },
            "max_annealing_scale": {
                "value": 5.0  # Fixed as per user request
            },
            "dropout": {  # Encoder dropout parameter
                "values": [0.0, 0.05, 0.1]  # As per user request
            },
            "decoder_dropout": {  # Decoder dropout parameter
                "values": [0.0, 0.025, 0.05]  # As per user request
            },
            "kl_weight": {
                "values": [0.0001, 0.001, 0.01, 0.5, 1.0, 2.0]  # As per user request
            },
            "use_decoder_bn": {  # Test decoder batch normalization
                "value": True  # Fixed as per user request
            },
            "use_map_estimate_beta": {  # Test MAP estimate for beta
                "distribution": "categorical",
                "values": [True, False, False],
            },
            "beta_prior_std": {  # Always included as per user request
                "values": [10, 30, 100, 1000]  # As per user request
            },
            "learning_rate": {
                "values": [0.001, 0.003, 0.005, 0.01]  # As per user request
            },
            "weight_decay": {
                "values": [1e-7, 1e-6, 1e-5]  # As per user request
            },
            "use_post_sae_scale": {  # Whether to use the scale value in the SAE decoder
                "values": [True, False]
            },
            "scheduler_type": {  # Test scheduler types
                "values": ["cosine", None]
            },
        },
    }

    return sweep_config


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Initialize a W&B sweep for SAETM Bernoulli model"
    )
    parser.add_argument("--initialize", action="store_true", help="Initialize a new sweep")
    parser.add_argument("--sweep_id", type=str, help="Existing sweep ID to use")
    parser.add_argument("--count", type=int, default=1, help="Number of runs to execute")
    parser.add_argument(
        "--dataset",
        type=str,
        default="news20",
        choices=["news20", "wiki", "bills", "goemotions"],
        help="Dataset to use for the sweep",
    )
    parser.add_argument("--sweep_name", type=str, help="Custom name for the sweep (optional)")
    args = parser.parse_args()

    # Set up wandb
    wandb_entity = os.environ.get("WANDB_ENTITY", None)
    dataset_name = args.dataset

    # Create project name with optional custom sweep name
    if args.sweep_name:
        wandb_project = f"mtm_saetmb_sweep_{dataset_name}_{args.sweep_name}"
    else:
        wandb_project = f"mtm_saetmb_sweep_{dataset_name}"

    if args.initialize:
        # Define sweep config
        sweep_config = define_saetmb_sweep_config()

        # Add dataset as a fixed parameter
        sweep_config["parameters"]["dataset"] = {"value": dataset_name}

        # Initialize sweep
        sweep_id = wandb.sweep(sweep_config, project=wandb_project, entity=wandb_entity)

        print(f"Sweep initialized with ID: {sweep_id} for dataset: {dataset_name}")

        # Include sweep_name in the command example if it was provided
        sweep_name_arg = f"--sweep_name {args.sweep_name}" if args.sweep_name else ""
        print(
            f"To run an agent, use: python {sys.argv[0]} --sweep_id {sweep_id} --dataset {dataset_name} {sweep_name_arg} --count <num_runs>"
        )

    elif args.sweep_id:
        # Run agent with specified sweep ID
        wandb.agent(
            args.sweep_id,
            function=train_saetmb_with_wandb,
            project=wandb_project,
            entity=wandb_entity,
            count=args.count,
        )

    else:
        parser.print_help()
