import contextlib
import subprocess
import sys
from pathlib import Path
from typing import Type, Union

import numpy as np
import torch
import wandb
from lightning.pytorch.loggers import WandbLogger
from torch.utils.data import TensorDataset

from mechanistic_topic_models.features.constants import PATH_FEATURE_IDS


def is_mechanistic_topic_model(model: Union["TopicModelABC", Type["TopicModelABC"]]) -> bool:
    """Return True if `model` (instance or class) is a mechanistic topic model."""
    import mechanistic_topic_models.topic_models as tm

    mechanistic_classes = (
        tm.SklearnLDABagOfFeaturesModel,
        tm.MalletLDABagOfFeaturesModel,
        tm.SAETMBernoulliModel,
        tm.MFASTopic,
        tm.MBERTopicModel,
    )

    if isinstance(model, mechanistic_classes):
        return True

    if isinstance(model, type):
        return issubclass(model, mechanistic_classes)

    return False


def _tensor_dataset(data: np.ndarray) -> TensorDataset:
    """Wraps a numpy array in a TensorDataset."""
    return TensorDataset(
        torch.tensor(data, dtype=torch.float32),
    )


def uses_validation_split(model: Union["TopicModelABC", Type["TopicModelABC"]]) -> bool:
    """Check if the model (or model class) uses a validation split."""
    import mechanistic_topic_models.topic_models as tm

    uses_validation = (tm.DirichletVAE, tm.EmbeddedTopicModel)

    if isinstance(model, uses_validation):
        return True

    if isinstance(model, type):
        return issubclass(model, uses_validation)

    return False


def build_activations_config(
    layer_id,
    average_l0,
    output_type="res",  # "res" or "mlp"
    num_features="16k",  # "16k" or "131k"
):
    return {
        "gemma_model_id": "gemma-2-9b",
        "hf_gemma_model_path": "google/gemma-2-9b",
        "layer_id": layer_id,
        "average_l0": average_l0,
        "output_type": output_type,
        "num_features": num_features,
        "sae_id": f"{layer_id}-gemmascope-{output_type}-{num_features}",
        "hf_repo_id": f"google/gemma-scope-9b-pt-{output_type}",
        "hf_filename": f"layer_{layer_id}/width_{num_features}/average_l0_{average_l0}/params.npz",
    }


def get_activations_kwargs(activations_config: dict, feature_name: str) -> dict:
    """
    Get the relevant kwargs from the activations configuration based on the feature name.
    """
    if feature_name in {
        "sae_activations",
        "sae_activations_mean",
        "sae_activations_sum_discrete",
    }:
        kwarg_names = [
            "gemma_model_id",
            "hf_gemma_model_path",
            "layer_id",
            "output_type",
            "sae_id",
            "hf_repo_id",
            "hf_filename",
        ]
    elif feature_name == "llm_activations":
        kwarg_names = ["gemma_model_id", "hf_gemma_model_path", "layer_id", "output_type"]
    else:
        raise ValueError(f"Unknown feature name: {feature_name}")

    return {kwarg_name: activations_config[kwarg_name] for kwarg_name in kwarg_names}


def get_vocab_path(activations_config: dict) -> Path:
    from mechanistic_topic_models.config import FEATURES_BASE_PATH, SAE_VOCABULARY_FILE_NAME

    return (
        FEATURES_BASE_PATH
        / activations_config["gemma_model_id"]
        / activations_config["sae_id"]
        / SAE_VOCABULARY_FILE_NAME
    )


def save_feature_ids(feature_ids: list[int], save_dir):
    with open(save_dir / PATH_FEATURE_IDS, "w") as f:
        for fid in feature_ids:
            f.write(f"{fid}\n")


def load_feature_ids(save_dir) -> list[int]:
    with open(save_dir / PATH_FEATURE_IDS, "r") as f:
        feature_ids = [int(line.strip()) for line in f]

    return feature_ids


def mechanistic_update_wandb_hyperparams(
    wandb_hyperparams, activations_config, filtered_feature_ids_dict
) -> None:
    from mechanistic_topic_models.utilities.feature_utilities import get_value_to_cache

    wandb_hyperparams.update(
        {f"acts/{k}": v for k, v in activations_config.items() if not k.startswith("hf_")}
    )
    wandb_hyperparams["filtered_ids/all"] = [
        fil_feat.feature_name.split("/")[-1] for fil_feat in filtered_feature_ids_dict.values()
    ]
    for fil_feat in filtered_feature_ids_dict.values():
        for attr in fil_feat.attributes_to_cache:
            if isinstance(attr, tuple):
                attr_value = get_value_to_cache(fil_feat, attr[0], attr[1])
                attr = attr[0]
            else:
                attr_value = getattr(fil_feat, attr)
            wandb_hyperparams[f"{fil_feat.feature_name}/{attr}"] = attr_value


def log_feature_ids_and_config(logger, feature_ids: list[int], filtered_feature_ids_dict):
    from mechanistic_topic_models.utilities.feature_utilities import (
        CacheAttributeOption,
        get_value_to_cache,
    )

    if isinstance(logger, WandbLogger):
        table = wandb.Table(data=[[fid] for fid in feature_ids], columns=["SAE Feature IDs"])
        logger.experiment.log({"SAE Feature IDs Table": table})

        if filtered_feature_ids_dict is not None:
            config = {"filtered_feature_ids": {}}

            for feature_name, feature in filtered_feature_ids_dict.items():
                config["filtered_feature_ids"][feature_name] = {
                    "class": feature.__class__.__name__
                }

                for attribute in feature.attributes_to_cache:
                    if isinstance(attribute, tuple):
                        key, attribute_option = attribute
                    else:
                        key, attribute_option = attribute, CacheAttributeOption.LITERAL

                    config["filtered_feature_ids"][feature_name][key] = getattr(feature, key)

                    # Log the hashed attribute in case it's needed.
                    if attribute_option == CacheAttributeOption.HASHED:
                        config["filtered_feature_ids"][feature_name][f"hashes/{key}"] = (
                            get_value_to_cache(feature, key, attribute_option)
                        )

            logger.experiment.config.update(config)
    else:
        print("Not using W&B. Skipping logging of feature ids.")


def save_topics(model, run_dir: Path) -> None:
    with open(run_dir / "topics.txt", "w") as f:
        with contextlib.redirect_stdout(f):
            model.display_topics()

    if len(model.topic_summaries) > 0:
        with open(run_dir / "topic_summaries.txt", "w") as f:
            for summary in model.topic_summaries:
                f.write(f"{summary}\n")


def fill_na_in_group(s):
    """Helper function to fill missing values in a DataFrame group with unique sequential values."""
    # Get the indices (in original order) of the missing values.
    missing_idx = s[s.isna()].index
    # Create a mapping for each missing value in order: "_missing_1", "_missing_2", ...
    replacements = {idx: f"_missing_{j+1}" for j, idx in enumerate(missing_idx)}
    # Replace missing values using the mapping
    return s.fillna(replacements)


def run_mallet_command(mallet_command, use_wandb=False):
    if use_wandb:
        process = subprocess.Popen(
            mallet_command,
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,  # ensures output is decoded as text
        )

        while True:
            line = process.stdout.readline()
            if line == "" and process.poll() is not None:
                break
            if line:
                print(line, end="")  # print to console
                wandb.termlog(line.rstrip())  # print to wandb log tab

        process.stdout.close()
        process.wait()
    else:
        subprocess.run(
            mallet_command, shell=True, stdout=sys.stdout, stderr=sys.stdout, check=True
        )
