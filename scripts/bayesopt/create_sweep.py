import argparse
import os

import wandb
import yaml
from sweep_agent_config import model_configs

if __name__ == "__main__":
    model_tags = [config["model_tag"] for config in model_configs]
    data_sources = ["news20", "wiki", "bills", "goemotions", "poemsum"]

    parser = argparse.ArgumentParser(
        description="Create a W&B sweep for hyperparameter optimization."
    )
    parser.add_argument(
        "--model_tag",
        type=str,
        required=True,
        choices=model_tags,
        help="Tag specify the config of the model to train",
    )
    parser.add_argument(
        "--data_source",
        type=str,
        required=True,
        choices=data_sources,
        help="Name of the data source",
    )
    parser.add_argument(
        "--num_topics",
        type=int,
        default=100,
        help="Number of topics to use",
    )
    parser.add_argument(
        "--project_name",
        type=str,
        help="Optional custom name for the project",
    )
    args = parser.parse_args()

    with open(f"hparam_configs/{args.model_tag}.yaml", "r") as f:
        sweep_config = yaml.safe_load(f)

    sweep_config["parameters"]["num_topics"] = {"value": args.num_topics}
    entity_name = os.environ.get("WANDB_ENTITY", None)
    project_name = f"mtm_bayesopt_{args.data_source}_{args.num_topics}t"

    if args.project_name:
        project_name += f"_{args.project_name}"

    sweep_id = wandb.sweep(sweep=sweep_config, entity=entity_name, project=project_name)

    print(
        f"[{args.data_source}] [{args.num_topics}t] [{args.model_tag}] Sweep created with ID: {sweep_id}"
    )
