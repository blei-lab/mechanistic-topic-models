"""
This script runs a W&B agent for a SAETM Bernoulli sweep.
It's designed to be called from a Slurm job array.
"""

import argparse
import os
import sys
from pathlib import Path

import wandb

from scripts.sweep.saetmb_sweep import train_saetmb_with_wandb

# Add the project root to the Python path
project_root = str(Path(__file__).resolve().parents[2])
if project_root not in sys.path:
    sys.path.insert(0, project_root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run a W&B agent for a SAETM Bernoulli sweep")
    parser.add_argument("--sweep_id", type=str, required=True, help="W&B sweep ID")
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

    print(f"Using W&B project: {wandb_project}")

    # Run agent with specified sweep ID
    wandb.agent(
        args.sweep_id,
        function=train_saetmb_with_wandb,
        project=wandb_project,
        entity=wandb_entity,
        count=args.count,
    )
