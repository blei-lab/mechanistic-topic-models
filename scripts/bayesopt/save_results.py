import argparse
import json
import os
from pathlib import Path

import wandb
from sweep_agent_config import model_configs

COUNT = 25


def get_best_run_config(sweep):
    metric_cfg = sweep.config.get("metric", {})
    metric_name = metric_cfg.get("name")
    goal = metric_cfg.get("goal", "minimize")
    sweep_name = sweep.config.get("name", "<no name>")

    best_value = None
    best_run = None
    num_valid_runs = 0

    for run in sweep.runs:
        if run.state != "finished":
            continue
        summary = run.summary._json_dict
        if metric_name not in summary or summary[metric_name] is None:
            continue

        val = summary[metric_name]
        num_valid_runs += 1

        if (
            best_value is None
            or (goal == "maximize" and val > best_value)
            or (goal != "maximize" and val < best_value)
        ):
            best_value = val
            best_run = run

    if num_valid_runs < COUNT:
        print(
            f"Warning: Only {num_valid_runs} < {COUNT} valid runs found for sweep {sweep.id} ({sweep_name})."
        )

    if best_run is None:
        return None, {}

    # only keep the params that this sweep actually varies
    sweep_param_names = set(sweep.config.get("parameters", {}).keys())
    optimized_hparams = {
        name: best_run.config.get(name)
        for name in sweep_param_names
        if name in best_run.config
    }

    return best_value, optimized_hparams


def save_results(sweeps, results_filepath):
    results_dict = {}

    for sweep in sweeps:
        sweep_id = sweep.id
        sweep_name = sweep.config.get("name", "<no name>")
        print(f"Sweep ID: {sweep_id:12}  Name: {sweep_name}")
        best_value, optimized_hparams = get_best_run_config(sweep)

        if best_value is None:
            raise Exception(f"No finished runs found for sweep {sweep_id}.")

        results_dict[sweep_name] = {
            "best_value": best_value,
            "optimized_hparams": optimized_hparams,
        }

    with open(results_filepath, "w") as f:
        json.dump(results_dict, f)


if __name__ == "__main__":
    model_tags = [config["model_tag"] for config in model_configs]
    data_sources = ["news20", "wiki", "bills", "goemotions", "poemsum"]

    parser = argparse.ArgumentParser(
        description="Save the best results from W&B sweeps to a JSON file."
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        required=True,
        help="Directory path to save the results JSON file.",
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
    entity_name = os.environ.get("WANDB_ENTITY", None)
    project_name = f"mtm_bayesopt_{args.data_source}_{args.num_topics}t"

    if args.project_name:
        project_name += f"_{args.project_name}"

    api = wandb.Api()
    project = api.project(project_name, entity=entity_name)
    sweeps_to_include = []

    for sweep in project.sweeps():
        if sweep.state != "FINISHED":
            print(f"Warning: Sweep {sweep.id} is not in the finished state.")

        sweep_name = sweep.config.get("name", "<no name>")

        if sweep_name not in model_tags:
            print(f"Skipping sweep {sweep.id} with name {sweep_name} not in model tags.")
            continue

        if args.data_source == "wiki" and sweep_name.startswith("mallet"):
            print(f"Skipping sweep {sweep.id} for wiki data source with mallet model.")
            continue
        elif args.data_source != "wiki" and sweep_name.startswith("sklearn"):
            print(f"Skipping sweep {sweep.id} for non-wiki data source with sklearn model.")
            continue

        sweeps_to_include.append(sweep)

    results_filepath = Path(args.results_dir) / f"{args.data_source}_{args.num_topics}t.json"

    if not results_filepath.parent.exists():
        results_filepath.parent.mkdir(parents=True, exist_ok=True)

    print(f"Saving results for {len(sweeps_to_include)} sweeps...")
    print(f"Results will be saved to: {results_filepath}")

    save_results(sweeps_to_include, results_filepath)
