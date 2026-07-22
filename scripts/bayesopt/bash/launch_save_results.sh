#!/bin/bash
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=1
#SBATCH --job-name="mtm-sweep"
#SBATCH --output=logs/job-%j.out
#SBATCH --exclude=waldorf


RESULTS_DIR="/proj/sml_waldorf/projects/mechanistic_topic_models/results_bayesopt/best_hparams"
DATA_SOURCE=news20
NUM_TOPICS=100

python3 ../save_results.py --results_dir ${RESULTS_DIR} --data_source $DATA_SOURCE --num_topics $NUM_TOPICS
