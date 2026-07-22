#!/bin/bash
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=1
#SBATCH --job-name="mtm-sweep"
#SBATCH --output=logs/job-%j.out


MODEL_TAG=sklearn_mechanistic
DATA_SOURCE=news20
NUM_TOPICS=100

python3 ../create_sweep.py --model_tag $MODEL_TAG --data_source $DATA_SOURCE --num_topics $NUM_TOPICS
