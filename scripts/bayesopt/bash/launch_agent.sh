#!/bin/bash
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=10
#SBATCH --job-name="mtm-sweep"
#SBATCH --output=logs/job-%j.out
#SBATCH --exclude=waldorf
#SBATCH --gres=gpu:1


SWEEP_ID=abc
COUNT=25
MODEL_TAG=sklearn_mechanistic
DATA_SOURCE=news20
NUM_TOPICS=100

python3 ../run_sweep_agent.py --sweep_id $SWEEP_ID --count $COUNT --model_tag $MODEL_TAG --data_source $DATA_SOURCE --num_topics $NUM_TOPICS
