#!/bin/bash
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=10
#SBATCH --job-name="mtm-sweep"
#SBATCH --output=logs/job-%j_%a.out
#SBATCH --exclude=waldorf
#SBATCH --gres=gpu:1
#SBATCH --array=0-9

### ——— configuration ———
DATA_SOURCE=news20
NUM_TOPICS=100
RESULTS_DIR="/proj/sml_waldorf/projects/mechanistic_topic_models/results_bayesopt/best_hparams"

# list of your model tags -- update the array range above to match (#models * #seeds)
MODELS = ( mfastopic fastopic )
# MODELS=( saetm_bernoulli mbertopic etm dirichlet_vae bertopic )
# MODELS=( mallet_mechanistic mallet_lda )

# list of 5 seeds
SEEDS=(15 533 2422 7026 9361)

NUM_SEEDS=${#SEEDS[@]}

# compute which model & which seed for this task
IDX=$SLURM_ARRAY_TASK_ID
MODEL_IDX=$(( IDX / NUM_SEEDS ))
SEED_IDX=$(( IDX % NUM_SEEDS ))

MODEL_TAG=${MODELS[$MODEL_IDX]}
SEED=${SEEDS[$SEED_IDX]}

echo "[$(date +'%Y-%m-%d %H:%M:%S')] Starting model=$MODEL_TAG seed=$SEED (task $SLURM_ARRAY_TASK_ID)"

python3 ../train_with_best_hparams.py \
    --seed_value   "$SEED" \
    --results_dir  "$RESULTS_DIR" \
    --model_tag    "$MODEL_TAG" \
    --data_source  "$DATA_SOURCE" \
    --num_topics   "$NUM_TOPICS"
