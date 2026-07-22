#!/bin/bash
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=1
#SBATCH --job-name="mtm-sweep"
#SBATCH --output=logs/job-%j.out

DATA_SOURCE=news20
NUM_TOPICS=100
MODEL_TAGS=("mallet_mechanistic" "saetm_bernoulli" "mfastopic" "mbertopic" "mallet_lda" "bertopic" "etm" "fastopic" "dirichlet_vae")

for MODEL_TAG in "${MODEL_TAGS[@]}"; do
    python3 ../create_sweep.py \
        --model_tag "$MODEL_TAG" \
        --data_source "$DATA_SOURCE" \
        --num_topics "$NUM_TOPICS"
done
