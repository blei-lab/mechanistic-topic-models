#!/bin/bash
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=10
#SBATCH --job-name="mtm-sweep"
#SBATCH --output=logs/job-%j.out
#SBATCH --exclude=waldorf

DATA_SOURCE=news20
NUM_TOPICS=100
RESULTS_DIR="/proj/sml_waldorf/projects/mechanistic_topic_models/results_bayesopt"

# ——— build the model_tags flag if MODEL_TAGS is defined and non-empty ———
if [[ -v MODEL_TAGS && ${#MODEL_TAGS[@]} -gt 0 ]]; then
    MODEL_TAGS_FLAG="--model_tags ${MODEL_TAGS[*]}"
else
    MODEL_TAGS_FLAG=""
fi

# ——— invoke your Python script ———
python3 ../evaluate_topic_judge.py \
    --results_dir "$RESULTS_DIR" \
    --data_source "$DATA_SOURCE" \
    --num_topics "$NUM_TOPICS" \
    $MODEL_TAGS_FLAG \
