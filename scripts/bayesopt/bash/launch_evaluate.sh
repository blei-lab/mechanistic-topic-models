#!/bin/bash
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=10
#SBATCH --job-name="mtm-sweep"
#SBATCH --output=logs/job-%j.out
#SBATCH --exclude=waldorf

DATA_SOURCE=news20
NUM_TOPICS=100
# MODEL_TAGS=( mallet_mechanistic saetm_bernoulli mbertopic mallet_lda etm dirichlet_vae bertopic fastopic )
APPEND_TO_EXISTING=1  # toggle whether to append to existing CSV file
RUN_LLM=1  # toggle LLM evals: set to 1 to enable, 0 to disable
RESULTS_DIR="/proj/sml_waldorf/projects/mechanistic_topic_models/results_bayesopt/best_hparams"

# ——— build the model_tags flag if MODEL_TAGS is defined and non-empty ———
if [[ -v MODEL_TAGS && ${#MODEL_TAGS[@]} -gt 0 ]]; then
    MODEL_TAGS_FLAG="--model_tags ${MODEL_TAGS[*]}"
else
    MODEL_TAGS_FLAG=""
fi

# ——— build the run_llm_evaluations flag based on RUN_LLM ———
if [[ "${RUN_LLM}" -eq 1 ]]; then
    RUN_LLM_FLAG="--run_llm_evaluations"
else
    RUN_LLM_FLAG=""
fi

# --- build the append_to_existing flag ---
if [[ "${APPEND_TO_EXISTING}" -eq 1 ]]; then
    APPEND_TO_EXISTING_FLAG="--append_to_existing"
else
    APPEND_TO_EXISTING_FLAG=""
fi

# ——— invoke your Python script ———
python3 ../evaluate_with_best_hparams.py \
    --results_dir "$RESULTS_DIR" \
    --data_source "$DATA_SOURCE" \
    --num_topics "$NUM_TOPICS" \
    $MODEL_TAGS_FLAG \
    $RUN_LLM_FLAG \
    $APPEND_TO_EXISTING_FLAG
