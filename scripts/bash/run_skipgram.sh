#!/bin/bash
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=20
#SBATCH --job-name="skipgram"
#SBATCH --output=logs/job-%j.out

DATA_SOURCE=news20
N_WORKERS=20
N_ITER=50
SN_PATH=/proj/sml_waldorf/projects/mechanistic_topic_models/data/soup_nuts/${DATA_SOURCE}/all_15k_txt
DATA_FILE=${SN_PATH}/train.metadata.jsonl
VOCAB_FILE=${SN_PATH}/vocab.json
EMB_FILE=${SN_PATH}/embeddings.txt

python3 ../etm/skipgram.py \
	--data_file ${DATA_FILE} \
	--is_jsonl \
	--vocab_file ${VOCAB_FILE} \
	--emb_file ${EMB_FILE} \
	--workers ${N_WORKERS} \
	--iters ${N_ITER}
