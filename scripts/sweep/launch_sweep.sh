#!/bin/bash
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=10
#SBATCH --job-name="sweep"
#SBATCH --output=gslogs/job-%j.out
#SBATCH --gres=gpu:1

COUNT=2000

python3 saetmb_sweep_agent.py --sweep_id 7btjy1ru --dataset bills --sweep_name final-bills --count ${COUNT}
