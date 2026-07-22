#!/bin/bash
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=10
#SBATCH --job-name="mech-tm"
#SBATCH --output=logs/job-%j.out
#SBATCH --gres=gpu:1

python3 ../evaluate.py
