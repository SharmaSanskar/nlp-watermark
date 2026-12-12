#!/bin/bash
# run a command on a gpu node, e.g.
#   sbatch scripts/slurm/job.sbatch python scripts/train_encoder.py --domain code
#SBATCH --job-name=wm-job
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/job_%j.out

source scripts/slurm/env.sh
"$@"
