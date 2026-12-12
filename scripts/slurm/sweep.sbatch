#!/bin/bash
# 4 shards of one domain in parallel. if a job times out just submit again, it resumes
#   sbatch --export=DOMAIN=json scripts/slurm/sweep.sbatch
#SBATCH --job-name=wm-sweep
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/sweep_%x_%A_%a.out

source scripts/slurm/env.sh
python scripts/run_sweep.py --domain "$DOMAIN" --shard "$SLURM_ARRAY_TASK_ID" --num-shards 4
