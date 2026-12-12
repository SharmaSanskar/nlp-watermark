# sourced by the sbatch files. check `module avail` for the right cuda module
module load cuda/12.1 2>/dev/null || true
export HF_HOME=/scratch/$USER/hf
source .venv/bin/activate
mkdir -p logs
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
