#!/bin/bash
# Short 1-GPU diagnostic on Nexus.   sbatch slurm/nexus_diag.sbatch [extra diag args]
#SBATCH -J geovlm_diag
#SBATCH -p class
#SBATCH -A class
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 00:45:00
#SBATCH -o logs/diag_%j.log
set -euo pipefail
source slurm/nexus_env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$ROOT"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv
free=$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | awk -F', *' '{print $2-$1}' | head -1)
[ "$free" -ge 22000 ] || { echo "!! only ${free} MiB free; not starting"; exit 3; }
$PY scripts/diag_answer.py --data data/v1 --model "$MODEL" --cond IT T I --n 16 --bs 4 --gen 4 "$@"
