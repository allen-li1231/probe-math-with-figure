#!/bin/bash
# Behaviour readouts on one RTX A5000.
#   MODE=prefill sbatch slurm/nexus_behaviour.sbatch   # Yes/No logits after "The answer is" (all items)
#   MODE=gen     sbatch -t 1-00:00:00 slurm/nexus_behaviour.sbatch   # free generation, 300 items/cond
#SBATCH -J geovlm_beh
#SBATCH -p class
#SBATCH -A class
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 08:00:00
#SBATCH -o logs/nexus_beh_%x_%j.log
set -euo pipefail
source slurm/nexus_env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
TAG=${TAG:-qwen35_9b}
DATA=${DATA:-data/v1}
MODE=${MODE:?set MODE=prefill or MODE=gen}
cd "$ROOT"
echo "== $(date) $(hostname) job $SLURM_JOB_ID mode=$MODE gpus=$CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv
free=$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | awk -F', *' '{print $2-$1}' | head -1)
util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1)
if [ "$free" -lt 22000 ] || [ "$util" -gt 30 ]; then echo "!! GPU busy (${free} MiB free, ${util}% util); not starting"; exit 3; fi

if [ "$MODE" = prefill ]; then
  $PY scripts/extract.py --data "$DATA" --model "$MODEL" --out "feats/${TAG}_prefill" --cond IT T I \
      --bs 8 --logits-only --prefill "The answer is" --print-prompt
else
  $PY scripts/generate.py --data "$DATA" --model "$MODEL" --out "feats/${TAG}_gen${GEN_SUFFIX:-}" \
      --cond ${GEN_COND:-IT T I} --n "${GEN_N:-300}" --bs "${GEN_BS:-8}" --max-new "${GEN_MAX:-1536}"
fi
touch "logs/${TAG}_${MODE}${GEN_SUFFIX:-}.ok"
echo "== done $(date)"
