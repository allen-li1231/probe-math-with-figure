#!/bin/bash
# Dataset v2 steps on Nexus. Choose resources on the command line, e.g.
#   STEP=extract sbatch --qos=medium --gres=gpu:rtxa5000:2 -c 8 --mem=64G slurm/nexus_v2.sbatch
#   STEP=prefill sbatch --gres=gpu:rtxa5000:1 slurm/nexus_v2.sbatch
#   STEP=probe   sbatch --gres=gpu:rtxa5000:1 --dependency=afterok:A:B slurm/nexus_v2.sbatch
#SBATCH -J geovlm_v2
#SBATCH -p class
#SBATCH -A class
#SBATCH --qos=default
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 1-00:00:00
#SBATCH -o logs/v2_%x_%j.log
set -euo pipefail
source slurm/nexus_env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
TAG=${TAG:-qwen35_9b}
STEP=${STEP:?set STEP=extract|prefill|probe}
NEED_MB=${NEED_MB:-20000}
cd "$ROOT"
echo "== $(date) $(hostname) job $SLURM_JOB_ID step=$STEP gpus=${CUDA_VISIBLE_DEVICES:-none}"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv
# re-sample a few times: utilisation right after allocation can read a stale 100 % on an idle GPU
for try in 1 2 3 4 5 6; do
  bad=$(nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits |
        awk -F', *' -v need="$NEED_MB" '($3-$2)<need || $4>30 {print $1}')
  [ -z "$bad" ] && break
  echo "GPU(s) $bad look busy (try $try/6); re-checking in 10 s"; sleep 10
done
if [ -n "$bad" ]; then nvidia-smi; echo "!! GPU(s) $bad busy; not starting"; exit 3; fi
NG=$(nvidia-smi -L | wc -l); DM=cuda; [ "$NG" -gt 1 ] && DM=auto
OUT=feats/${TAG}_v2
case $STEP in
  extract)
    $PY scripts/extract_v2.py --data data/v2 --model "$MODEL" --out "$OUT" --mode scene --cond IT T \
        --bs 8 --device-map $DM --print-prompt
    $PY scripts/extract_v2.py --data data/v2 --model "$MODEL" --out "$OUT" --mode query --cond IT T I \
        --bs 8 --device-map $DM --print-prompt ;;
  prefill)
    $PY scripts/extract_v2.py --data data/v2 --model "$MODEL" --out "${OUT}_prefill" --mode query --cond IT T I \
        --bs 8 --device-map $DM --logits-only --prefill "The answer is" --print-prompt ;;
  blank)
    $PY scripts/blank_patch.py --data data/v2 --model "$MODEL" --out "feats/${TAG}_blank" --n "${BLANK_N:-400}"
    mkdir -p "results/${TAG}_v2_fix"
    cp "feats/${TAG}_blank/blank_patch.csv" "results/${TAG}_v2_fix/"
    $PY scripts/v2_by_type.py --data data/v2 --feats "$OUT" --prefill "${OUT}_prefill" \
        --out "results/${TAG}_v2_fix/behaviour_by_type.csv" ;;
  think)
    $PY scripts/generate_v2.py --data data/v2 --model "$MODEL" --out "feats/${TAG}_v2_think" \
        --shard "${SHARD:?}" --nshards "${NSHARDS:-4}" --bs "${GEN_BS:-8}" --max-new "${GEN_MAX:-6144}" ;;
  force)
    $PY scripts/force_answer_v2.py --data data/v2 --model "$MODEL" --gen "feats/${TAG}_v2_think" --bs 2
    $PY scripts/analyze_think_v2.py --gen "feats/${TAG}_v2_think" --direct "$OUT" --prefill "${OUT}_prefill" \
        --out "results/${TAG}_v2_think" ;;
  probe)
    $PY scripts/probe_v2.py --data data/v2 --feats "$OUT" --prefill-feats "${OUT}_prefill" \
        --out "results/${TAG}_v2${OUT_SUFFIX:-}" --parts ${PARTS:-points dist query} ;;
esac
touch "logs/${TAG}_v2_${STEP}${SHARD:-}.ok"
echo "== done $(date)"
