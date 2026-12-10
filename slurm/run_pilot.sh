#!/bin/bash
# Runs INSIDE the A100 allocation (launched by watch_and_launch.sh via srun --overlap).
# 1) check GPU memory/utilisation and pick a free GPU (never start on a busy one -> no OOM)
# 2) smoke test (64 items, prints rendered prompt)  3) full extraction  4) probes
set -euo pipefail
ROOT=${ROOT:-$HOME/scratch/geo-vlm-probing}
PY=${PY:-$HOME/scratch/miniforge3/envs/sgl/bin/python}
MODEL=${MODEL:-/scratch/zt1/project/kpzhang-prj/shared/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a}
TAG=${TAG:-qwen35_9b}
DATA=${DATA:-data/v1}
NEED_MB=${NEED_MB:-40000}      # free memory required on the chosen GPU
MAX_UTIL=${MAX_UTIL:-30}       # max current utilisation (%) on the chosen GPU
BS=${BS:-16}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd "$ROOT"
mkdir -p logs

echo "== $(date) host $(hostname) job ${SLURM_JOB_ID:-?} step ${SLURM_STEP_ID:-?}"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=pid,used_memory --format=csv || true

pick_gpu() {
  nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits |
    awk -F', *' -v need="$NEED_MB" -v mu="$MAX_UTIL" '($3-$2)>=need && $4<=mu {print $3-$2, $1}' |
    sort -rn | head -1 | awk '{print $2}'
}
GPU=$(pick_gpu)
if [ -z "$GPU" ]; then
  echo "!! no GPU with >= ${NEED_MB} MiB free and <= ${MAX_UTIL}% util; not starting"; exit 3
fi
export CUDA_VISIBLE_DEVICES=$GPU
echo "== using GPU $GPU"

if [ "${SKIP_SMOKE:-0}" != 1 ]; then
  echo "== smoke"
  rm -rf "feats/${TAG}_smoke"
  $PY scripts/extract.py --data "$DATA" --model "$MODEL" --out "feats/${TAG}_smoke" \
      --cond IT T I --bs 8 --limit 64 --print-prompt
  $PY - <<EOF
import numpy as np
for c in ["IT","T","I"]:
    lg=np.load("feats/${TAG}_smoke/%s/logits.npy"%c); f=np.load("feats/${TAG}_smoke/%s/last.npy"%c,mmap_mode="r")
    print(c, "feats", f.shape, "yes/no mass %.3f"%lg[:,2].mean(), "top-is-yn %.2f"%lg[:,3].mean(),
          "frac yes %.2f"%(lg[:,0]>lg[:,1]).mean(), "finite", np.isfinite(np.asarray(f[:, -1])).all())
EOF
  touch "logs/${TAG}_smoke.ok"
fi

echo "== full extraction $(date)"
$PY scripts/extract.py --data "$DATA" --model "$MODEL" --out "feats/${TAG}" --cond IT T I --bs "$BS"
echo "== probes $(date)"
$PY scripts/probe.py --data "$DATA" --feats "feats/${TAG}" --cond IT T I --out "results/${TAG}"
touch "logs/${TAG}_pilot.ok"
echo "== done $(date)"
