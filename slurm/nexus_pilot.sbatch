#!/bin/bash
# Pilot on Nexus: Qwen3.5-9B split over 2x RTX A5000 (24 GB each).
#   cd $ROOT && sbatch [--dependency=afterok:<setup_job>] slurm/nexus_pilot.sbatch
#SBATCH -J geovlm_pilot
#SBATCH -p class
#SBATCH -A class
#SBATCH --qos=medium
#SBATCH --gres=gpu:rtxa5000:2
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 1-00:00:00
#SBATCH -o logs/nexus_pilot_%j.log
set -euo pipefail
source slurm/nexus_env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
TAG=${TAG:-qwen35_9b}
DATA=${DATA:-data/v1}
NEED_MB=${NEED_MB:-20000}   # free memory required on EVERY allocated GPU
MAX_UTIL=${MAX_UTIL:-30}
BS=${BS:-8}
cd "$ROOT"

echo "== $(date) $(hostname) job $SLURM_JOB_ID gpus=$CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv
bad=$(nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits |
      awk -F', *' -v need="$NEED_MB" -v mu="$MAX_UTIL" '($3-$2)<need || $4>mu {print $1}')
if [ -n "$bad" ]; then echo "!! GPU(s) $bad lack ${NEED_MB} MiB free or exceed ${MAX_UTIL}% util; not starting"; exit 3; fi
$PY -c "import torch; print('cuda ok', torch.cuda.is_available(), torch.cuda.device_count())"

if [ "${SKIP_SMOKE:-0}" != 1 ]; then
  echo "== smoke $(date)"
  rm -rf "feats/${TAG}_smoke"
  $PY scripts/extract.py --data "$DATA" --model "$MODEL" --out "feats/${TAG}_smoke" \
      --cond IT T I --bs 4 --limit 64 --print-prompt --device-map auto
  $PY - <<EOF
import numpy as np
for c in ["IT","T","I"]:
    lg=np.load("feats/${TAG}_smoke/%s/logits.npy"%c); f=np.load("feats/${TAG}_smoke/%s/last.npy"%c,mmap_mode="r")
    print(c, "feats", f.shape, "yes/no mass %.3f"%lg[:,2].mean(), "top-is-yn %.2f"%lg[:,3].mean(),
          "frac yes %.2f"%(lg[:,0]>lg[:,1]).mean(), "finite", bool(np.isfinite(np.asarray(f[:, -1])).all()))
EOF
  touch "logs/${TAG}_smoke.ok"
fi

echo "== full extraction $(date)"
$PY scripts/extract.py --data "$DATA" --model "$MODEL" --out "feats/${TAG}" --cond IT T I \
    --bs "$BS" --device-map auto
echo "== probes $(date)"
$PY scripts/probe.py --data "$DATA" --feats "feats/${TAG}" --cond IT T I --out "results/${TAG}"
touch "logs/${TAG}_pilot.ok"
echo "== done $(date)"
