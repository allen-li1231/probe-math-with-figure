#!/bin/bash
# One-off environment + model download on a Nexus compute node (no GPU needed).
#   cd $ROOT && sbatch slurm/nexus_setup.sbatch
#SBATCH -J geovlm_setup
#SBATCH -p class
#SBATCH -A class
#SBATCH --qos=default
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 03:00:00
#SBATCH -o logs/nexus_setup_%j.log
set -euo pipefail
source "$(dirname "$0")/nexus_env.sh" 2>/dev/null || source slurm/nexus_env.sh
echo "== $(date) $(hostname)"
mkdir -p "$P/tools" "$HF_HOME"
[ -x "$P/tools/bin/uv" ] || python3 -m pip install -q --target "$P/tools" uv
uv --version
[ -x "$PY" ] || uv venv "$VENV" --python 3.11
uv pip install --python "$PY" --index-url https://download.pytorch.org/whl/cu126 torch torchvision
uv pip install --python "$PY" "transformers>=5.9" accelerate huggingface_hub \
    numpy scikit-learn pandas matplotlib pillow
$PY -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__)"
$PY -c "from transformers import AutoConfig; c=AutoConfig.from_pretrained('$MODEL'); print(c.architectures, c.model_type)"
$PY - <<'EOF'
import os
from huggingface_hub import snapshot_download
p = snapshot_download(os.environ["MODEL"])
print("model at", p)
EOF
du -sh "$HF_HOME" "$VENV"
uv cache clean || true
echo "== setup done $(date)"
