#!/bin/bash
# Small CPU-only analysis job on Nexus (no GPU):  sbatch slurm/nexus_cpu.sbatch <script.py> [args...]
#SBATCH -J geovlm_cpu
#SBATCH -p class
#SBATCH -A class
#SBATCH --qos=default
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 02:00:00
#SBATCH -o logs/cpu_%j.log
set -euo pipefail
source slurm/nexus_env.sh
cd "$ROOT"
echo "== $(date) $(hostname) $*"
$PY "$@"
echo "== done $(date)"
