#!/bin/bash
# Dedicated 1xA100 job for the pilot (used when no shared allocation is available).
#   sbatch -A <account> slurm/pilot.sbatch
#SBATCH -J geovlm_pilot
#SBATCH -p gpu-a100
#SBATCH --gres=gpu:a100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 08:00:00
#SBATCH -o logs/pilot.log
cd "$HOME/scratch/geo-vlm-probing"
bash slurm/zaratan/run_pilot.sh
