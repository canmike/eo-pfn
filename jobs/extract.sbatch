#!/bin/bash
# Cache frozen TerraMind tokens of all packed patches: sbatch jobs/extract.sbatch [--encoder terramind_v1_large]
# Writes <data_root>/features/<encoder>/ (base: ~23 GB). See scripts/04_extract_features.py.
# Written by a Claude agent (Claude Code), 2026-12-08.
#SBATCH --job-name=extract
#SBATCH --clusters=hpda2
#SBATCH --partition=hpda2_compute_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source jobs/env.sh
export HF_HUB_OFFLINE=1

srun python -I scripts/04_extract_features.py "$@"
