#!/bin/bash
# Linear probe on the cached TerraMind tokens (full-supervision reference): sbatch jobs/linear_probe.sbatch
# Needs the feature cache (jobs/extract.sbatch). See scripts/04b_linear_probe.py.
# Written by a Claude agent (Claude Code), 2026-12-08.
#SBATCH --job-name=linear-probe
#SBATCH --clusters=hpda2
#SBATCH --partition=hpda2_compute_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source jobs/env.sh

srun python -I scripts/04b_linear_probe.py "$@"
