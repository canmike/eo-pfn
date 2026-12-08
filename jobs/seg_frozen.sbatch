#!/bin/bash
# Experiment 1a: TerraMind-base + UNet decoder, frozen encoder.
# sbatch jobs/seg_frozen.sbatch [extra arguments for scripts/03_train_segmentation.py]
# Written by a Claude agent (Claude Code), 2026-12-08.
#SBATCH --job-name=seg-frozen
#SBATCH --clusters=hpda2
#SBATCH --partition=hpda2_compute_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source jobs/env.sh
export HF_HUB_OFFLINE=1   # TerraMind weights are in the HF cache

srun python -I scripts/03_train_segmentation.py --name seg_frozen --freeze-encoder "$@"
