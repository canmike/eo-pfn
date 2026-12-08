#!/bin/bash
# Experiment 1b: TerraMind-base + UNet decoder, full fine-tuning.
# sbatch jobs/seg_finetune.sbatch [extra arguments for scripts/03_train_segmentation.py]
# Written by a Claude agent (Claude Code), 2026-12-08.
#SBATCH --job-name=seg-finetune
#SBATCH --clusters=hpda2
#SBATCH --partition=hpda2_compute_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --time=20:00:00
#SBATCH --output=logs/%x-%j.out

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source jobs/env.sh
export HF_HUB_OFFLINE=1   # TerraMind weights are in the HF cache

srun python -I scripts/03_train_segmentation.py --name seg_finetune  "$@"
