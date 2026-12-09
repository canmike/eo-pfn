#!/bin/bash
# Train a PFN (experiments 3 and 4, tabular reference). Arguments go to scripts/05_train_pfn.py, e.g.
#   sbatch jobs/pfn.sbatch --model decoder --name pfn_decoder
#   sbatch jobs/pfn.sbatch --model decoder --name pfn_decoder_shuffle --shuffle-features
#   sbatch jobs/pfn.sbatch --model decoder --name pfn_decoder_rotate --feature-transform rotation
#   sbatch jobs/pfn.sbatch --model tabular --name pfn_tabular
# Needs the feature cache (jobs/extract.sbatch). Train features (~20 GB) are held on the GPU.
# Written by a Claude agent (Claude Code), 2026-12-08.
#SBATCH --job-name=pfn
#SBATCH --clusters=hpda2
#SBATCH --partition=hpda2_compute_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source jobs/env.sh

srun python -I scripts/05_train_pfn.py "$@"
