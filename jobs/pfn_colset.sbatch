#!/bin/bash
# Train the column-set PFN (experiment 9a). Arguments go to scripts/12_train_pfn_colset.py, e.g.
#   sbatch jobs/pfn_colset.sbatch --name pfn_colset_multi \
#       --encoders terramind_v1_tiny terramind_v1_small terramind_v1_large                         # 9a: base held out
# Train features of all encoders are held on the GPU (tiny + small + large: ~42 GB).
# Written by a Claude agent (Claude Code), 2026-12-09.
#SBATCH --job-name=pfn-colset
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

srun python -I scripts/12_train_pfn_colset.py "$@"
