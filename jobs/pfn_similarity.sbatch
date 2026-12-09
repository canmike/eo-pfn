#!/bin/bash
# Train the similarity PFN (experiment 6). Arguments go to scripts/09_train_pfn_similarity.py, e.g.
#   sbatch jobs/pfn_similarity.sbatch --name pfn_similarity                                        # 6a: base only
#   sbatch jobs/pfn_similarity.sbatch --name pfn_similarity_multi \
#       --encoders terramind_v1_tiny terramind_v1_small terramind_v1_large                         # 6b: base held out
#   sbatch jobs/pfn_similarity.sbatch --model anchor --name pfn_anchor                            # 7a: anchor PFN
# Needs the feature caches of the encoders (jobs/extract.sbatch --encoder ...); train features are held on the GPU
# (tiny + small + large: ~42 GB).
# Written by a Claude agent (Claude Code), 2026-12-09.
#SBATCH --job-name=pfn-sim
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

srun python -I scripts/09_train_pfn_similarity.py "$@"
