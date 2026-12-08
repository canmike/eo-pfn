#!/bin/bash
# Pack the S2 land-cover patches into memmaps (CPU only): sbatch jobs/pack.sbatch
# Writes <data_root>/packed/ (~33 GB). See scripts/02_pack_s2lc.py.
# Written by a Claude agent (Claude Code), 2026-12-08.
#SBATCH --job-name=pack-s2lc
#SBATCH --clusters=hpda2
#SBATCH --partition=hpda2_compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source jobs/env.sh

srun python -I scripts/02_pack_s2lc.py --workers 24 "$@"
