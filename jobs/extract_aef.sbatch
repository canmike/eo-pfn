#!/bin/bash
# Matched AlphaEarth / TerraMind subset (CPU only): sbatch jobs/extract_aef.sbatch [--grid 64] [--splits ...]
# Writes <data_root>/packed_aef/ and <data_root>/features_aef/{alphaearth,terramind_v1_base}/. See scripts/13_extract_aef.py.
# Written by a Claude agent (Claude Code), 2026-12-11.
#SBATCH --job-name=extract-aef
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

srun python -I scripts/13_extract_aef.py --workers 24 "$@"
