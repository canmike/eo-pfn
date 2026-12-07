#!/bin/bash
# Download AlphaEarth embeddings for all S2 scene crops (CPU only, needs internet): sbatch jobs/download_aef.sbatch
# Resumable: resubmit to retry failed scenes. Extra arguments go to the script, e.g. --years 2025.
# Each worker holds ~2 GB and opens 16 HTTP/2 streams. With 8 workers some long reads were dropped by the server
# (2026-12-07), so 4 is the default. See docs/SETUP.md.
# Written by a Claude agent (Claude Code), 2026-12-07.
#SBATCH --job-name=download-aef
#SBATCH --clusters=hpda2
#SBATCH --partition=hpda2_compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source jobs/env.sh

srun python -I scripts/01_download_aef.py --workers 4 "$@"
