#!/bin/bash
# In-context evaluation of the PFNs and baselines (P1, P2, sweep, controls): sbatch jobs/eval_pfn.sbatch [--split test]
# Needs the PFN runs, the linear probe and (for the table) the exp-1 runs. See scripts/06_eval_pfn.py.
# Written by a Claude agent (Claude Code), 2026-12-08.
#SBATCH --job-name=eval-pfn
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

export TABPFN_NO_BROWSER=1   # experiment 8: weights load from a local file, never from the network

srun python -I scripts/06_eval_pfn.py "$@"
