#!/bin/bash
# Throughput check of the frozen TabPFN (experiment 8): sbatch jobs/bench_tabpfn.sbatch [--configs ...] [--tasks N]
# Weights: <data_root>/models/tabpfn/ (downloaded once on a login node; jobs run offline). See scripts/10_bench_tabpfn.py.
# Written by a Claude agent (Claude Code), 2026-12-09.
#SBATCH --job-name=bench-tabpfn
#SBATCH --clusters=hpda2
#SBATCH --partition=hpda2_testgpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source jobs/env.sh
export TABPFN_NO_BROWSER=1

srun python -I scripts/10_bench_tabpfn.py "$@"
