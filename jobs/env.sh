# Environment for eo-pfn on terrabyte, for login nodes and SLURM jobs alike.
#
# Usage:   source jobs/env.sh
# Once, and after every change to uv.lock, on a login node (needs internet):
#          uv sync --locked
# Jobs only source this file; they never sync.
#
# Written by a Claude agent (Claude Code), 2026-12-07. See docs/SETUP.md.

_eopfn_repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

module load uv/0.9.26

# uv cache on scratch: same filesystem as .venv, so uv hardlinks files instead of copying them,
# and the 100 GB home quota is not used. If scratch purges it, uv downloads it again.
export UV_CACHE_DIR="${SCRATCH_DLR:?SCRATCH_DLR is not set}/.cache/uv"

if [[ ! -x "$_eopfn_repo/.venv/bin/python" ]]; then
    echo "env.sh: no .venv yet. On a login node run: cd $_eopfn_repo && uv sync --locked" >&2
    unset _eopfn_repo
    return 1
fi
source "$_eopfn_repo/.venv/bin/activate"

# Offline check that .venv still matches uv.lock (catches a purged or outdated venv early).
if ! uv sync --locked --check --offline --project "$_eopfn_repo" >/dev/null 2>&1; then
    echo "env.sh: .venv does not match uv.lock. On a login node run: cd $_eopfn_repo && uv sync --locked" >&2
    unset _eopfn_repo
    return 1
fi
unset _eopfn_repo
