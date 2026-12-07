# eo-pfn

Frozen TerraMind + Prior-Fitted Network

## Environment

Python 3.12 environment managed with [uv](https://docs.astral.sh/uv/), the same as in eo-outer-context (uv 0.9.26, CPython 3.12.12, identical package versions). Packages are pinned in `uv.lock`.

On a terrabyte login node, the first time:

```bash
cd $SCRATCH_DLR/eo-pfn
source jobs/env.sh            # loads uv, puts its cache on scratch; reports that .venv is missing
uv sync --locked              # creates .venv from uv.lock
source jobs/env.sh            # activates .venv
python scripts/check_env.py   # prints versions; checks GDAL, TerraMind and internet access
```

Always source `jobs/env.sh` before running `uv`. Without it, uv writes its cache (several GB) to home, which has a 100 GB quota, and copies files into `.venv` instead of hardlinking them.

Then:

- **Every new shell:** `source jobs/env.sh`.
- **GPU jobs:** copy `jobs/gpu_template.sbatch` and submit it from the repo root with `sbatch jobs/<name>.sbatch`. Logs go to `logs/`.
- **New package:** `uv add <package>`, then commit `pyproject.toml` and `uv.lock` together.
- **After `uv.lock` changes or a scratch purge:** `uv sync --locked`.

See [docs/SETUP.md](docs/SETUP.md) for details: storage, GPU partitions, and the PhiSat-2 / Sentinel-2 dataset location.
