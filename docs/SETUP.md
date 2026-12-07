# Setup on terrabyte

How to rebuild and use the Python environment on [terrabyte](https://docs.terrabyte.lrz.de/) (DLR/LRZ). The setup is the same as in [eo-outer-context](https://github.com/canmike/eo-outer-context) (its `docs/SETUP.md`): the same uv version, Python build and package versions.

Written by a Claude agent (Claude Code), 2026-12-07.

## Software

| Item | Choice |
|---|---|
| uv | `module load uv/0.9.26` (done by `jobs/env.sh`). `pyproject.toml` requires uv 0.9.x, so another uv on your `PATH` can't rewrite `uv.lock`. |
| Python | CPython 3.12.12 built by uv (pinned in `.python-version`; `python-preference = "only-managed"`). Not the `python` or `anaconda3` modules. |
| Other modules | None. Don't load the `cuda`, `gdal` or `python` modules: the PyTorch wheels bundle the CUDA 13.0 runtime and the rasterio wheels bundle GDAL. The GPU nodes' NVIDIA driver (610.43.02 on 2026-12-07) supports CUDA 13; `jobs/env_check.sbatch` checks this. |
| Packages | Listed in `pyproject.toml`, pinned exactly in `uv.lock` (committed). |

`uv.lock` was resolved starting from eo-outer-context's lock file, so every package has the same version in both projects (140 packages; on 2026-12-07). Main versions: torch 2.14.1 (CUDA 13.0), terratorch 1.2.13, lightning 2.6.6, numpy 2.5.4, pandas 3.1.0, pyarrow 26.0.0, rasterio 1.5.2 (GDAL 3.12.2).

Compared with eo-outer-context, the direct dependencies leave out the data-download packages (`pystac-client`, `openpyxl`, `pyproj`, `shapely`, `scipy`) and add `pyarrow` for the PhiSat-2 patch index (`overview/patches.parquet`).

## Storage

Everything lives on scratch, where files older than about 30 days can be deleted and nothing is backed up. So everything must be rebuildable:

| What | Where | If scratch deletes it |
|---|---|---|
| Repo | `$SCRATCH_DLR/eo-pfn` | Clone again from GitHub (push regularly) |
| Virtual environment | `<repo>/.venv` (~8 GB) | `uv sync --locked` (minutes) |
| uv cache | `$SCRATCH_DLR/.cache/uv` (shared with eo-outer-context) | uv downloads it again |
| uv's Python | `~/.local/share/uv/python` (~200 MB, home) | Not purged |

The uv cache and the venvs are on the same filesystem, so uv hardlinks files from the cache instead of copying them. The ~8 GB `.venv` therefore takes little extra space, because it shares files with eo-outer-context's `.venv`. Home and scratch are separate filesystems: a cache in home would be copied into the venv and fill the 100 GB home quota.

## One-time setup

On a login node (needs internet):

```bash
git clone https://github.com/canmike/eo-pfn.git $SCRATCH_DLR/eo-pfn
cd $SCRATCH_DLR/eo-pfn
source jobs/env.sh            # the first time it reports that .venv is missing
uv sync --locked              # installs Python 3.12.12 and .venv from uv.lock
source jobs/env.sh            # now activates .venv
python scripts/check_env.py   # versions, GDAL, TerraMind registration, internet access
python -m pytest              # smoke tests (~1 min, mostly importing terratorch)
sbatch jobs/env_check.sbatch  # the same on a GPU node; output in logs/env-check-<job id>.out
```

## Daily use

- **Login nodes:** `source jobs/env.sh` in each new shell. It loads the uv module, puts the uv cache on scratch, activates `.venv` and checks offline that `.venv` matches `uv.lock`. If something is wrong, it says which command to run.
- **Running code:** `python ...` once the environment is active, or `uv run python ...` without activating it.
- **After `git pull` changes `uv.lock`**, or after a scratch purge: `uv sync --locked` on a login node.
- **Adding a package:** `uv add <package>` (or `uv add --dev <package>` for tools such as pytest), then commit `pyproject.toml` and `uv.lock` together. To stay in step with eo-outer-context, add the same version there.
- **SLURM jobs:** copy `jobs/gpu_template.sbatch`, set the job name, time and command, and submit from the repo root with `sbatch jobs/<name>.sbatch`. Jobs only `source jobs/env.sh`; they never run `uv sync`, so many jobs can share one `.venv`. Logs go to `logs/`.
  - Cluster `hpda2`. Partitions: `hpda2_compute_gpu` (4 × A100 80 GB per node, up to 10 days) and `hpda2_testgpu` (2 hours, for short tests).
  - One GPU = a quarter node: `--gres=gpu:1 --cpus-per-task=24`. Memory comes with the CPUs (about 10.5 GB each, so about 250 GB).

## Data

The PhiSat-2 / Sentinel-2 paired dataset (453 scenes, 80,536 patches, Dynamic World land-cover labels) is at `/dss/dsstbyfs02/scratch/06/di24luf/phiesta`. It is read-only for us, through the `hpda-c` group. Its `README.md` describes the layout, labels and splits. For S2 land-cover segmentation:

- image: `s2_phisat2_pairs/<id>/patches_coregistered_to_s2/<patch>_sentinel2_10m.tif` (12 bands, 128 × 128, uint16; reflectance = (DN − 1000) / 10000)
- label: `s2_phisat2_pairs/<id>/labels_coregistered_to_s2/<patch>_dynamicworld_10m.tif`, band 1 (classes 0–8, 255 = ignore)
- splits: `splits/terraverse_split.csv`; patch index: `overview/patches.parquet`
