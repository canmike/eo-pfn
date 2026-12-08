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

The code and the environment live on scratch, where files older than about 30 days can be deleted and nothing is backed up, so they must be rebuildable. Downloaded data lives on the project DSS container `pn49cu-dss-0008`, which is not purged (but not backed up either):

| What | Where | If it is lost |
|---|---|---|
| Repo | `$SCRATCH_DLR/eo-pfn` | Clone again from GitHub (push regularly) |
| Virtual environment | `<repo>/.venv` (~8 GB) | `uv sync --locked` (minutes) |
| Data (`data_root`) | `/dss/dsstbyfs02/pn49cu/pn49cu-dss-0008/di24jef/eo-pfn-data` | Not purged; rerun `scripts/01_download_aef.py` if lost |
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

Paths are set in `configs/data.yaml`: `dataset_root` (the dataset above, never written to) and `data_root` (our own data, `/dss/dsstbyfs02/pn49cu/pn49cu-dss-0008/di24jef/eo-pfn-data`). `eo_pfn.config.DataConfig.check_writable_path` refuses any output path inside `dataset_root`, and every script uses it.

### Our copy of the S2 land-cover part

The colleague's folder is 2.2 TB on scratch, so it may be purged. The part needed for S2 land-cover segmentation is copied to `<data_root>/phiesta_s2_lc/` (`DataConfig.s2_lc_root`). The copy was made on 2026-12-08: 161,352 files, 29.2 GB, with the MD5 checksum of every file matching. It uses the same layout as the original, so the dataset README and its loading example work with this folder as root:

```
phiesta_s2_lc/
├── README.md, phisat2_acquisitions.csv, SUBSET.md (what was copied)
├── overview/patches.parquet, overview/stats.json
├── splits/                                        all split files
└── s2_phisat2_pairs/
    ├── s2_coreg_shifts.csv
    └── <id>/
        ├── patches_coregistered_to_s2/<patch>_sentinel2_10m.tif     80,536 S2 patches
        └── labels_coregistered_to_s2/
            ├── <patch>_dynamicworld_10m.tif                         80,348 labels (scene 000004269 has none)
            └── labels_summary_<id>.csv                              patch-level classes and fractions
```

The copy leaves out PhiSat-2 imagery, the 5 m labels, canopy height and built-up labels, full scene crops and processing intermediates. The AEF download reads the full S2 scene crops, so it still uses `dataset_root`.

### AlphaEarth embeddings

[AlphaEarth Foundations](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_SATELLITE_EMBEDDING_V1_ANNUAL) (AEF) annual embeddings for each Sentinel-2 scene crop, from the public [Source Cooperative mirror](https://source.coop/tge-labs/aef). Each scene gets the AEF layer of its Sentinel-2 year. AEF is published for 2017–2025 (checked 2026-12-07), so the 279 scenes from 2026 have no embeddings yet.

```bash
python scripts/01_download_aef.py --limit 3   # pilot on a login node (~1 min per scene)
sbatch jobs/download_aef.sbatch               # all scenes, 4 in parallel (~1–2 h); resubmit to retry failures
```

Rerun the script when the 2026 layer is published: add 2026 to `aef.years` in `configs/data.yaml`. Existing files are skipped.

```
eo-pfn-data/aef/
├── <product_id>/aef_<product_id>_<year>_10m.tif   64 bands (A00–A63), int8, nodata −128, zstd
├── manifest.csv                                    one row per scene: year, tiles used, valid fractions, size, status
└── aef_index.csv                                   cached AEF tile index (800 MB)
```

- **Grid:** each file has exactly the CRS, transform and shape of `sentinel2/sentinel2_<id>_12bands_10m.tif`. A patch is cut with the same pixel window as in the S2 crop: compute it from the patch GeoTIFF's transform.
- **Values:** int8 as published. Dequantise with `eo_pfn.data.aef.dequantize`: `x = sign(v) · (|v| / 127.5)²`, with −128 → NaN. The 64-D vectors then have unit length.
- **Nodata:** set wherever the S2 crop has no data (the zero border), and where AEF itself has gaps (`aef_valid_fraction` in the manifest).
- **How it is copied:**
  - the script reads only the scene windows of the remote COGs, with blocks fetched in parallel over HTTP/2;
  - it reprojects with nearest neighbour onto the S2 grid. That is an exact copy where the UTM zones match, and keeps the int8 values unblended where they don't;
  - scenes covered by several tiles are mosaicked.
- **Time:** AEF annual embeddings summarise the whole calendar year, not the S2 acquisition date.
