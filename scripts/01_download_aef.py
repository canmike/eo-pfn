"""Download AlphaEarth (AEF) annual embeddings for every Sentinel-2 scene crop of the PhiSat-2 dataset.

Each scene `<dataset_root>/s2_phisat2_pairs/<id>/sentinel2/sentinel2_<id>_12bands_10m.tif` gets
`<data_root>/aef/<id>/aef_<id>_<year>_10m.tif`: the AEF layer of the scene's Sentinel-2 year, 64 bands int8, on the
crop's exact grid. Scenes whose year has no published AEF layer are skipped. The dataset is only read.

Usage (after `source jobs/env.sh`):
    python scripts/01_download_aef.py --limit 3          # pilot
    python scripts/01_download_aef.py --workers 8        # everything; resumable, rerun to retry failures
    python scripts/01_download_aef.py --scenes 000001384 000005287

Results, one row per scene, go to <data_root>/aef/manifest.csv. Existing outputs are skipped.

Written by a Claude agent (Claude Code), 2026-12-07. See docs/SETUP.md.
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

from eo_pfn.config import load_data_config
from eo_pfn.data.aef import fetch_scene, load_tile_index, scene_years

ATTEMPTS = 3


def download_index(url: str, dest: Path) -> None:
    """Fetch the AEF tile index once (~hundreds of MB); later runs reuse the cached copy."""
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    tmp.replace(dest)


_INDEX = None


def _init_worker(index_csv: str, years: list[int]) -> None:
    global _INDEX
    idx = load_tile_index(index_csv)
    _INDEX = idx[idx.year.isin(years)].reset_index(drop=True)


def _run(pid: str, year: int, s2_path: str, out_path: str) -> dict:
    t0 = time.time()
    for attempt in range(1, ATTEMPTS + 1):
        try:
            res = dataclasses.asdict(fetch_scene(s2_path, year, _INDEX, out_path, product_id=pid))
            return {**res, "status": "ok", "error": "", "seconds": round(time.time() - t0, 1)}
        except Exception as e:  # network hiccups: retry; anything else is reported in the manifest
            err = f"{type(e).__name__}: {e}"
            if attempt == ATTEMPTS:
                traceback.print_exc()
            else:
                time.sleep(10 * attempt)
    return {"product_id": pid, "year": year, "s2_path": s2_path, "aef_path": out_path, "status": "failed",
            "error": err, "seconds": round(time.time() - t0, 1)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", help="override data_root in configs/data.yaml")
    ap.add_argument("--years", type=int, nargs="+", help="only scenes from these years (default: all published)")
    ap.add_argument("--scenes", nargs="+", help="only these product IDs")
    ap.add_argument("--limit", type=int, help="at most this many scenes (for a pilot)")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    cfg = load_data_config(data_root=args.data_root)
    aef_dir = cfg.check_writable_path(cfg.aef_dir)
    years = [y for y in (args.years or cfg.aef_years) if y in cfg.aef_years]
    if args.years and set(args.years) - set(years):
        print(f"no published AEF layer for {sorted(set(args.years) - set(years))}; see aef.years in configs/data.yaml")

    yr = scene_years(cfg.dataset_root / "phisat2_acquisitions.csv")
    scenes = []
    for s2 in sorted((cfg.dataset_root / "s2_phisat2_pairs").glob("*/sentinel2/sentinel2_*_12bands_10m.tif")):
        pid = s2.parts[-3]
        if args.scenes and pid not in args.scenes:
            continue
        scenes.append((pid, yr[pid], s2))
    by_year = pd.Series([y for _, y, _ in scenes]).value_counts().sort_index().to_dict()
    todo = [(p, y, s) for p, y, s in scenes if y in years]
    print(f"{len(scenes)} S2 scenes (by year: {by_year}); {len(todo)} in years {years}")

    jobs = []
    for pid, year, s2 in todo:
        out = cfg.check_writable_path(aef_dir / pid / f"aef_{pid}_{year}_10m.tif")
        if not out.exists():
            jobs.append((pid, year, str(s2), str(out)))
    done = len(todo) - len(jobs)
    jobs = jobs[: args.limit] if args.limit else jobs
    print(f"{done} already downloaded; {len(jobs)} to do with {args.workers} workers")

    download_index(cfg.aef_index_url, cfg.check_writable_path(cfg.aef_index_csv))

    manifest = cfg.check_writable_path(cfg.aef_manifest_csv)
    old = pd.read_csv(manifest, dtype={"product_id": str}) if manifest.exists() else pd.DataFrame()
    rows = []
    t0 = time.time()
    with ProcessPoolExecutor(args.workers, initializer=_init_worker,
                             initargs=(str(cfg.aef_index_csv), years)) as ex:
        futs = [ex.submit(_run, *j) for j in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            rows.append(r)
            gb = r.get("bytes", 0) / 1e9
            print(f"[{i}/{len(jobs)}] {r['product_id']} {r['year']} {r['status']} {r['seconds']} s {gb:.2f} GB "
                  f"aef_valid={r.get('aef_valid_fraction', float('nan')):.3f} {r['error']}", flush=True)
            # Rewrite the manifest after every scene, so an interrupted run keeps what finished.
            new = pd.DataFrame(rows)
            keep = old[~old.product_id.isin(new.product_id)] if len(old) else old
            pd.concat([keep, new], ignore_index=True).sort_values("product_id").to_csv(manifest, index=False)

    failed = [r["product_id"] for r in rows if r["status"] != "ok"]
    print(f"finished in {(time.time() - t0) / 60:.1f} min; {len(rows) - len(failed)} ok, {len(failed)} failed {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
