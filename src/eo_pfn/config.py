"""Load the data settings in configs/data.yaml."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_CONFIG = REPO_ROOT / "configs" / "data.yaml"


@dataclass(frozen=True)
class DataConfig:
    dataset_root: Path  # read-only PhiSat-2 / S2 dataset
    data_root: Path     # our writable data folder
    aef_index_url: str
    aef_years: tuple[int, ...]

    # Fixed layout inside data_root (see docs/SETUP.md).
    @property
    def s2_lc_root(self) -> Path:
        """Our copy of the dataset's S2 land-cover part (S2 10 m patches, Dynamic World 10 m labels, splits, index).

        Same layout as dataset_root, so paths relative to the dataset work under either root.
        """
        return self.data_root / "phiesta_s2_lc"

    @property
    def aef_dir(self) -> Path:
        return self.data_root / "aef"

    @property
    def aef_index_csv(self) -> Path:
        return self.aef_dir / "aef_index.csv"

    @property
    def aef_manifest_csv(self) -> Path:
        return self.aef_dir / "manifest.csv"

    def check_writable_path(self, path: str | Path) -> Path:
        """Return `path` resolved; refuse anything inside the read-only dataset."""
        p = Path(path).resolve()
        if p.is_relative_to(self.dataset_root.resolve()):
            raise PermissionError(f"refusing to write inside the read-only dataset: {p}")
        return p


def load_data_config(path: str | Path = DEFAULT_DATA_CONFIG, data_root: str | Path | None = None) -> DataConfig:
    """Read the YAML settings; `data_root` (e.g. from --data-root) overrides the file's value."""
    raw = yaml.safe_load(Path(path).read_text())
    cfg = DataConfig(
        dataset_root=Path(raw["dataset_root"]),
        data_root=Path(data_root or raw["data_root"]),
        aef_index_url=raw["aef"]["index_url"],
        aef_years=tuple(int(y) for y in raw["aef"]["years"]),
    )
    cfg.check_writable_path(cfg.data_root)
    return cfg
