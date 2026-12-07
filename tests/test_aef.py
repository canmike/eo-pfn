"""AEF helpers: dequantisation, south-up windows, tile lookup and the read-only dataset guard."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from affine import Affine

from eo_pfn.config import load_data_config
from eo_pfn.data.aef import AEF_NODATA, dequantize, https_url, src_window, tiles_for


def test_dequantize():
    q = np.array([-128, -127, 0, 1, 127], dtype=np.int8)
    x = dequantize(q)
    assert np.isnan(x[0])
    np.testing.assert_allclose(x[1:], [-(127 / 127.5) ** 2, 0, (1 / 127.5) ** 2, (127 / 127.5) ** 2], rtol=1e-6)


def test_https_url():
    s3 = "s3://us-west-2.opendata.source.coop/tge-labs/aef/v1/annual/2025/10N/x.tiff"
    assert https_url(s3) == "https://data.source.coop/tge-labs/aef/v1/annual/2025/10N/x.tiff"


def test_src_window_south_up():
    class Src:  # a south-up tile like the AEF COGs: origin at the south-west corner, +10 m per row
        crs, width, height = "EPSG:32610", 8192, 8192
        transform = Affine(10, 0, 400_000, 0, 10, 5_000_000)

    w = src_window(Src, "EPSG:32610", (401_000, 5_002_000, 402_000, 5_003_000))
    assert (w.col_off, w.row_off, w.width, w.height) == (99, 199, 102, 102)
    assert src_window(Src, "EPSG:32610", (100_000, 100_000, 101_000, 101_000)) is None


def test_tiles_for():
    idx = pd.DataFrame({"path": ["a", "b", "c"], "year": [2025, 2025, 2024], "crs": ["x"] * 3,
                        "wgs84_west": [0, 10, 0], "wgs84_south": [0, 0, 0], "wgs84_east": [1, 11, 1],
                        "wgs84_north": [1, 1, 1]})
    assert tiles_for(idx, (0.5, 0.5, 0.6, 0.6), 2025) == ["a"]


def test_refuses_writes_into_dataset():
    cfg = load_data_config()
    with pytest.raises(PermissionError):
        cfg.check_writable_path(cfg.dataset_root / "s2_phisat2_pairs" / "x.tif")
    assert cfg.check_writable_path(cfg.aef_dir / "x.tif") == (cfg.aef_dir / "x.tif").resolve()
    with pytest.raises(PermissionError):
        load_data_config(data_root=cfg.dataset_root / "sub")
