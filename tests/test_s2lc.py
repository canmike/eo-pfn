"""Packed memmaps equal the GeoTIFFs; normalisation stats match our band order."""
import numpy as np
import pytest

from eo_pfn.config import load_data_config
from eo_pfn.data.s2lc import S2_BANDS, load_packed_index, packed_paths, read_patch, scene_ranges


def _packed():
    cfg = load_data_config()
    d = cfg.data_root / "packed"
    if not packed_paths(d, "val")["index"].exists():
        pytest.skip("no packed data (run scripts/02_pack_s2lc.py)")
    return cfg, d


@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_packed_equals_geotiff(split):
    cfg, d = _packed()
    idx = load_packed_index(d, split)
    s2 = np.load(packed_paths(d, split)["s2"], mmap_mode="r")
    dw = np.load(packed_paths(d, split)["dw"], mmap_mode="r")
    assert len(idx) == len(s2) == len(dw)
    for r in np.random.default_rng(0).choice(len(idx), size=5, replace=False):
        row = idx.iloc[r]
        assert row["row"] == r
        a, b = read_patch(cfg.s2_lc_root, row["product_id"], row["patch"])
        assert np.array_equal(s2[r], a) and np.array_equal(dw[r], b)
    assert sum(e - s for _, s, e in scene_ranges(idx)) == len(idx)


def test_terramind_band_order():
    from terratorch.models.backbones.terramind.model.terramind_register import PRETRAINED_BANDS
    tm = PRETRAINED_BANDS["untok_sen2l2a@224"]
    assert len(tm) == len(S2_BANDS) == 12
    assert tm[0] == "COASTAL_AEROSOL" and tm[8] == "NIR_NARROW" and tm[9] == "WATER_VAPOR" and tm[-1] == "SWIR_2"
