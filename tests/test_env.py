"""Smoke test: the core packages import and the TerraMind backbone is registered."""


def test_imports():
    import eo_pfn  # noqa: F401
    import lightning  # noqa: F401
    import pandas  # noqa: F401
    import pyarrow  # noqa: F401
    import rasterio  # noqa: F401
    import torch  # noqa: F401


def test_terramind_registered():
    from terratorch.registry import BACKBONE_REGISTRY

    assert "terramind_v1_base" in BACKBONE_REGISTRY
