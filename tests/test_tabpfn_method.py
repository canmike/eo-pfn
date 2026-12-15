"""Frozen TabPFN as an in-context pixel method (experiment 8). Skipped without the `tabpfn` package or the weights."""
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from eo_pfn.eval.incontext import SplitData, TabPFNMethod, p1_tasks, run

pytest.importorskip("tabpfn")
WEIGHTS = Path(os.environ.get("EOPFN_TABPFN_WEIGHTS", "/dss/dsstbyfs02/pn49cu/pn49cu-dss-0008/di24jef/eo-pfn-data/"
                              "models/tabpfn/tabpfn-v3.5-20260909.safetensors"))
pytestmark = pytest.mark.skipif(not WEIGHTS.exists(), reason=f"no TabPFN weights at {WEIGHTS}")


def _data(n=12, per=6, d=8, n_cls=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    centers = torch.randn(n_cls, d, generator=g) * 3
    lab14 = torch.randint(0, n_cls, (n, 14, 14), generator=g)
    labels = torch.nn.functional.interpolate(lab14[:, None].float(), size=128, mode="nearest")[:, 0].to(torch.uint8)
    feats = (centers[lab14] + 0.3 * torch.randn(n, 14, 14, d, generator=g)).half()
    return SplitData(feats, labels, [("a", 0, per), ("b", per, n)])


def _method(**kw):
    return TabPFNMethod(n_context=256, query_rows=20000,
                        tabpfn_kw={"model_path": str(WEIGHTS), "n_estimators": 1, "device": "cpu", **kw})


def test_fits_in_context_and_predicts_every_pixel():
    data = _data()
    tasks = p1_tasks(data, k=1, seeds=[0], max_targets=2)
    res = run(_method(), tasks, data, data)
    assert res["mIoU_mean"] > 0.5                       # three well-separated classes


def test_single_class_support_predicts_that_class():
    data = _data()
    ls = torch.full((1, 128, 128), 2, dtype=torch.uint8)
    pred = _method()(data.feats[:1], ls, data.feats[1:3], seed=0)
    assert pred.shape == (2, 128, 128) and (pred == 2).all()


def test_seeded():
    data = _data()
    m = _method()
    a = m(data.feats[:2], data.labels[:2], data.feats[2:3], seed=1)
    b = m(data.feats[:2], data.labels[:2], data.feats[2:3], seed=1)
    assert torch.equal(a, b) and np.isin(a.unique().numpy(), [0, 1, 2]).all()


def test_reuses_fit_for_the_same_support_only():
    data = _data()
    m = _method()
    m(data.feats[:2], data.labels[:2], data.feats[2:3], seed=1)
    first = m._last[1]
    m(data.feats[:2], data.labels[:2], data.feats[3:4], seed=1)     # same support, other targets: reused
    assert m._last[1] is first
    m(data.feats[:2], data.labels[:2], data.feats[3:4], seed=2)     # other seed: refitted
    assert m._last[1] is not first


def test_grid_queries_with_pca():
    """Experiment 11: token-grid queries with upsampled probabilities, on a 4-dim PCA of the support."""
    data = _data()
    tasks = p1_tasks(data, k=1, seeds=[0], max_targets=2)
    m = TabPFNMethod(n_context=256, query_rows=20000, pca_dims=4, query_grid=14,
                     tabpfn_kw={"model_path": str(WEIGHTS), "n_estimators": 1, "device": "cpu"})
    res = run(m, tasks, data, data)
    assert res["mIoU_mean"] > 0.5
    pred = m(data.feats[:2], data.labels[:2], data.feats[2:5], seed=0)
    assert pred.shape == (3, 128, 128) and np.isin(pred.unique().numpy(), [0, 1, 2]).all()
