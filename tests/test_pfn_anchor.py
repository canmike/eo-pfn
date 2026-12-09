"""Anchor PFN: invariance to shared rotations/permutations, label renaming, chunking, anchors, variable way."""
import numpy as np
import torch

from eo_pfn.eval.incontext import AnchorPFNMethod, FeatureTransform, SplitData, p1_tasks, run
from eo_pfn.models.pfn_anchor import NEG, AnchorPFN, AnchorPFNConfig, select_anchors

SMALL = dict(n_anchors=8, dim=32, depth=2, heads=4, ffn_dim=64)


def _episode(b=2, n=64, q=30, d=12, n_cls=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    centers = torch.randn(n_cls, d, generator=g) * 2
    ys = torch.randint(0, n_cls, (b, n), generator=g)
    xs = centers[ys] + torch.randn(b, n, d, generator=g)
    yq = torch.randint(0, n_cls, (b, q), generator=g)
    xq = centers[yq] + torch.randn(b, q, d, generator=g)
    sm = torch.zeros(b, 10, dtype=torch.bool)
    sm[:, :n_cls] = True
    return xs, ys, xq, yq, sm


def _model(**kw):
    torch.manual_seed(0)
    return AnchorPFN(AnchorPFNConfig(**{**SMALL, **kw})).eval()


def test_invariant_to_shared_rotation_and_permutation():
    xs, ys, xq, _, sm = _episode()
    m = _model()
    idx = select_anchors(ys, 8, torch.Generator().manual_seed(1))
    ref = m(xs, ys, xq, sm, anchor_idx=idx)
    for kind in ("rotation", "permutation"):
        tf = FeatureTransform(kind, xs.shape[-1], seed=3)
        assert torch.allclose(m(tf(xs), ys, tf(xq), sm, anchor_idx=idx), ref, atol=1e-4), kind


def test_renaming_labels_renames_outputs():
    xs, ys, xq, _, sm = _episode()
    m = _model()
    idx = select_anchors(ys, 8, torch.Generator().manual_seed(1))
    ref = m(xs, ys, xq, sm, anchor_idx=idx)
    perm = torch.tensor([6, 0, 9])                             # slot 0 -> 6, 1 -> 0, 2 -> 9
    sm2 = torch.zeros_like(sm)
    sm2[:, perm] = True
    out = m(xs, perm[ys], xq, sm2, anchor_idx=idx)
    assert torch.allclose(out[..., perm], ref[..., :3], atol=1e-4)
    assert (out[..., [1, 2, 3, 4, 5, 7, 8]] == NEG).all()


def test_chunked_cached_prediction_and_query_independence():
    xs, ys, xq, _, sm = _episode(q=50)
    idx = select_anchors(ys, 8, torch.Generator().manual_seed(1))
    ref = _model(query_chunk=4096)(xs, ys, xq, sm, anchor_idx=idx)
    m = _model(query_chunk=7)
    assert torch.allclose(m(xs, ys, xq, sm, anchor_idx=idx), ref, atol=1e-5)
    xq2 = xq.clone()
    xq2[:, 0] += 5.0
    assert torch.allclose(m(xs, ys, xq2, sm, anchor_idx=idx)[:, 1:], ref[:, 1:], atol=1e-5)


def test_anchors_spread_over_classes():
    ys = torch.tensor([[0] * 50 + [1] * 5 + [2] * 3])
    idx = select_anchors(ys, 8, torch.Generator().manual_seed(0))[0]
    counts = torch.bincount(ys[0, idx], minlength=3)
    assert counts.tolist() == [3, 3, 2] or counts.min() >= 2   # round-robin over classes
    assert len(set(idx.tolist())) == 8
    assert select_anchors(ys[:, :5], 8).shape == (1, 5)         # fewer support pixels than anchors


def test_variable_way_any_width_and_gradients():
    m = AnchorPFN(AnchorPFNConfig(**SMALL))
    for n_cls, d in ((2, 5), (7, 40)):
        xs, ys, xq, yq, sm = _episode(n_cls=n_cls, d=d)
        logits = m(xs, ys, xq, sm, gen=torch.Generator().manual_seed(0))
        assert logits.shape == (2, 30, 10) and (logits[..., n_cls:] == NEG).all()
        torch.nn.functional.cross_entropy(logits.flatten(0, 1), yq.flatten()).backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters())


def test_full_size_parameter_count():
    n = sum(p.numel() for p in AnchorPFN(AnchorPFNConfig()).parameters())
    assert 13.3e6 < n < 13.8e6, n


def test_method_end_to_end():
    g = torch.Generator().manual_seed(0)
    n, per, d = 12, 6, 8
    centers = torch.randn(3, d, generator=g) * 3
    lab14 = torch.randint(0, 3, (n, 14, 14), generator=g)
    labels = torch.nn.functional.interpolate(lab14[:, None].float(), size=128, mode="nearest")[:, 0].to(torch.uint8)
    feats = (centers[lab14] + 0.3 * torch.randn(n, 14, 14, d, generator=g)).half()
    data = SplitData(feats, labels, [("a", 0, per), ("b", per, n)])
    tasks = p1_tasks(data, k=1, seeds=[0], max_targets=2)
    m = _model(query_chunk=5000)
    r1 = run(AnchorPFNMethod(m, n_context=256), tasks, data, data)
    r2 = run(AnchorPFNMethod(m, n_context=256, transform=FeatureTransform("rotation", d, seed=0)), tasks, data, data)
    assert np.isclose(r1["mIoU_mean"], r2["mIoU_mean"], atol=1e-3)   # same anchors (seeded) -> same predictions
