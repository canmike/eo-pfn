"""Column-set PFN (experiment 9a): canonicalisation invariance, any feature width, chunked inference, loss, method."""
import torch

from eo_pfn.eval.incontext import ColSetPFNMethod, FeatureTransform, SplitData, p1_tasks, run
from eo_pfn.models.pfn_colset import NEG, ColSetPFN, ColSetPFNConfig, canonicalise, colset_loss

SMALL = dict(n_components=8, dim=32, depth=2, heads=4, ffn_dim=64, id_dim=4, target_chunk=1)


def _grids(b=2, k=2, t=3, g=6, d=12, n_cls=3, seed=0):
    """Support/target token grids with class structure, support slots on a 24 x 24 label grid (4 x 4 px per token)."""
    gen = torch.Generator().manual_seed(seed)
    centers = torch.randn(n_cls, d, generator=gen) * 2
    lab_s = torch.randint(0, n_cls, (b, k, g, g), generator=gen)
    lab_t = torch.randint(0, n_cls, (b, t, g, g), generator=gen)
    fs = centers[lab_s] + 0.5 * torch.randn(b, k, g, g, d, generator=gen)
    ft = centers[lab_t] + 0.5 * torch.randn(b, t, g, g, d, generator=gen)
    up = lambda lab: lab.repeat_interleave(4, -2).repeat_interleave(4, -1)  # noqa: E731
    sm = torch.zeros(b, 10, dtype=torch.bool)
    sm[:, :n_cls] = True
    return fs, up(lab_s), sm, ft, up(lab_t)


def _model(**kw):
    torch.manual_seed(0)
    return ColSetPFN(ColSetPFNConfig(**{**SMALL, **kw})).eval()


def _gen(seed=1):
    return torch.Generator().manual_seed(seed)


def test_canonicalise_is_invariant_to_rotation_and_permutation():
    fs, _, _, ft, _ = _grids()
    xs, xt = fs.flatten(1, 3), ft.flatten(1, 3)
    ref = canonicalise(xs, xt, 8)
    for kind in ("rotation", "permutation"):
        tf = FeatureTransform(kind, xs.shape[-1], seed=3)
        out = canonicalise(tf(xs), tf(xt), 8)
        for a, b in zip(out, ref):
            assert torch.allclose(a, b, atol=1e-5), kind


def test_canonicalise_whitens_and_handles_narrow_features():
    fs, _, _, ft, _ = _grids(d=5)
    zs, zt, desc = canonicalise(fs.flatten(1, 3), ft.flatten(1, 3), 8)
    assert zs.shape[-1] == zt.shape[-1] == desc.shape[1] == 5          # min(n_components, D)
    z = torch.cat([zs, zt], 1)
    assert torch.allclose(z.var(1, unbiased=False), torch.ones(2, 5), atol=1e-4)
    assert (desc[..., 0].diff(dim=1) <= 1e-6).all()                       # variance share decreasing


def test_model_is_invariant_to_rotation_and_permutation():
    fs, ys, sm, ft, _ = _grids()
    m = _model()
    ref = m.predict(fs, ys, sm, ft, gen=_gen())
    for kind in ("rotation", "permutation"):
        tf = FeatureTransform(kind, fs.shape[-1], seed=5)
        out = m.predict(tf(fs), ys, sm, tf(ft), gen=_gen())
        assert torch.allclose(out, ref, atol=1e-4), kind


def test_any_feature_width_and_unused_slots():
    m = _model()
    for d in (5, 12, 40):
        fs, ys, sm, ft, _ = _grids(d=d)
        out = m.predict(fs, ys, sm, ft, gen=_gen())
        assert out.shape == (2, 3, 10, 6, 6) and torch.isfinite(out).all()
        assert (out[:, :, 3:] == NEG).all()


def test_chunked_prediction_equals_joint_forward():
    fs, ys, sm, ft, _ = _grids(t=5)
    m = _model()
    joint = m(fs, ys, sm, ft, gen=_gen())
    chunked = m.predict(fs, ys, sm, ft, gen=_gen())
    assert torch.allclose(joint, chunked, atol=1e-5)


def test_training_step_with_support_subsampling():
    fs, ys, sm, ft, yt = _grids()
    yt = yt.clone()
    yt[:, :, :4] = -100                                                  # unlabelled rows are ignored
    m = _model(grad_checkpoint=True).train()
    logits = m(fs, ys, sm, ft, gen=_gen(), max_support_tokens=20, flip_p=0.5)
    loss, parts = colset_loss(logits, yt, out_size=24)
    loss.backward()
    assert torch.isfinite(loss) and set(parts) == {"ce", "dice"}
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters() if p.requires_grad)


def _split(n=12, per=6, d=8, n_cls=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    centers = torch.randn(n_cls, d, generator=g) * 3
    lab14 = torch.randint(0, n_cls, (n, 14, 14), generator=g)
    labels = torch.nn.functional.interpolate(lab14[:, None].float(), size=128, mode="nearest")[:, 0].to(torch.uint8)
    feats = (centers[lab14] + 0.3 * torch.randn(n, 14, 14, d, generator=g)).half()
    return SplitData(feats, labels, [("a", 0, per), ("b", per, n)])


def test_method_runs_seeded_and_with_query_stride():
    data = _split()
    tasks = p1_tasks(data, k=1, seeds=[0], max_targets=2)
    m = ColSetPFNMethod(_model(target_chunk=4))
    a = m(data.feats[:1], data.labels[:1], data.feats[1:3], seed=2)
    b = m(data.feats[:1], data.labels[:1], data.feats[1:3], seed=2)
    assert a.shape == (2, 128, 128) and torch.equal(a, b)
    res = run(ColSetPFNMethod(_model(target_chunk=4), query_stride=4), tasks, data, data)
    assert 0 <= res["mIoU_mean"] <= 1


def test_column_descriptor_variants():
    fs, ys, sm, ft, _ = _grids()
    outs = {}
    for desc in ("share_rank", "rank", "none"):
        m = _model(col_desc=desc)
        outs[desc] = m.predict(fs, ys, sm, ft, gen=_gen())
        assert torch.isfinite(outs[desc]).all()
    assert not torch.allclose(outs["share_rank"], outs["rank"])
    try:
        _model(col_desc="spectrum")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown col_desc accepted")


def test_method_pools_other_grids_to_its_grid():
    data = _split()
    f14 = data.feats[:3]
    f28 = f14.repeat_interleave(2, 1).repeat_interleave(2, 2)       # 28 x 28 grid whose 2 x 2 means are f14
    m = ColSetPFNMethod(_model(target_chunk=4), grid=f14.shape[1])
    a = m(f14[:1], data.labels[:1], f14[1:3], seed=2)
    b = m(f28[:1], data.labels[:1], f28[1:3], seed=2)
    assert torch.equal(a, b)
