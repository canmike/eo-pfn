"""EO-PFN attention structure: chunked queries = joint pass; queries independent; context order irrelevant."""
import torch

from eo_pfn.models.pfn import EOPFN, PFNConfig


def _model():
    torch.manual_seed(0)
    return EOPFN(PFNConfig(in_dim=16, dim=32, depth=2, heads=4, n_slots=10)).eval()


def _batch(b=2, nc=40, nq=12, d=16):
    g = torch.Generator().manual_seed(1)
    return (torch.randn(b, nc, d, generator=g), torch.randint(0, 3, (b, nc), generator=g),
            torch.randn(b, nq, d, generator=g))


def test_queries_independent_and_chunkable():
    m = _model()
    xc, yc, xq = _batch()
    with torch.no_grad():
        full = m(xc, yc, xq)
        ctx = m.encode_context(xc, yc)
        parts = torch.cat([m.predict(ctx, xq[:, :5]), m.predict(ctx, xq[:, 5:])], 1)
        torch.testing.assert_close(full, parts, rtol=1e-5, atol=1e-5)
        xq2 = xq.clone()
        xq2[:, 0] += 10  # change one query
        out2 = m(xc, yc, xq2)
        torch.testing.assert_close(out2[:, 1:], full[:, 1:], rtol=1e-5, atol=1e-5)
        assert not torch.allclose(out2[:, 0], full[:, 0])


def test_context_permutation_invariant():
    m = _model()
    xc, yc, xq = _batch()
    perm = torch.randperm(xc.shape[1])
    with torch.no_grad():
        torch.testing.assert_close(m(xc, yc, xq), m(xc[:, perm], yc[:, perm], xq), rtol=1e-4, atol=1e-4)


def test_slot_mask():
    m = _model()
    xc, yc, xq = _batch()
    mask = torch.zeros(2, 10, dtype=torch.bool)
    mask[:, :3] = True
    with torch.no_grad():
        out = m(xc, yc, xq, mask)
    assert torch.isinf(out[..., 3:]).all() and torch.isfinite(out[..., :3]).all()


def test_context_labels_matter():
    m = _model()
    xc, yc, xq = _batch()
    with torch.no_grad():
        assert not torch.allclose(m(xc, yc, xq), m(xc, (yc + 1) % 3, xq))
