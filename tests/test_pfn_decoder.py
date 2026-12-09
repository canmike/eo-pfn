"""Decoder PFN: shapes, slot masking, independence of targets, support order, prototypes, loss."""
import torch

from eo_pfn.data.episodes import PatchEpisodeSampler, QUERY_IGNORE
from eo_pfn.models.pfn_decoder import DecoderPFN, DecoderPFNConfig, decoder_loss

C = 10


def _model():
    torch.manual_seed(0)
    return DecoderPFN(DecoderPFNConfig(in_dim=16, dim=64, heads=4, ffn_dim=128, pixel_layers=1,
                                       decoder_layers=3)).eval()


def _episode(b=2, k=3, t=2, g=7, d=16, h=28):
    gen = torch.Generator().manual_seed(1)
    fs, ft = torch.randn(b, k, g, g, d, generator=gen), torch.randn(b, t, g, g, d, generator=gen)
    ys = torch.randint(0, 3, (b, k, h, h), generator=gen)
    ys[:, :, :2] = QUERY_IGNORE
    mask = torch.zeros(b, C, dtype=torch.bool)
    mask[:, :3] = True
    return fs, ys, mask, ft


def test_shapes_and_slot_mask():
    m = _model()
    fs, ys, mask, ft = _episode()
    with torch.no_grad():
        outs = m(fs, ys, mask, ft, all_layers=True)
    assert len(outs) == 1 + 3
    assert outs[-1].shape == (2, 2, C, 28, 28)  # 4G with G = 7
    assert torch.isinf(outs[-1][:, :, 3:]).all() and torch.isfinite(outs[-1][:, :, :3]).all()


def test_targets_independent_and_chunkable():
    m = _model()
    fs, ys, mask, ft = _episode(t=3)
    with torch.no_grad():
        cache = m.encode_support(fs, ys, mask)
        full = m.decode(cache, ft)
        parts = torch.cat([m.decode(cache, ft[:, :1]), m.decode(cache, ft[:, 1:])], 1)
        torch.testing.assert_close(full, parts, rtol=1e-4, atol=1e-4)


def test_support_order_irrelevant():
    m = _model()
    fs, ys, mask, ft = _episode(k=4)
    perm = torch.randperm(4)
    with torch.no_grad():
        torch.testing.assert_close(m(fs, ys, mask, ft), m(fs[:, perm], ys[:, perm], mask, ft), rtol=1e-4, atol=1e-4)


def test_support_labels_matter():
    m = _model()
    fs, ys, mask, ft = _episode()
    ys2 = torch.where(ys >= 0, (ys + 1) % 3, ys)
    with torch.no_grad():
        assert not torch.allclose(m(fs, ys, mask, ft), m(fs, ys2, mask, ft))


def test_loss_backward():
    m = _model().train()
    fs, ys, mask, ft = _episode()
    yt = torch.randint(0, 3, (2, 2, 28, 28))
    yt[:, :, 0] = QUERY_IGNORE
    loss, parts = decoder_loss(m(fs, ys, mask, ft, all_layers=True), yt, mask, out_size=28)
    loss.backward()
    assert torch.isfinite(loss) and set(parts) == {"bce", "dice", "ce"}
    assert all(p.grad is not None for n, p in m.named_parameters() if p.requires_grad)


def test_patch_sampler():
    gen = torch.Generator().manual_seed(0)
    n, per = 24, 6
    feats = torch.randn(n, 14, 14, 8, generator=gen)
    labels = torch.randint(0, 9, (n, 128, 128), generator=gen, dtype=torch.uint8)
    labels[:, :4] = 255
    scenes = [(f"s{i}", i * per, (i + 1) * per) for i in range(n // per)]
    s = PatchEpisodeSampler(feats, labels, scenes, feature_transform="permutation", seed=0)
    b = s.sample(3, 2, 2)
    assert b.fs.shape == (3, 2, 14, 14, 8) and b.ft.shape == (3, 2, 14, 14, 8)
    assert b.ys.shape == (3, 2, 128, 128) and b.yt.shape == (3, 2, 128, 128)
    for i in range(3):
        used = b.slot_mask[i]
        assert used[b.ys[i][b.ys[i] >= 0]].all() and used[b.yt[i][b.yt[i] >= 0]].all()
        assert (b.ys[i][:, :4] == QUERY_IGNORE).all()
        # slots map back to the original classes
        for slot in used.nonzero().squeeze(1).tolist():
            assert 0 <= int(b.slot_class[i, slot]) < 9


def test_patch_sampler_rotation():
    """One random orthogonal rotation per episode, the same for support and targets; patches and labels unchanged."""
    gen = torch.Generator().manual_seed(1)
    n, per, dim = 24, 6, 8
    feats = torch.randn(n, 14, 14, dim, generator=gen)
    labels = torch.randint(0, 9, (n, 128, 128), generator=gen, dtype=torch.uint8)
    scenes = [(f"s{i}", i * per, (i + 1) * per) for i in range(n // per)]
    ref = PatchEpisodeSampler(feats, labels, scenes, feature_transform="none", seed=0).sample(3, 2, 2)
    rot = PatchEpisodeSampler(feats, labels, scenes, feature_transform="rotation", seed=0).sample(3, 2, 2)
    assert torch.equal(ref.ys, rot.ys) and torch.equal(ref.yt, rot.yt) and rot.fs.dtype == feats.dtype
    mats = []
    for i in range(3):
        a, b = ref.fs[i].reshape(-1, dim), rot.fs[i].reshape(-1, dim)
        r = torch.linalg.lstsq(a.double(), b.double()).solution.float()   # the episode's rotation, read back
        assert torch.allclose(r @ r.T, torch.eye(dim), atol=1e-4)          # orthogonal
        assert torch.allclose(ref.ft[i].reshape(-1, dim) @ r, rot.ft[i].reshape(-1, dim), atol=1e-4)  # same for targets
        assert not torch.allclose(a, b, atol=1e-2)
        mats.append(r)
    assert not torch.allclose(mats[0], mats[1], atol=1e-2)                 # a new rotation per episode
    half = PatchEpisodeSampler(feats.half(), labels, scenes, feature_transform="rotation", seed=0).sample(2, 1, 1)
    assert half.fs.dtype == torch.float16
