"""Episode sampler: no leakage between context and queries, consistent slots, feature permutation."""
import numpy as np
import pytest
import torch

from eo_pfn.data.episodes import C_MAX, QUERY_IGNORE, EpisodeSampler, sample_pixels
from eo_pfn.data.s2lc import IGNORE_INDEX


def _toy(n_scenes=6, per_scene=8, dim=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    n = n_scenes * per_scene
    # every token's features encode its patch index in dim 0, so context/query patches can be read back
    feats = torch.randn(n, 14, 14, dim, generator=g)
    feats[..., 0] = torch.arange(n, dtype=torch.float32).view(n, 1, 1)
    labels = torch.randint(0, 9, (n, 128, 128), generator=g, dtype=torch.uint8)
    labels[:, :8] = IGNORE_INDEX
    scenes = [(f"s{i}", i * per_scene, (i + 1) * per_scene) for i in range(n_scenes)]
    return feats, labels, scenes


def test_context_and_query_patches_disjoint():
    feats, labels, scenes = _toy()
    for p_local in (1.0, 0.0):
        s = EpisodeSampler(feats, labels, scenes, p_local=p_local, k_local=(1, 3), k_global=(2, 4), seed=1)
        for _ in range(20):
            b = s.sample(2, 64, 32)
            for i in range(2):
                ctx = set(b.xc[i, :, 0].round().long().tolist())
                qry = set(b.xq[i, :, 0].round().long().tolist())
                assert not ctx & qry
                if p_local == 1.0:  # same scene
                    assert len({p // 8 for p in ctx | qry}) == 1
                else:  # query scene not used for context
                    assert not {p // 8 for p in ctx} & {p // 8 for p in qry}


def test_slots_consistent():
    feats, labels, scenes = _toy()
    s = EpisodeSampler(feats, labels, scenes, p_class_subset=1.0, seed=2)
    b = s.sample(8, 128, 64)
    assert b.xc.shape == (8, 128, 6) and b.xq.shape == (8, 64, 6)
    for i in range(8):
        used = b.slot_mask[i]
        assert used.sum() >= 2 and (b.slot_class[i][used] >= 0).all() and (b.slot_class[i][~used] == -1).all()
        assert used[b.yc[i]].all()                       # context labels only use the episode's slots
        q = b.yq[i][b.yq[i] != QUERY_IGNORE]
        assert used[q].all()
        assert int(b.yc.max()) < C_MAX


def test_sampled_labels_match_pixels():
    feats, labels, scenes = _toy()
    gen = torch.Generator().manual_seed(0)
    allowed = torch.zeros(256, dtype=torch.bool)
    allowed[[2, 5]] = True
    p, r, c, lab = sample_pixels(labels, torch.tensor([3, 7]), allowed, 500, True, gen)
    assert torch.equal(labels[p, r, c].long(), lab)
    assert set(lab.tolist()) <= {2, 5} and set(p.tolist()) <= {3, 7}
    # balanced: both classes roughly equally often
    frac = (lab == 2).float().mean().item()
    assert 0.35 < frac < 0.65


def test_feature_shuffle_same_permutation_for_context_and_queries():
    feats, labels, scenes = _toy(dim=6)
    feats[:] = torch.arange(6, dtype=torch.float32)  # dim j holds the value j everywhere
    s = EpisodeSampler(feats, labels, scenes, feature_transform="permutation", seed=3)
    b = s.sample(8, 32, 16)
    perms = set()
    for i in range(8):
        perm = b.xc[i, 0].round().long()
        assert sorted(perm.tolist()) == list(range(6))           # a permutation of the dims
        assert (b.xc[i] == b.xc[i, 0]).all() and (b.xq[i] == b.xc[i, 0]).all()  # same one for context and queries
        perms.add(tuple(perm.tolist()))
    assert len(perms) > 1                                         # a new permutation per episode
    s_off = EpisodeSampler(feats, labels, scenes, feature_transform="none", seed=3)
    assert (s_off.sample(2, 8, 8).xq[:, 0] == torch.arange(6.0)).all()


def test_feature_rotation_same_for_context_and_queries():
    feats, labels, scenes = _toy(dim=6)
    ref = EpisodeSampler(feats, labels, scenes, feature_transform="none", seed=3).sample(4, 64, 32)
    rot = EpisodeSampler(feats, labels, scenes, feature_transform="rotation", seed=3).sample(4, 64, 32)
    assert torch.equal(ref.yc, rot.yc) and torch.equal(ref.yq, rot.yq)
    for i in range(4):
        r = torch.linalg.lstsq(ref.xc[i].double(), rot.xc[i].double()).solution.float()
        assert torch.allclose(r @ r.T, torch.eye(6), atol=1e-4)
        assert torch.allclose(ref.xq[i] @ r, rot.xq[i], atol=1e-4)
    with pytest.raises(ValueError):
        EpisodeSampler(feats, labels, scenes, feature_transform="shuffle")
