"""In-context evaluation: tasks, feature transforms, label-shuffle control, method interfaces."""
import numpy as np
import torch

from eo_pfn.eval.incontext import (FeatureTransform, KNNMethod, LogRegMethod, MajorityMethod, SplitData, p1_tasks,
                                   p2_support, p2_tasks, run, shuffled_labels, support_pca, upsample_probs)


def _data(n_scenes=3, per=10, d=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    n = n_scenes * per
    labels = torch.randint(0, 9, (n, 128, 128), generator=g, dtype=torch.uint8)
    labels[:, :3] = 255
    # features carry the class of the token's centre pixel, so a working method beats chance
    centre = labels[:, 4::9, 4::9][:, :14, :14].long().clamp(max=8)
    feats = torch.nn.functional.one_hot(centre, 9).float()[..., :d].half()
    scenes = [(f"s{i}", i * per, (i + 1) * per) for i in range(n_scenes)]
    return SplitData(feats, labels, scenes)


def test_p1_tasks():
    data = _data()
    tasks = p1_tasks(data, k=4, seeds=[0, 1], max_targets=3)
    assert len(tasks) == 3 * 2
    for t in tasks:
        assert len(t.support) == 4 and len(t.targets) == 3 and not set(t.support) & set(t.targets)
        assert len({r // 10 for r in [*t.support, *t.targets]}) == 1  # one scene
    assert p1_tasks(data, k=8, seeds=[0], max_targets=3) == []    # 8 + 4 > 10 patches: skipped


def test_p2_support_covers_classes():
    data = _data()
    rows = p2_support(data, n=12, seed=0, min_fraction=0.05)
    assert len(rows) == 12 and len(set(rows.tolist())) == 12
    present = set(torch.unique(data.labels[torch.as_tensor(rows)]).tolist()) - {255}
    assert present == set(range(9))
    assert sum(len(t.targets) for t in p2_tasks(rows, data, [0], chunk=7)) == 30


def test_feature_transforms():
    x = torch.randn(5, 16)
    perm = FeatureTransform("permutation", 16, seed=1)
    assert sorted(perm.perm.tolist()) == list(range(16))
    rot = FeatureTransform("rotation", 16, seed=1)
    torch.testing.assert_close(rot.rot @ rot.rot.T, torch.eye(16), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(rot(x).norm(dim=1), x.norm(dim=1), atol=1e-4, rtol=1e-4)
    assert torch.equal(FeatureTransform()(x), x)


def test_label_shuffle_and_methods():
    data = _data()
    rows = np.array([0, 1, 2])
    sl = shuffled_labels(data, rows, seed=0)
    assert sl.shape == (3, 128, 128)
    # a permutation of the same maps, no image keeps its own
    match = [[torch.equal(sl[i], data.labels[j]) for j in rows] for i in range(3)]
    assert all(sum(m) == 1 for m in match) and not any(match[i][i] for i in range(3))
    one = shuffled_labels(data, np.array([4]), seed=0)
    assert not torch.equal(one[0], data.labels[4]) and torch.equal(one[0].flatten().sort().values,
                                                                   data.labels[4].flatten().sort().values)
    tasks = p1_tasks(data, k=4, seeds=[0], max_targets=2)
    for m in (KNNMethod(n_context=512), LogRegMethod(n_context=512, iters=20), MajorityMethod(n_context=512)):
        res = run(m, tasks, data, data)
        assert 0 <= res["mIoU_mean"] <= 1 and res["n_tasks"] == len(tasks)
    knn = run(KNNMethod(n_context=2048), tasks, data, data)["mIoU_mean"]
    knn_shuffled = run(KNNMethod(n_context=2048), tasks, data, data, label_shuffle=True)["mIoU_mean"]
    assert knn > knn_shuffled  # the features predict the labels; mismatched labels destroy that


def test_support_pca_is_invariant_to_rotations_and_permutations():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(500, 12, generator=g) * torch.linspace(3, 0.5, 12) + torch.randn(500, 12, generator=g).pow(2)
    q = torch.randn(40, 12, generator=g)
    mean, basis = support_pca(x, 5)
    assert basis.shape == (12, 5)
    ref = (q - mean) @ basis
    assert torch.allclose(basis.T @ basis, torch.eye(5), atol=1e-5)
    for kind, seed in (("rotation", 0), ("permutation", 1)):
        tf = FeatureTransform(kind, 12, seed=seed)
        xt, qt = tf(x), tf(q)
        m2, b2 = support_pca(xt, 5)
        assert torch.allclose((qt - m2) @ b2, ref, atol=1e-4), kind
    assert support_pca(x, 50)[1].shape == (12, 12)     # more dims than features: all of them


def test_upsample_probs_constant_and_split():
    prob = torch.zeros(2, 14, 14, 9)
    prob[0, ..., 3] = 1
    prob[1, :, :7, 1] = 1
    prob[1, :, 7:, 5] = 1
    out = upsample_probs(prob)
    assert out.shape == (2, 128, 128)
    assert (out[0] == 3).all()
    assert (out[1, :, :60] == 1).all() and (out[1, :, 68:] == 5).all()
