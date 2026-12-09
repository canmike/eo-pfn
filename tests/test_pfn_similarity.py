"""Similarity PFN: invariance to shared rotations/permutations, kNN start, reliability rules, query independence."""
import numpy as np
import torch

from eo_pfn.eval.incontext import FeatureTransform, SimilarityPFNMethod, SplitData, p1_tasks, run
from eo_pfn.models.pfn_similarity import NEG, SimilarityPFN, SimilarityPFNConfig, support_reliability


def _episode(b=2, n=96, q=40, d=12, n_cls=3, n_patch=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    centers = torch.randn(n_cls, d, generator=g) * 2
    ys = torch.randint(0, n_cls, (b, n), generator=g)
    xs = centers[ys] + torch.randn(b, n, d, generator=g)
    yq = torch.randint(0, n_cls, (b, q), generator=g)
    xq = centers[yq] + torch.randn(b, q, d, generator=g)
    pid = torch.randint(0, n_patch, (b, n), generator=g)
    slot_mask = torch.zeros(b, 10, dtype=torch.bool)
    slot_mask[:, :n_cls] = True
    return xs, ys, xq, yq, slot_mask, pid


def _trained_like(seed=0, **cfg):
    torch.manual_seed(seed)
    m = SimilarityPFN(SimilarityPFNConfig(**cfg))
    torch.nn.init.normal_(m.g[-1].weight, std=0.5)   # a non-zero correction, as after training
    return m.eval()


def test_invariant_to_shared_rotation_and_permutation():
    xs, ys, xq, _, sm, pid = _episode()
    m = _trained_like()
    ref = m(xs, ys, xq, sm, pid)
    for kind in ("rotation", "permutation"):
        tf = FeatureTransform(kind, xs.shape[-1], seed=3)
        out = m(tf(xs), ys, tf(xq), sm, pid)
        assert torch.allclose(out, ref, atol=1e-4), kind


def test_starts_at_matched_knn():
    xs, ys, xq, _, sm, pid = _episode()
    m = SimilarityPFN(SimilarityPFNConfig()).eval()
    full, knn = m(xs, ys, xq, sm, pid), m(xs, ys, xq, sm, pid, knn_only=True)
    assert torch.allclose(full, knn)
    # the vote: plain majority of the 10 nearest support pixels after centring and normalising
    mu = xs.mean(1, keepdim=True)
    zs, zq = torch.nn.functional.normalize(xs - mu, dim=-1), torch.nn.functional.normalize(xq - mu, dim=-1)
    idx = (zq @ zs.transpose(1, 2)).topk(10, -1).indices
    counts = torch.nn.functional.one_hot(ys.gather(1, idx.flatten(1)).view(idx.shape), 10).sum(2)
    top = counts.max(-1).values
    assert (counts.gather(-1, full.argmax(-1, keepdim=True)).squeeze(-1) == top).all()
    assert (full[..., 3:] == NEG).all()                       # slots outside the episode


def test_reliability_excludes_own_patch_or_self():
    # four unit vectors: pixels 0, 1 in patch 0 (class 0), pixel 2 in patch 1 (class 0), pixel 3 in patch 1 (class 1)
    z = torch.nn.functional.normalize(torch.tensor([[1.0, 0, 0], [1.0, 0.1, 0], [0.6, 0.8, 0], [0, 0, 1.0]]), dim=-1)
    y = torch.tensor([0, 0, 0, 1])
    rel = support_reliability(z[None], y[None], torch.tensor([[0, 0, 1, 1]]), k=8)[0]
    # pixel 0: same class only via pixel 2 (pixel 1 shares its patch); other class: pixel 3
    assert torch.isclose(rel[0, 0], z[0] @ z[2]) and torch.isclose(rel[0, 2], z[0] @ z[3])
    # pixel 3: no same-class pixel outside its patch -> unavailable, flag 0
    assert rel[3, 0] == 0 and rel[3, 1] == 0 and rel[3, 4] == 0 and rel[3, 5] == 1
    # one patch: only the pixel itself is excluded, so pixel 0's nearest same-class pixel is pixel 1
    rel1 = support_reliability(z[None], y[None], torch.zeros(1, 4, dtype=torch.long), k=8)[0]
    assert torch.isclose(rel1[0, 0], z[0] @ z[1])
    assert torch.isclose(rel1[0, 1], (z[0] @ z[1] + z[0] @ z[2]) / 2)   # mean over the 2 available, not 8


def test_queries_independent_and_chunking():
    xs, ys, xq, _, sm, pid = _episode(q=50)
    m = _trained_like(query_chunk=7)
    ref = _trained_like(query_chunk=4096)(xs, ys, xq, sm, pid)
    assert torch.allclose(m(xs, ys, xq, sm, pid), ref, atol=1e-5)
    xq2 = xq.clone()
    xq2[:, 0] += 5.0
    out = m(xs, ys, xq2, sm, pid)
    assert torch.allclose(out[:, 1:], ref[:, 1:], atol=1e-5)


def test_slot_relabelling_permutes_logits():
    xs, ys, xq, _, sm, pid = _episode()
    m = _trained_like()
    ref = m(xs, ys, xq, sm, pid)
    perm = torch.tensor([7, 2, 5])                            # class slot 0 -> 7, 1 -> 2, 2 -> 5
    sm2 = torch.zeros_like(sm)
    sm2[:, perm] = True
    out = m(xs, perm[ys], xq, sm2, pid)
    assert torch.allclose(out[..., perm], ref[..., :3], atol=1e-5)


def test_any_width_and_gradients():
    m = SimilarityPFN(SimilarityPFNConfig())
    for d in (5, 40):
        xs, ys, xq, yq, sm, pid = _episode(d=d)
        loss = torch.nn.functional.cross_entropy(m(xs, ys, xq, sm, pid).flatten(0, 1), yq.flatten())
        loss.backward()
    assert m.g[-1].weight.grad.abs().sum() > 0


def test_method_end_to_end():
    g = torch.Generator().manual_seed(0)
    n, per, d = 12, 6, 8
    centers = torch.randn(3, d, generator=g) * 3
    lab14 = torch.randint(0, 3, (n, 14, 14), generator=g)    # labels constant per token, features follow them
    labels = torch.nn.functional.interpolate(lab14[:, None].float(), size=128, mode="nearest")[:, 0].to(torch.uint8)
    feats = (centers[lab14] + 0.3 * torch.randn(n, 14, 14, d, generator=g)).half()
    data = SplitData(feats, labels, [("a", 0, per), ("b", per, n)])
    tasks = p1_tasks(data, k=1, seeds=[0], max_targets=2)
    model = SimilarityPFN(SimilarityPFNConfig(query_chunk=5000))
    full = run(SimilarityPFNMethod(model, n_context=512), tasks, data, data)
    knn = run(SimilarityPFNMethod(model, n_context=512, knn_only=True), tasks, data, data)
    assert np.isclose(full["mIoU_mean"], knn["mIoU_mean"])     # untrained = matched kNN
    assert knn["mIoU_mean"] > 0.3
