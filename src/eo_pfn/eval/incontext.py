"""In-context evaluation shared by all methods: tasks (P1, P2), methods, controls (see docs/EXPERIMENTS.md).

A *task* is a set of labelled support patches and target patches. Every method receives the same task, as token
grids and label maps, and returns class maps (T, 128, 128) for the targets:
- the decoder PFN and the column-set PFN use the whole support patches;
- the pixel methods (tabular, similarity and anchor PFNs, kNN, logistic regression, majority class) use `n_context` pixels
  sampled from the support patches (uniformly for P1, class-balanced for P2) with the same seed, so they see identical
  pixels;
- the linear probe ignores the support (trained on all train pixels).

Controls: `label_shuffle` permutes the label maps among the task's support patches (same class
statistics, image-label correspondence broken); `FeatureTransform` permutes or
rotates the feature dimensions of support and targets alike.

Written by a Claude agent (Claude Code), 2026-12-08.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from eo_pfn.data.episodes import C_MAX, relabel, sample_pixels, support_classes
from eo_pfn.data.features import PixelFeatures, feature_path, load_to_device
from eo_pfn.data.s2lc import IGNORE_INDEX, NUM_CLASSES, PATCH_SIZE, load_packed_index, packed_paths, scene_ranges
from eo_pfn.eval.metrics import confusion_matrix, scores

# ---------------------------------------------------------------- data and tasks


@dataclass
class SplitData:
    feats: torch.Tensor                    # (N, G, G, D) float16
    labels: torch.Tensor                   # (N, 128, 128) uint8
    scenes: list[tuple[str, int, int]]


def load_split(features_dir: str | Path, packed_dir: str | Path, split: str, device) -> SplitData:
    idx = load_packed_index(packed_dir, split)
    feats = load_to_device(feature_path(features_dir, split), device)
    labels = load_to_device(packed_paths(packed_dir, split)["dw"], device)
    if len(feats) != len(labels) or len(idx) != len(labels):
        raise ValueError(f"{split}: features ({len(feats)}), labels ({len(labels)}), index ({len(idx)}) differ")
    return SplitData(feats, labels, scene_ranges(idx))


def load_encoder_splits(features_root: Path, packed: Path, split: str, encoders: list[str], dev) -> dict[str, SplitData]:
    """One SplitData per encoder (feature dirs under `features_root`), sharing the labels and the scene index."""
    idx = load_packed_index(packed, split)
    labels = load_to_device(packed_paths(packed, split)["dw"], dev)
    out = {}
    for enc in encoders:
        feats = load_to_device(feature_path(Path(features_root) / enc, split), dev)
        if len(feats) != len(labels):
            raise ValueError(f"{enc} {split}: {len(feats)} feature rows, {len(labels)} label rows")
        out[enc] = SplitData(feats, labels, scene_ranges(idx))
    return out


@dataclass
class Task:
    support: np.ndarray        # rows in the support split
    targets: np.ndarray        # rows in the target split
    seed: int
    meta: dict = field(default_factory=dict)


def p1_tasks(data: SplitData, k: int, seeds, max_targets: int, min_targets: int = 4) -> list[Task]:
    """Few-shot in-scene: per scene, k random support patches and up to `max_targets` other patches as targets.
    Scenes with fewer than k + min_targets patches are skipped."""
    tasks = []
    for si, (pid, s, e) in enumerate(data.scenes):
        if e - s < k + min_targets:
            continue
        for seed in seeds:
            rows = s + np.random.default_rng([seed, k, si]).permutation(e - s)
            tasks.append(Task(rows[:k], rows[k:k + max_targets], seed, {"scene": pid, "k": k}))
    return tasks


def p2_support(train: SplitData, n: int = 16, seed: int = 0, min_fraction: float = 0.05) -> np.ndarray:
    """n train patches (seeded) such that every class covers >= min_fraction of at least one of them."""
    rng = np.random.default_rng(seed)
    chosen: list[int] = []
    frac_min = int(min_fraction * PATCH_SIZE * PATCH_SIZE)
    for c in rng.permutation(NUM_CLASSES):
        cand = (train.labels == int(c)).flatten(1).sum(1) >= frac_min
        cand = cand.nonzero().squeeze(1).cpu().numpy()
        cand = np.setdiff1d(cand, chosen)
        if len(cand):
            chosen.append(int(rng.choice(cand)))
    rest = np.setdiff1d(np.arange(len(train.labels)), chosen)
    chosen += rng.choice(rest, size=max(0, n - len(chosen)), replace=False).tolist()
    return np.array(chosen[:n])


def p2_tasks(support: np.ndarray, target: SplitData, seeds, chunk: int = 64) -> list[Task]:
    """Global context: the same support for every target patch of the split, in chunks of `chunk` targets."""
    rows = np.arange(len(target.labels))
    return [Task(support, rows[i:i + chunk], seed, {"chunk": i}) for seed in seeds for i in range(0, len(rows), chunk)]


# ---------------------------------------------------------------- feature transforms (controls)


class FeatureTransform:
    """Identity, a permutation or an orthogonal rotation of the feature dims, the same for support and targets."""

    def __init__(self, kind: str = "identity", dim: int = 768, seed: int = 0, device="cpu"):
        self.kind = kind
        g = torch.Generator().manual_seed(seed)
        if kind == "permutation":
            self.perm = torch.randperm(dim, generator=g).to(device)
        elif kind == "rotation":
            q, r = torch.linalg.qr(torch.randn(dim, dim, generator=g, dtype=torch.float64))
            self.rot = (q * torch.sign(torch.diagonal(r))).float().to(device)
        elif kind != "identity":
            raise ValueError(kind)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.kind == "permutation":
            return x[..., self.perm]
        if self.kind == "rotation":
            return x.float() @ self.rot
        return x


# ---------------------------------------------------------------- methods


def _upsample_argmax(logits: torch.Tensor, slot_class: torch.Tensor, size: int = PATCH_SIZE) -> torch.Tensor:
    """(T, C, s, s) slot logits -> (T, size, size) class map."""
    up = F.interpolate(logits.float().nan_to_num(neginf=-1e4), size=(size, size), mode="bilinear",
                       align_corners=False)
    return slot_class[up.argmax(1)]


class DecoderPFNMethod:
    def __init__(self, model, name: str = "decoder_pfn", transform: FeatureTransform | None = None,
                 min_pixels: int = 16, chunk: int = 16):
        self.model, self.name, self.transform = model.eval(), name, transform or FeatureTransform()
        self.min_pixels, self.chunk = min_pixels, chunk

    @torch.no_grad()
    def __call__(self, fs, ls, ft, seed):
        dev = fs.device
        rows = torch.arange(len(ls), device=dev)
        classes = support_classes(ls, rows, self.min_pixels)
        if len(classes) == 0:
            classes = support_classes(ls, rows, 1)
        class_to_slot, slot_mask, slot_class = relabel(classes, np.random.default_rng(seed), dev)
        ys = class_to_slot[ls.long()]
        fs, ft = self.transform(fs), self.transform(ft)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            cache = self.model.encode_support(fs[None], ys[None], slot_mask[None])
            out = [self.model.decode(cache, ft[None, i:i + self.chunk])[0] for i in range(0, len(ft), self.chunk)]
        return _upsample_argmax(torch.cat(out), slot_class)


class ColSetPFNMethod:
    """Column-set PFN (models/pfn_colset.py, experiment 9) on the whole support patches. Episode classes and slots as
    for the decoder PFN; the random column IDs come from a generator seeded with the task seed. The PCA sees the
    support and all targets of the call (P1: one scene's targets; P2: a chunk of 64 consecutive patches). With
    `query_stride` s > 1, only the centre pixel of every s x s block is kept and fills its block (matched comparison
    with slow pixel methods). Token grids other than `grid` x `grid` (e.g. AlphaEarth at 64 x 64) are area-pooled to
    it first (adaptive average pooling), as the model was trained on 14 x 14 grids."""

    def __init__(self, model, name: str = "pfn_colset", transform: FeatureTransform | None = None,
                 min_pixels: int = 16, query_stride: int = 1, grid: int = 14):
        if PATCH_SIZE % query_stride:
            raise ValueError(f"query_stride {query_stride} does not divide {PATCH_SIZE}")
        self.model, self.name, self.transform = model.eval(), name, transform or FeatureTransform()
        self.min_pixels, self.query_stride, self.grid = min_pixels, query_stride, grid

    def _resample(self, f: torch.Tensor) -> torch.Tensor:
        """(N, G, G, D) -> (N, grid, grid, D) by adaptive average pooling (unchanged if G == grid)."""
        if f.shape[1] == self.grid:
            return f
        pooled = F.adaptive_avg_pool2d(f.permute(0, 3, 1, 2).float(), self.grid)
        return pooled.permute(0, 2, 3, 1).to(f.dtype)

    @torch.no_grad()
    def __call__(self, fs, ls, ft, seed):
        dev = fs.device
        rows = torch.arange(len(ls), device=dev)
        classes = support_classes(ls, rows, self.min_pixels)
        if len(classes) == 0:
            classes = support_classes(ls, rows, 1)
        class_to_slot, slot_mask, slot_class = relabel(classes, np.random.default_rng(seed), dev)
        ys = class_to_slot[ls.long()]
        fs, ft = self._resample(self.transform(fs)), self._resample(self.transform(ft))
        gen = torch.Generator(device=dev)
        gen.manual_seed(int(seed) + 15485863)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            logits = self.model.predict(fs[None], ys[None], slot_mask[None], ft[None], gen=gen)[0]
        pred = _upsample_argmax(logits, slot_class)
        s = self.query_stride
        return pred if s == 1 else upsample_grid(pred[:, s // 2::s, s // 2::s].reshape(len(pred), -1), s)


def query_pixels(pf: PixelFeatures, patch: int, stride: int = 1) -> torch.Tensor:
    """Query embeddings of one target patch: every pixel (stride 1), or the centres of its stride x stride blocks,
    row-major: ((PATCH_SIZE // stride) ** 2, D)."""
    if stride == 1:
        return pf.patch_pixels(patch)
    idx = torch.arange(stride // 2, PATCH_SIZE, stride, device=pf.feats.device)
    rr, cc = torch.meshgrid(idx, idx, indexing="ij")
    return pf.gather(torch.full((rr.numel(),), patch, device=idx.device, dtype=torch.long), rr.reshape(-1), cc.reshape(-1))


def upsample_grid(pred: torch.Tensor, stride: int = 1) -> torch.Tensor:
    """(T, (PATCH_SIZE // stride) ** 2) block predictions -> (T, PATCH_SIZE, PATCH_SIZE), each block filled."""
    g = PATCH_SIZE // stride
    return pred.reshape(-1, g, g).repeat_interleave(stride, 1).repeat_interleave(stride, 2)


class PixelMethod:
    """Base for methods that use `n_context` labelled pixels sampled from the support. With `query_stride` s > 1 only
    the centre pixel of every s x s block of a target is predicted and the block takes its class (for slow methods;
    scored on all pixels as usual)."""

    def __init__(self, name: str, n_context: int = 4096, balanced: bool = False,
                 transform: FeatureTransform | None = None, query_stride: int = 1):
        if PATCH_SIZE % query_stride:
            raise ValueError(f"query_stride {query_stride} does not divide {PATCH_SIZE}")
        self.name, self.n_context, self.balanced = name, n_context, balanced
        self.transform = transform or FeatureTransform()
        self.query_stride = query_stride

    def context(self, fs, ls, seed) -> tuple[torch.Tensor, torch.Tensor]:
        xc, lab, _ = self.context_with_patches(fs, ls, seed)
        return xc, lab

    def context_with_patches(self, fs, ls, seed) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(n, D) embeddings, (n,) classes and (n,) support patch index of the sampled context pixels."""
        gen = torch.Generator(device=fs.device)
        gen.manual_seed(int(seed))
        allowed = torch.ones(256, dtype=torch.bool, device=fs.device)
        allowed[IGNORE_INDEX] = False
        p, r, c, lab = sample_pixels(ls, torch.arange(len(ls), device=fs.device), allowed, self.n_context,
                                     self.balanced, gen)
        return PixelFeatures(fs).gather(p, r, c), lab, p

    @torch.no_grad()
    def __call__(self, fs, ls, ft, seed):
        fs, ft = self.transform(fs), self.transform(ft)
        xc, cc = self.context(fs, ls, seed)
        state = self.fit(xc, cc, seed)
        pf = PixelFeatures(ft)
        return upsample_grid(torch.stack([self.predict(state, query_pixels(pf, i, self.query_stride))
                                          for i in range(len(ft))]), self.query_stride)

    def fit(self, xc, cc, seed):
        raise NotImplementedError

    def predict(self, state, xq) -> torch.Tensor:
        raise NotImplementedError


class TabularPFNMethod(PixelMethod):
    def __init__(self, model, name: str = "tabular_pfn", **kw):
        super().__init__(name, **kw)
        self.model = model.eval()

    def fit(self, xc, cc, seed):
        classes = torch.unique(cc).cpu().numpy()
        class_to_slot, slot_mask, slot_class = relabel(classes, np.random.default_rng(seed), xc.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=xc.device.type == "cuda"):
            ctx = self.model.encode_context(xc[None], class_to_slot[cc][None])
        return ctx, slot_mask, slot_class

    def predict(self, state, xq):
        ctx, slot_mask, slot_class = state
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=xq.device.type == "cuda"):
            logits = self.model.predict(ctx, xq[None], slot_mask[None])[0]
        return slot_class[logits.argmax(-1)]


class SimilarityPFNMethod(PixelMethod):
    """Similarity PFN (models/pfn_similarity.py). `knn_only`: its initial cosine-kNN vote alone, i.e. kNN (k = 10)
    on support-mean-centred, L2-normalised embeddings: the matched baseline (identical preprocessing and pixels)."""

    def __init__(self, model, name: str = "pfn_similarity", knn_only: bool = False, **kw):
        super().__init__(name, **kw)
        self.model, self.knn_only = model.eval(), knn_only

    @torch.no_grad()
    def __call__(self, fs, ls, ft, seed):
        fs, ft = self.transform(fs), self.transform(ft)
        xc, cc, pc = self.context_with_patches(fs, ls, seed)
        classes = torch.unique(cc).cpu().numpy()
        class_to_slot, slot_mask, slot_class = relabel(classes, np.random.default_rng(seed), xc.device)
        st = self.model.encode_support(xc[None], class_to_slot[cc][None], pc[None])
        pf = PixelFeatures(ft)
        out = [slot_class[self.model.predict(st, query_pixels(pf, i, self.query_stride)[None], slot_mask[None],
                                             self.knn_only)[0].argmax(-1)] for i in range(len(ft))]
        return upsample_grid(torch.stack(out), self.query_stride)


class AnchorPFNMethod(PixelMethod):
    """Anchor PFN (models/pfn_anchor.py) on the sampled support pixels; anchors drawn with a seeded generator."""

    def __init__(self, model, name: str = "pfn_anchor", **kw):
        super().__init__(name, **kw)
        self.model = model.eval()

    @torch.no_grad()
    def __call__(self, fs, ls, ft, seed):
        fs, ft = self.transform(fs), self.transform(ft)
        xc, cc = self.context(fs, ls, seed)
        classes = torch.unique(cc).cpu().numpy()
        class_to_slot, slot_mask, slot_class = relabel(classes, np.random.default_rng(seed), xc.device)
        gen = torch.Generator(device=xc.device)
        gen.manual_seed(int(seed) + 104729)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=xc.device.type == "cuda"):
            st = self.model.encode_support(xc[None], class_to_slot[cc][None], slot_mask[None], gen=gen)
            pf = PixelFeatures(ft)
            out = [slot_class[self.model.predict(st, query_pixels(pf, i, self.query_stride)[None])[0].argmax(-1)]
                   for i in range(len(ft))]
        return upsample_grid(torch.stack(out), self.query_stride)


class KNNMethod(PixelMethod):
    def __init__(self, k: int = 10, name: str = "knn", **kw):
        super().__init__(name, **kw)
        self.k = k

    def fit(self, xc, cc, seed):
        return F.normalize(xc.float(), dim=-1), cc

    def predict(self, state, xq):
        xc, cc = state
        sim = F.normalize(xq.float(), dim=-1) @ xc.T
        top, idx = sim.topk(min(self.k, len(cc)), dim=-1)
        votes = F.one_hot(cc[idx], NUM_CLASSES).float().sum(1) + 1e-3 * (
            F.one_hot(cc[idx], NUM_CLASSES).float() * top[..., None]).sum(1)  # ties broken by similarity
        return votes.argmax(-1)


class LogRegMethod(PixelMethod):
    """Multinomial logistic regression on the context pixels (standardised features, L2, L-BFGS)."""

    def __init__(self, l2: float = 1e-3, iters: int = 100, name: str = "logreg", **kw):
        super().__init__(name, **kw)
        self.l2, self.iters = l2, iters

    def fit(self, xc, cc, seed):
        x = xc.float()
        mean, std = x.mean(0), x.std(0).clamp(min=1e-6)
        x = (x - mean) / std
        present = torch.zeros(NUM_CLASSES, dtype=torch.bool, device=x.device)
        present[cc] = True
        w = torch.zeros(x.shape[1], NUM_CLASSES, device=x.device, requires_grad=True)
        b = torch.zeros(NUM_CLASSES, device=x.device, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], max_iter=self.iters, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            logits = (x @ w + b).masked_fill(~present, -1e4)
            loss = F.cross_entropy(logits, cc) + 0.5 * self.l2 * (w ** 2).sum()
            loss.backward()
            return loss

        with torch.enable_grad():
            opt.step(closure)
        return mean, std, w.detach(), b.detach(), present

    def predict(self, state, xq):
        mean, std, w, b, present = state
        return (((xq.float() - mean) / std) @ w + b).masked_fill(~present, -1e4).argmax(-1)


class MajorityMethod(PixelMethod):
    def __init__(self, name: str = "majority", **kw):
        super().__init__(name, **kw)

    def fit(self, xc, cc, seed):
        return torch.bincount(cc, minlength=NUM_CLASSES).argmax()

    def predict(self, state, xq):
        return state.expand(len(xq))


def support_pca(xc: torch.Tensor, dims: int) -> tuple[torch.Tensor, torch.Tensor]:
    """PCA of the context pixels xc (n, D): mean (D,) and basis (D, min(dims, D, n)), principal directions in order of
    variance, each sign fixed so that the projected context has non-negative skewness. The projection
    (x - mean) @ basis is therefore unchanged (up to rounding) by any orthogonal map of the features, permutations
    included."""
    x = xc.float()
    mean = x.mean(0)
    _, _, vh = torch.linalg.svd(x - mean, full_matrices=False)
    basis = vh[:dims].T
    skew = (((x - mean) @ basis) ** 3).mean(0)
    return mean, basis * torch.where(skew < 0, -1.0, 1.0)


def upsample_probs(prob: torch.Tensor) -> torch.Tensor:
    """(T, g, g, C) class probabilities on a grid -> (T, PATCH_SIZE, PATCH_SIZE) class map: bilinear upsampling of
    the probabilities (as the pixel embeddings are upsampled from the token grid), then argmax."""
    up = F.interpolate(prob.permute(0, 3, 1, 2).float(), size=(PATCH_SIZE, PATCH_SIZE), mode="bilinear",
                       align_corners=False)
    return up.argmax(1)


class TabPFNMethod(PixelMethod):
    """Frozen, pretrained TabPFN (Prior Labs, `tabpfn` package; experiments 8 and 11), never trained on our data.

    Per task, the classifier is fitted in context on the same `n_context` support pixels as the other pixel methods
    (raw embeddings and class ids; TabPFN does its own preprocessing and ensembling), then predicts every target
    pixel, `query_rows` rows per call. A support with a single class predicts that class. `tabpfn_kw` goes to
    `TabPFNClassifier` (e.g. model_path, n_estimators, fit_mode); the task seed is its random_state. The last fitted
    classifier is reused while the support pixels and seed stay the same (P2: one support for every target chunk).

    Cheaper variants (experiment 11):
    - `pca_dims` d > 0: support and targets are projected onto the first d principal directions of the context
      pixels (`support_pca`) before TabPFN. This also makes the method invariant to orthogonal maps of the features.
    - `query_grid` g > 0: instead of pixels, the targets' token grid (area-pooled to g x g if it differs) is
      classified; the class probabilities are upsampled bilinearly to 128 x 128 (`upsample_probs`). `query_stride`
      is then unused.
    """

    def __init__(self, name: str = "tabpfn", query_rows: int = 131072, tabpfn_kw: dict | None = None,
                 pca_dims: int = 0, query_grid: int = 0, **kw):
        super().__init__(name, **kw)
        self.query_rows, self.pca_dims, self.query_grid = query_rows, pca_dims, query_grid
        self.tabpfn_kw = dict(tabpfn_kw or {})
        self._last = (None, None)   # (support key, (fitted classifier, PCA or None))

    def _queries(self, ft: torch.Tensor) -> torch.Tensor:
        """(T * n, D) query embeddings of the targets: n = query_grid ** 2 tokens or (128 / query_stride) ** 2 pixels
        per target, row-major."""
        if self.query_grid:
            g = self.query_grid
            if ft.shape[1] != g:
                ft = F.adaptive_avg_pool2d(ft.permute(0, 3, 1, 2).float(), g).permute(0, 2, 3, 1)
            return ft.reshape(-1, ft.shape[-1])
        pf = PixelFeatures(ft)
        return torch.cat([query_pixels(pf, j, self.query_stride) for j in range(len(ft))])

    @torch.no_grad()
    def __call__(self, fs, ls, ft, seed):
        from tabpfn import TabPFNClassifier  # optional dependency, imported only when used

        fs, ft = self.transform(fs), self.transform(ft)
        xc, cc = self.context(fs, ls, seed)
        classes = torch.unique(cc)
        if len(classes) == 1:
            return classes[0].expand(len(ft), PATCH_SIZE, PATCH_SIZE).clone()
        key = (int(seed), tuple(xc.shape), float(xc.double().sum()), float((xc.double() ** 2).sum()),
               tuple(cc.cpu().tolist()))
        if self._last[0] == key:
            clf, pca = self._last[1]
        else:
            pca = support_pca(xc, self.pca_dims) if self.pca_dims else None
            x = (xc.float() - pca[0]) @ pca[1] if pca is not None else xc.float()
            dev = "cuda" if ft.device.type == "cuda" else "cpu"
            clf = TabPFNClassifier(**{"device": dev, "random_state": int(seed), **self.tabpfn_kw})
            clf.fit(x.cpu().numpy(), cc.cpu().numpy())
            self._last = (key, (clf, pca))
        n_q = self.query_grid ** 2 if self.query_grid else (PATCH_SIZE // self.query_stride) ** 2
        per_call = max(1, self.query_rows // n_q)
        out = []
        for i in range(0, len(ft), per_call):
            xq = self._queries(ft[i:i + per_call]).float()
            if pca is not None:
                xq = (xq - pca[0]) @ pca[1]
            xq = xq.cpu().numpy()
            if self.query_grid:
                p = torch.as_tensor(clf.predict_proba(xq), device=ft.device, dtype=torch.float32)
                full = torch.zeros(len(p), NUM_CLASSES, device=ft.device)
                full[:, torch.as_tensor(clf.classes_, device=ft.device, dtype=torch.long)] = p
                g = self.query_grid
                out.append(upsample_probs(full.reshape(-1, g, g, NUM_CLASSES)))
            else:
                out.append(torch.as_tensor(clf.predict(xq), device=ft.device, dtype=torch.long))
        if self.query_grid:
            return torch.cat(out)
        return upsample_grid(torch.cat(out), self.query_stride)


class LinearProbeMethod:
    """Context-free: linear head on the token grid trained on all train pixels (scripts/04b_linear_probe.py)."""

    def __init__(self, probe: dict, name: str = "linear_probe"):
        self.name = name
        self.mean, self.std, self.w, self.b = (probe[k] for k in ("mean", "std", "weight", "bias"))

    @torch.no_grad()
    def __call__(self, fs, ls, ft, seed):
        dev = ft.device
        x = (ft.float() - self.mean.to(dev)) / self.std.to(dev)
        logits = (x @ self.w.to(dev).T + self.b.to(dev)).permute(0, 3, 1, 2)
        return F.interpolate(logits, size=(PATCH_SIZE, PATCH_SIZE), mode="bilinear", align_corners=False).argmax(1)


# ---------------------------------------------------------------- running


def shuffled_labels(support: SplitData, rows: np.ndarray, seed: int) -> torch.Tensor:
    """Control: the support's label maps with the image-label correspondence broken, label statistics kept.

    The label maps are permuted among the task's own support patches without fixed points (a cyclic shift of a random
    order), so every image gets another support patch's map from the same scene. With a single support patch its map
    is rotated by 90 degrees and flipped instead.
    """
    labels = support.labels[torch.as_tensor(rows, device=support.labels.device)]
    if len(rows) == 1:
        return torch.rot90(labels, 1, (-2, -1)).flip(-1)
    order = np.random.default_rng([seed, 7919]).permutation(len(rows))
    src = np.empty(len(rows), dtype=np.int64)
    src[order] = np.roll(order, 1)          # image order[i] gets the map of order[i - 1]
    return labels[torch.as_tensor(src, device=labels.device)]


def run(method, tasks: list[Task], support: SplitData, target: SplitData, label_shuffle: bool = False) -> dict:
    """Confusion matrix per seed over all tasks -> {"per_seed": {seed: scores}, "mIoU_mean", "mIoU_std", ...}."""
    cms: dict[int, torch.Tensor] = {}
    dev = target.labels.device
    for t in tasks:
        srows = torch.as_tensor(t.support, device=dev)
        trows = torch.as_tensor(t.targets, device=dev)
        ls = shuffled_labels(support, t.support, t.seed) if label_shuffle else support.labels[srows]
        pred = method(support.feats[srows], ls, target.feats[trows], t.seed)
        cm = confusion_matrix(pred, target.labels[trows], NUM_CLASSES, IGNORE_INDEX)
        cms[t.seed] = cms.get(t.seed, 0) + cm
    per_seed = {s: scores(cm) for s, cm in cms.items()}
    miou = np.array([v["mIoU"] for v in per_seed.values()])
    acc = np.array([v["accuracy"] for v in per_seed.values()])
    total = scores(sum(cms.values()))
    return {"mIoU_mean": float(miou.mean()), "mIoU_std": float(miou.std()), "accuracy_mean": float(acc.mean()),
            "iou_pooled": total["iou"], "n_tasks": len(tasks), "per_seed": per_seed}
