"""PFN episodes built on the GPU from cached features.

`EpisodeSampler` (tabular PFN): labelled context pixels and query pixels.
`PatchEpisodeSampler` (decoder PFN): labelled support patches and target patches (whole token grids and label maps).

One tabular episode (see docs/EXPERIMENTS.md):
- patches: *scene-local* (k context patches and 4 query patches of one scene) or *global* (k context patches from
  across the split, 4 query patches from one scene that is not among them);
- classes: those present in the context, optionally a random subset (>= 2), mapped to random label slots
  0..C_MAX-1, so a slot never has a fixed meaning;
- context: `n_context` labelled pixels of the context patches with a class of the episode (uniform for scene-local,
  class-balanced for global episodes);
- queries: `n_query` valid pixels of the query patches; pixels whose class is not in the episode get QUERY_IGNORE;
- features: pixel embeddings = bilinear upsampling of the token grid (eo_pfn.data.features), optionally with one random
  transform of the feature dimensions for the whole episode (`feature_transform`): a permutation of the dims
  ("permutation", experiment 4) or a Haar-random orthogonal rotation of the embedding vectors ("rotation",
  experiment 5). Support/context and targets/queries of an episode always get the same transform.

Written by a Claude agent (Claude Code), 2026-12-08.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from eo_pfn.data.features import PixelFeatures
from eo_pfn.data.s2lc import IGNORE_INDEX, NUM_CLASSES, PATCH_SIZE

C_MAX = 10            # label slots: 9 Dynamic World classes + 1 spare
QUERY_IGNORE = -100   # query pixels without a slot in the episode (cross_entropy's default ignore_index)
FEATURE_TRANSFORMS = ("none", "permutation", "rotation")


def random_orthogonal(dim: int, n: int, gen: torch.Generator, device) -> torch.Tensor:
    """(n, dim, dim) Haar-random orthogonal matrices: QR of Gaussian matrices with the sign fix (Mezzadri 2007)."""
    a = torch.randn(n, dim, dim, generator=gen, device=device)
    q, r = torch.linalg.qr(a)
    return q * torch.sign(torch.diagonal(r, dim1=-2, dim2=-1)).unsqueeze(-2)


def rotate_episodes(gen: torch.Generator, *xs: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Rotate the embedding vectors (last axis) of each episode (first axis) by its own random orthogonal matrix,
    the same matrix for all of `xs`. Computed in float32 outside autocast, returned in the input dtype."""
    b, d, dev = xs[0].shape[0], xs[0].shape[-1], xs[0].device
    rot = random_orthogonal(d, b, gen, dev)
    with torch.autocast(dev.type, enabled=False):
        return tuple(torch.bmm(x.float().reshape(b, -1, d), rot).reshape(x.shape).to(x.dtype) for x in xs)


def _check_transform(kind: str) -> str:
    if kind not in FEATURE_TRANSFORMS:
        raise ValueError(f"feature_transform must be one of {FEATURE_TRANSFORMS}, got {kind!r}")
    return kind
PIXELS = PATCH_SIZE * PATCH_SIZE


@dataclass
class EpisodeBatch:
    xc: torch.Tensor          # (B, Nc, D) context pixel embeddings
    yc: torch.Tensor          # (B, Nc) context label slots
    xq: torch.Tensor          # (B, Nq, D) query pixel embeddings
    yq: torch.Tensor          # (B, Nq) query label slots or QUERY_IGNORE
    slot_mask: torch.Tensor   # (B, C_MAX) bool, slots used in the episode
    slot_class: torch.Tensor  # (B, C_MAX) Dynamic World class of each slot, -1 if unused
    pc: torch.Tensor          # (B, Nc) patch row of each context pixel (similarity PFN: leave-one-patch-out)


def weighted_choice(weights: torch.Tensor, k: int, gen: torch.Generator) -> torch.Tensor:
    """k indices drawn with probability proportional to `weights`; without replacement when possible
    (Gumbel top-k), with replacement when fewer than k weights are positive."""
    n_pos = int((weights > 0).sum())
    if n_pos >= k:
        u = torch.rand(weights.shape, generator=gen, device=weights.device).clamp_(1e-20, 1.0)
        keys = torch.log(weights) - torch.log(-torch.log(u))
        return keys.topk(k).indices
    return torch.multinomial(weights, k, replacement=True, generator=gen)


def sample_pixels(labels: torch.Tensor, patches: torch.Tensor, allowed: torch.Tensor, n: int, balanced: bool,
                  gen: torch.Generator) -> tuple[torch.Tensor, ...]:
    """n pixels of `patches` whose label is allowed (`allowed`: bool over 0..255).

    Returns (patch, row, col, label), each (n,). `balanced`: every allowed class present gets the same total weight.
    """
    lab = labels[patches].reshape(-1).long()
    idx = allowed[lab].nonzero().squeeze(1)
    if len(idx) == 0:
        raise ValueError("no pixel with an allowed label")
    cls = lab[idx]
    if balanced:
        counts = torch.bincount(cls, minlength=256).float()
        w = 1.0 / counts[cls]
    else:
        w = torch.ones(len(idx), device=lab.device)
    sel = idx[weighted_choice(w, n, gen)]
    pix = sel % PIXELS
    return patches[sel // PIXELS], pix // PATCH_SIZE, pix % PATCH_SIZE, lab[sel]


def present_classes(labels: torch.Tensor, patches: torch.Tensor) -> np.ndarray:
    """Dynamic World classes (0..8) present in `patches`."""
    counts = torch.bincount(labels[patches].reshape(-1).long(), minlength=256)[:NUM_CLASSES]
    return (counts > 0).nonzero().squeeze(1).cpu().numpy()


class PatchChooser:
    """Context/support and query/target patch rows of one episode, from scenes = (start, end) row ranges."""

    def __init__(self, scenes: list[tuple[int, int]], n_rows: int, rng: np.random.Generator):
        self.scenes, self.n_rows, self.rng = scenes, n_rows, rng

    def local(self, k: int, n_q: int) -> tuple[np.ndarray, np.ndarray] | None:
        """k context and n_q query patches of one scene that has at least k + n_q patches (None if none has)."""
        ok = [(s, e) for s, e in self.scenes if e - s >= k + n_q]
        if not ok:
            return None
        s, e = ok[self.rng.integers(len(ok))]
        rows = s + self.rng.permutation(e - s)[:k + n_q]
        return rows[:k], rows[k:]

    def global_(self, k: int, n_q: int) -> tuple[np.ndarray, np.ndarray]:
        """n_q query patches of one scene, k context patches drawn from all other scenes."""
        ok = [(s, e) for s, e in self.scenes if e - s >= n_q]
        s, e = ok[self.rng.integers(len(ok))]
        qry = s + self.rng.permutation(e - s)[:n_q]
        k = min(k, self.n_rows - (e - s))
        ctx = self.rng.choice(self.n_rows - (e - s), size=k, replace=False)
        return np.where(ctx >= s, ctx + (e - s), ctx), qry  # skip the query scene's rows


def relabel(classes: np.ndarray, rng: np.random.Generator, device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Random slots for `classes`: (class_to_slot (256,) with QUERY_IGNORE elsewhere, slot_mask (C_MAX,),
    slot_class (C_MAX,) with -1 for unused slots)."""
    slots = torch.as_tensor(rng.permutation(C_MAX)[:len(classes)], device=device)
    cls = torch.as_tensor(np.asarray(classes), device=device, dtype=torch.long)
    class_to_slot = torch.full((256,), QUERY_IGNORE, dtype=torch.long, device=device)
    class_to_slot[cls] = slots
    slot_mask = torch.zeros(C_MAX, dtype=torch.bool, device=device)
    slot_mask[slots] = True
    slot_class = torch.full((C_MAX,), -1, dtype=torch.long, device=device)
    slot_class[slots] = cls
    return class_to_slot, slot_mask, slot_class


class EpisodeSampler:
    """Random training episodes from one split held on the GPU.

    feats: (N, G, G, D) token grids; labels: (N, 128, 128) uint8; scenes: (product_id, start, end) row ranges.
    """

    def __init__(self, feats: torch.Tensor, labels: torch.Tensor, scenes: list[tuple[str, int, int]], *,
                 p_local: float = 0.7, k_local: tuple[int, int] = (1, 16), k_global: tuple[int, int] = (8, 64),
                 n_query_patches: int = 4, p_class_subset: float = 0.3, feature_transform: str = "none",
                 seed: int = 0):
        self.pf = PixelFeatures(feats)
        self.labels = labels
        self.dev = labels.device
        self.p_local, self.k_local, self.k_global = p_local, k_local, k_global
        self.nqp, self.p_subset, self.transform = n_query_patches, p_class_subset, _check_transform(feature_transform)
        self.rng = np.random.default_rng(seed)
        self.gen = torch.Generator(device=self.dev)
        self.gen.manual_seed(seed)
        self.chooser = PatchChooser([(s, e) for _, s, e in scenes], labels.shape[0], self.rng)

    def _patches(self) -> tuple[np.ndarray, np.ndarray, bool]:
        """(context rows, query rows, class-balanced context?)"""
        if self.rng.random() < self.p_local:
            k = int(self.rng.integers(self.k_local[0], self.k_local[1] + 1))
            for kk in range(k, 0, -1):  # fewer context patches if no scene is large enough
                got = self.chooser.local(kk, self.nqp)
                if got is not None:
                    return got[0], got[1], False
        k = int(self.rng.integers(self.k_global[0], self.k_global[1] + 1))
        return (*self.chooser.global_(k, self.nqp), True)

    def _episode(self, n_context: int, n_query: int):
        for _ in range(10):
            ctx, qry, balanced = self._patches()
            ctx_t = torch.as_tensor(ctx, device=self.dev)
            classes = present_classes(self.labels, ctx_t)
            if len(classes) >= 2:
                break
        if len(classes) >= 3 and self.rng.random() < self.p_subset:
            classes = self.rng.choice(classes, size=int(self.rng.integers(2, len(classes) + 1)), replace=False)
        class_to_slot, slot_mask, slot_class = relabel(classes, self.rng, self.dev)
        allowed = class_to_slot >= 0
        valid = torch.ones(256, dtype=torch.bool, device=self.dev)
        valid[IGNORE_INDEX] = False

        pc, rc, cc, lc = sample_pixels(self.labels, ctx_t, allowed, n_context, balanced, self.gen)
        pq, rq, cq, lq = sample_pixels(self.labels, torch.as_tensor(qry, device=self.dev), valid, n_query, False,
                                       self.gen)
        xc, xq = self.pf.gather(pc, rc, cc), self.pf.gather(pq, rq, cq)
        if self.transform == "permutation":
            perm = torch.randperm(xc.shape[-1], generator=self.gen, device=self.dev)
            xc, xq = xc[:, perm], xq[:, perm]
        return xc, class_to_slot[lc], xq, class_to_slot[lq], slot_mask, slot_class, pc

    def sample(self, batch_size: int, n_context: int, n_query: int) -> EpisodeBatch:
        parts = list(zip(*(self._episode(n_context, n_query) for _ in range(batch_size))))
        b = EpisodeBatch(*(torch.stack(p) for p in parts))
        if self.transform == "rotation":  # batched: one QR call for all episodes
            b.xc, b.xq = rotate_episodes(self.gen, b.xc, b.xq)
        return b


@dataclass
class PatchEpisodeBatch:
    fs: torch.Tensor          # (B, K, G, G, D) support token grids
    ys: torch.Tensor          # (B, K, H, W) support label slots, QUERY_IGNORE = unlabelled / not an episode class
    ft: torch.Tensor          # (B, T, G, G, D) target token grids
    yt: torch.Tensor          # (B, T, H, W) target label slots, QUERY_IGNORE as above
    slot_mask: torch.Tensor   # (B, C_MAX)
    slot_class: torch.Tensor  # (B, C_MAX)


def support_classes(labels: torch.Tensor, rows: torch.Tensor, min_pixels: int) -> np.ndarray:
    """Dynamic World classes with at least `min_pixels` labelled pixels in the patches `rows`."""
    counts = torch.bincount(labels[rows].reshape(-1).long(), minlength=256)[:NUM_CLASSES]
    return (counts >= min_pixels).nonzero().squeeze(1).cpu().numpy()


class PatchEpisodeSampler:
    """Random training episodes of whole patches for the decoder PFN, from one split held on the GPU.

    Per episode: K support patches and T target patches, scene-local (probability `p_local`) or global (support from
    other scenes than the targets'); episode classes = support classes with >= `min_pixels` pixels (optionally a
    random subset of >= 2), relabelled to random slots; optionally one random permutation of the feature dims or one
    random rotation of the embedding vectors (`feature_transform`). K and T are the same for all episodes of a batch.
    """

    def __init__(self, feats: torch.Tensor, labels: torch.Tensor, scenes: list[tuple[str, int, int]], *,
                 p_local: float = 0.7, p_class_subset: float = 0.3, min_pixels: int = 16,
                 feature_transform: str = "none", seed: int = 0):
        self.feats, self.labels, self.dev = feats, labels, labels.device
        self.p_local, self.p_subset, self.min_pixels = p_local, p_class_subset, min_pixels
        self.transform = _check_transform(feature_transform)
        self.rng = np.random.default_rng(seed)
        self.gen = torch.Generator(device=self.dev)
        self.gen.manual_seed(seed)
        self.chooser = PatchChooser([(s, e) for _, s, e in scenes], labels.shape[0], self.rng)

    def _episode(self, k: int, t: int):
        for _ in range(10):
            got = self.chooser.local(k, t) if self.rng.random() < self.p_local else None
            sup, tgt = got if got is not None else self.chooser.global_(k, t)
            sup_t = torch.as_tensor(sup, device=self.dev)
            classes = support_classes(self.labels, sup_t, self.min_pixels)
            if len(classes) >= 2:
                break
        if len(classes) == 0:
            classes = present_classes(self.labels, sup_t)
        if len(classes) >= 3 and self.rng.random() < self.p_subset:
            classes = self.rng.choice(classes, size=int(self.rng.integers(2, len(classes) + 1)), replace=False)
        class_to_slot, slot_mask, slot_class = relabel(classes, self.rng, self.dev)
        tgt_t = torch.as_tensor(tgt, device=self.dev)
        fs, ft = self.feats[sup_t], self.feats[tgt_t]
        if self.transform == "permutation":
            perm = torch.randperm(fs.shape[-1], generator=self.gen, device=self.dev)
            fs, ft = fs[..., perm], ft[..., perm]
        ys = class_to_slot[self.labels[sup_t].long()]
        yt = class_to_slot[self.labels[tgt_t].long()]
        return fs, ys, ft, yt, slot_mask, slot_class

    def sample(self, batch_size: int, n_support: int, n_targets: int) -> PatchEpisodeBatch:
        parts = list(zip(*(self._episode(n_support, n_targets) for _ in range(batch_size))))
        b = PatchEpisodeBatch(*(torch.stack(p) for p in parts))
        if self.transform == "rotation":  # batched: one QR call for all episodes
            b.fs, b.ft = rotate_episodes(self.gen, b.fs, b.ft)
        return b
