"""Similarity PFN: a pixel-level in-context head that sees only cosine similarities and support labels.

Experiment 6 (docs/EXPERIMENTS.md). The learned parameters never touch an embedding, only similarities between
embeddings of one encoder, so one head can serve encoders of any width, and its predictions are invariant to a
rotation or permutation applied to support and query embeddings alike (up to float precision and neighbour ties).

Per episode (support pixels with labels and patch ids, query pixels; all embeddings from the same encoder):
1. Subtract the support mean from every embedding and L2-normalise it (no per-channel z-scoring, which would break
   rotation invariance).
2. Support reliability, from K_SS = Z_S Z_S^T: for every support pixel the max and the mean top-8 similarity to
   same-class and to other-class support pixels (4 statistics), excluding the pixel's own patch when the support has
   other patches and only the pixel itself otherwise; statistics without any candidate are 0 with an availability
   flag of 0 (2 flags).
3. Query-class matching, from K_qS = z_q Z_S^T: per class of the episode the 16 most similar support pixels of that
   class (fewer if the class has fewer). Each match (cosine, the 4 statistics, the 2 flags) goes through a shared
   MLP 7 -> 32 -> 32; mean and max over the matches give a 64-d descriptor per query-class pair.
4. The descriptor plus the strongest similarity to a competing class (65-d) goes through a shared MLP 65 -> 32 -> 1,
   a correction to the Laplace-smoothed cosine-kNN vote (10 neighbours):
       logit(q, c) = log p_kNN(c | q, S) + g(u_qc).
   The last layer of g starts at zero, so the untrained model is the matched kNN baseline. Softmax over the episode's
   classes; both MLPs are shared across classes, so class slots can be relabelled freely in every episode.

Query pixels are processed in chunks against the same support (no query sees another).

Written by a Claude agent (Claude Code), 2026-12-09.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

NEG = -1e4          # logit of slots that are not in the episode
N_STATS, N_FLAGS = 4, 2


@dataclass
class SimilarityPFNConfig:
    n_slots: int = 10
    k_vote: int = 10          # neighbours of the initial cosine-kNN vote
    k_match: int = 16         # support matches per query pixel and class
    k_rel: int = 8            # neighbours of the mean top-k reliability statistics
    hidden: int = 32
    alpha: float = 1.0        # Laplace smoothing of the kNN vote
    query_chunk: int = 4096   # query pixels per chunk (per episode)
    support_chunk: int = 2048  # support rows of K_SS per chunk


@dataclass
class SupportState:
    mean: torch.Tensor        # (B, 1, D) support mean
    z: torch.Tensor           # (B, N, D) centred, unit-norm support embeddings
    y: torch.Tensor           # (B, N) support label slots (>= 0)
    rel: torch.Tensor         # (B, N, 6) reliability statistics and flags


def _top_stats(sim: torch.Tensor, allowed: torch.Tensor, k: int):
    """Over the allowed entries of the last axis: (max, mean of the top k, available) each (...,)."""
    v = sim.masked_fill(~allowed, float("-inf")).topk(min(k, sim.shape[-1]), dim=-1).values
    fin = torch.isfinite(v)
    n = fin.sum(-1)
    avail = n > 0
    vmax = torch.where(avail, v[..., 0], torch.zeros_like(v[..., 0]))
    vmean = v.masked_fill(~fin, 0.0).sum(-1) / n.clamp(min=1)
    return vmax, vmean, avail.float()


def support_reliability(z: torch.Tensor, y: torch.Tensor, pid: torch.Tensor, k: int = 8,
                        chunk: int = 2048) -> torch.Tensor:
    """z (B, N, D) unit vectors, y (B, N) slots, pid (B, N) patch ids -> (B, N, 6):
    [max same, mean top-k same, max other, mean top-k other, same available, other available]."""
    n = z.shape[1]
    multi = (pid != pid[:, :1]).any(1)[:, None, None]          # the support has more than one patch
    ar = torch.arange(n, device=z.device)
    out = []
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        sim = z[:, s:e] @ z.transpose(1, 2)                      # (B, c, N)
        same = y[:, s:e, None] == y[:, None, :]
        excl = torch.where(multi, pid[:, s:e, None] == pid[:, None, :], (ar[s:e, None] == ar[None, :])[None])
        smax, smean, savail = _top_stats(sim, same & ~excl, k)
        omax, omean, oavail = _top_stats(sim, ~same & ~excl, k)
        out.append(torch.stack([smax, smean, omax, omean, savail, oavail], -1))
    return torch.cat(out, 1)


class SimilarityPFN(nn.Module):
    def __init__(self, cfg: SimilarityPFNConfig):
        super().__init__()
        self.cfg = cfg
        h = cfg.hidden
        self.phi = nn.Sequential(nn.Linear(1 + N_STATS + N_FLAGS, h), nn.GELU(), nn.Linear(h, h))
        self.g = nn.Sequential(nn.Linear(2 * h + 1, h), nn.GELU(), nn.Linear(h, 1))
        nn.init.zeros_(self.g[-1].weight)
        nn.init.zeros_(self.g[-1].bias)

    # all similarity computations in float32 outside autocast: bf16 cosines would reorder neighbours
    def encode_support(self, xs: torch.Tensor, ys: torch.Tensor, pid: torch.Tensor) -> SupportState:
        """xs (B, N, D) support embeddings, ys (B, N) slots, pid (B, N) patch ids."""
        with torch.autocast(xs.device.type, enabled=False):
            xs = xs.float()
            mean = xs.mean(1, keepdim=True)
            z = F.normalize(xs - mean, dim=-1)
            rel = support_reliability(z, ys, pid, self.cfg.k_rel, self.cfg.support_chunk)
        return SupportState(mean, z, ys, rel)

    def predict(self, st: SupportState, xq: torch.Tensor, slot_mask: torch.Tensor,
                knn_only: bool = False) -> torch.Tensor:
        """xq (B, Q, D) query embeddings, slot_mask (B, C) -> (B, Q, C) logits (NEG for slots not in the episode)."""
        with torch.autocast(xq.device.type, enabled=False):
            zq = F.normalize(xq.float() - st.mean, dim=-1)
            c = self.cfg.query_chunk
            return torch.cat([self._predict(st, zq[:, i:i + c], slot_mask, knn_only)
                              for i in range(0, zq.shape[1], c)], 1)

    def forward(self, xs, ys, xq, slot_mask, pid, knn_only: bool = False) -> torch.Tensor:
        return self.predict(self.encode_support(xs, ys, pid), xq, slot_mask, knn_only)

    def knn_log_prob(self, sim: torch.Tensor, ys: torch.Tensor, slot_mask: torch.Tensor) -> torch.Tensor:
        """Laplace-smoothed vote of the k_vote most similar support pixels (ties broken by similarity)."""
        b, q, n = sim.shape
        top, idx = sim.topk(min(self.cfg.k_vote, n), dim=-1)
        oh = F.one_hot(ys.gather(1, idx.reshape(b, -1)).view(b, q, -1), slot_mask.shape[1]).float()
        votes = oh.sum(2) + 1e-3 * (oh * top[..., None]).sum(2)
        n_used = slot_mask.sum(-1).float()[:, None, None]
        p = (votes + self.cfg.alpha) / (votes.sum(-1, keepdim=True) + self.cfg.alpha * n_used)
        return p.log()

    def _predict(self, st: SupportState, zq, slot_mask, knn_only):
        b, q, n = zq.shape[0], zq.shape[1], st.z.shape[1]
        n_slots = slot_mask.shape[1]
        sim = zq @ st.z.transpose(1, 2)                          # (B, Q, N)
        logp = self.knn_log_prob(sim, st.y, slot_mask)
        if knn_only:
            return logp.masked_fill(~slot_mask[:, None, :], NEG)
        km, h = min(self.cfg.k_match, n), self.cfg.hidden
        zeros = sim.new_zeros(b, q, 2 * h)
        desc, best = [], []
        used_any = slot_mask.any(0)
        for c in range(n_slots):
            if not bool(used_any[c]):
                desc.append(zeros)
                best.append(sim.new_full((b, q), float("-inf")))
                continue
            v, i = sim.masked_fill((st.y != c)[:, None, :], float("-inf")).topk(km, dim=-1)   # (B, Q, km)
            valid = torch.isfinite(v)
            rel = st.rel.gather(1, i.reshape(b, -1, 1).expand(-1, -1, st.rel.shape[-1])).view(b, q, km, -1)
            hm = self.phi(torch.cat([v.masked_fill(~valid, 0.0)[..., None], rel], -1))       # (B, Q, km, h)
            w = valid[..., None].float()
            mean = (hm * w).sum(2) / w.sum(2).clamp(min=1)
            mx = hm.masked_fill(~valid[..., None], float("-inf")).max(2).values
            mx = torch.where(valid.any(-1, keepdim=True), mx, torch.zeros_like(mx))
            desc.append(torch.cat([mean, mx], -1))
            best.append(v[..., 0])
        desc = torch.stack(desc, 2)                              # (B, Q, C, 2h)
        best = torch.stack(best, 2).masked_fill(~slot_mask[:, None, :], float("-inf"))      # (B, Q, C)
        t2v, t2i = best.topk(2, dim=-1)
        top_is_c = torch.arange(n_slots, device=sim.device) == t2i[..., :1]
        comp = torch.where(top_is_c, t2v[..., 1:2], t2v[..., :1]).clamp(min=-1.0)          # best competing class
        corr = self.g(torch.cat([desc, comp[..., None]], -1)).squeeze(-1)
        return (logp + corr).masked_fill(~slot_mask[:, None, :], NEG)
