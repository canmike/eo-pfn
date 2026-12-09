"""Anchor PFN: an axial transformer over pixels x support anchors with per-class tokens (experiment 7).

One transformer pass per episode, one row per pixel, one column per support anchor, one temporary token per class
observed in the support. The input never contains an embedding channel, only cosine similarities to anchors, so any
encoder with a spatial feature grid (of any width) plugs in, and a channel permutation or orthogonal rotation applied
to support and queries alike leaves every input unchanged (for a fixed anchor selection).

1. Input: support and query pixel embeddings of one frozen encoder (bilinearly upsampled token grid), minus the
   support mean, L2-normalised. A = 32 anchors are drawn from the labelled support, spread over the observed classes
   (round-robin over classes, random within a class). Pixel i is represented by T_ia = z_i . z_a; a shared MLP
   1 -> 256 -> 256 maps each scalar to a token, and a learned [PIXEL] token is appended: (A + 1) tokens per row.
2. 12 blocks, width 256, 8 heads, pre-LayerNorm and residuals, each with four operations:
   - attention across anchors: within a row, the A anchor tokens and [PIXEL] attend to one another;
   - attention across pixels: within a column, support rows attend to support rows and query rows attend to support
     rows (queries never see each other);
   - FFN 256 -> 1024 -> 256 (GELU) on every token;
   - class-token update: per observed class c, the mean of LN([PIXEL]) over its support members, projected (256 ->
     256) to u_c, is added to the [PIXEL] state of each member. This is the only way labels enter.
3. Variable-way prediction: logit(q, c) = (W_q h_q) . (W_c u_c) / sqrt(256) with the final query [PIXEL] state h_q
   and the last block's class tokens u_c; softmax over the classes observed in the support.

Support states never depend on queries, so `encode_support` caches each block's column keys/values and the class
tokens once, and `predict` runs query pixels in chunks.

Written by a Claude agent (Claude Code), 2026-12-09.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

NEG = -1e4    # logit of slots that are not in the episode


@dataclass
class AnchorPFNConfig:
    n_slots: int = 10
    n_anchors: int = 32
    dim: int = 256
    depth: int = 12
    heads: int = 8
    ffn_dim: int = 1024
    query_chunk: int = 2048   # query pixels per chunk in `predict`


def select_anchors(ys: torch.Tensor, n: int, gen: torch.Generator | None = None) -> torch.Tensor:
    """(B, N) support slots -> (B, min(n, N)) anchor indices spread over the observed classes: every class's
    rank-0 pixel first, then rank-1, ... (random order within a class and among equal ranks)."""
    b, m = ys.shape
    dev = ys.device
    u = torch.rand(b, m, generator=gen, device=dev)
    order = (ys.float() + u).argsort(dim=1)                      # by class, random within a class
    ys_sorted = ys.gather(1, order)
    counts = F.one_hot(ys, int(ys.max()) + 1).sum(1)             # (B, C)
    start = counts.cumsum(1) - counts
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(m, device=dev).expand(b, m) - start.gather(1, ys_sorted))
    key = rank.float() + torch.rand(b, m, generator=gen, device=dev)
    return key.topk(min(n, m), dim=1, largest=False).indices


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads, self.dh = heads, dim // heads
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, 2 * dim)
        self.o = nn.Linear(dim, dim)

    def keys_values(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x (M, N, d) -> k, v (M, heads, N, dh)."""
        m, n, _ = x.shape
        k, v = self.kv(x).view(m, n, 2, self.heads, self.dh).permute(2, 0, 3, 1, 4)
        return k, v

    def forward(self, x: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """x (M, N, d) attends to k, v (M, heads, Nk, dh)."""
        m, n, d = x.shape
        q = self.q(x).view(m, n, self.heads, self.dh).transpose(1, 2)
        return self.o(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(m, n, d))


class Block(nn.Module):
    def __init__(self, cfg: AnchorPFNConfig):
        super().__init__()
        d = cfg.dim
        self.ln_row, self.row_attn = nn.LayerNorm(d), Attention(d, cfg.heads)
        self.ln_col, self.col_attn = nn.LayerNorm(d), Attention(d, cfg.heads)
        self.ln_ffn = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, cfg.ffn_dim), nn.GELU(), nn.Linear(cfg.ffn_dim, d))
        self.ln_cls, self.cls_proj = nn.LayerNorm(d), nn.Linear(d, d)

    def row(self, x: torch.Tensor) -> torch.Tensor:
        """Attention across anchors: x (B, R, T, d), within each row."""
        b, r, t, d = x.shape
        h = self.ln_row(x).reshape(b * r, t, d)
        return x + self.row_attn(h, *self.row_attn.keys_values(h)).view(b, r, t, d)

    def column_kv(self, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Keys/values of the support rows s (B, Ns, T, d) for attention across pixels: (B*T, heads, Ns, dh)."""
        b, n, t, d = s.shape
        return self.col_attn.keys_values(self.ln_col(s).transpose(1, 2).reshape(b * t, n, d))

    def column(self, x: torch.Tensor, kv) -> torch.Tensor:
        """Attention across pixels: rows x (B, R, T, d) attend, column by column, to the support rows' kv."""
        b, r, t, d = x.shape
        h = self.ln_col(x).transpose(1, 2).reshape(b * t, r, d)
        return x + self.col_attn(h, *kv).view(b, t, r, d).transpose(1, 2)

    def feed_forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.ffn(self.ln_ffn(x))

    def class_tokens(self, s: torch.Tensor, onehot: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Class-token update of the support rows s (B, Ns, T, d); onehot (B, Ns, C) -> (new s, u (B, C, d))."""
        h = self.ln_cls(s[:, :, 0])                               # [PIXEL] states
        mean = onehot.transpose(1, 2) @ h.to(onehot.dtype) / onehot.sum(1).clamp(min=1)[..., None]
        u = self.cls_proj(mean)
        pixel = s[:, :, :1] + (onehot @ u.to(onehot.dtype)).to(s.dtype)[:, :, None]
        return torch.cat([pixel, s[:, :, 1:]], 2), u


@dataclass
class AnchorSupport:
    mean: torch.Tensor        # (B, 1, D) support mean
    anchors: torch.Tensor     # (B, A, D) centred, unit-norm anchor embeddings
    kv: list                  # per block: column keys/values of the support rows
    u: torch.Tensor           # (B, C, d) class tokens of the last block
    slot_mask: torch.Tensor   # (B, C)


class AnchorPFN(nn.Module):
    def __init__(self, cfg: AnchorPFNConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.dim
        self.embed = nn.Sequential(nn.Linear(1, d), nn.GELU(), nn.Linear(d, d))
        self.pixel_token = nn.Parameter(torch.randn(d) * 0.02)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.depth))
        self.ln_q, self.ln_u = nn.LayerNorm(d), nn.LayerNorm(d)
        self.w_q = nn.Linear(d, d, bias=False)
        self.w_c = nn.Linear(d, d, bias=False)

    def tokens(self, z: torch.Tensor, anchors: torch.Tensor) -> torch.Tensor:
        """z (B, N, D) unit vectors, anchors (B, A, D) -> (B, N, A + 1, d): [PIXEL] then one token per anchor."""
        with torch.autocast(z.device.type, enabled=False):
            sim = z @ anchors.transpose(1, 2)                     # (B, N, A), float32
        t = self.embed(sim[..., None])
        return torch.cat([self.pixel_token.to(t.dtype).expand(*t.shape[:2], 1, -1), t], 2)

    def encode_support(self, xs: torch.Tensor, ys: torch.Tensor, slot_mask: torch.Tensor,
                       anchor_idx: torch.Tensor | None = None, gen: torch.Generator | None = None) -> AnchorSupport:
        """xs (B, Ns, D) support embeddings, ys (B, Ns) slots, slot_mask (B, C); anchors drawn with `gen` unless
        `anchor_idx` (B, A) is given."""
        with torch.autocast(xs.device.type, enabled=False):
            xs = xs.float()
            mean = xs.mean(1, keepdim=True)
            zs = F.normalize(xs - mean, dim=-1)
            if anchor_idx is None:
                anchor_idx = select_anchors(ys, self.cfg.n_anchors, gen)
            anchors = zs.gather(1, anchor_idx[..., None].expand(-1, -1, zs.shape[-1]))
        onehot = F.one_hot(ys, slot_mask.shape[1]).float()
        s = self.tokens(zs, anchors)
        kv, u = [], None
        for blk in self.blocks:
            s = blk.row(s)
            kv.append(blk.column_kv(s))
            s = blk.feed_forward(blk.column(s, kv[-1]))
            s, u = blk.class_tokens(s, onehot)
        return AnchorSupport(mean, anchors, kv, u, slot_mask)

    def predict(self, st: AnchorSupport, xq: torch.Tensor) -> torch.Tensor:
        """xq (B, Q, D) query embeddings -> (B, Q, C) logits (NEG for slots not in the episode), in chunks."""
        c = self.cfg.query_chunk
        return torch.cat([self._predict(st, xq[:, i:i + c]) for i in range(0, xq.shape[1], c)], 1)

    def _predict(self, st: AnchorSupport, xq: torch.Tensor) -> torch.Tensor:
        with torch.autocast(xq.device.type, enabled=False):
            zq = F.normalize(xq.float() - st.mean, dim=-1)
        q = self.tokens(zq, st.anchors)
        for blk, kv in zip(self.blocks, st.kv):
            q = blk.feed_forward(blk.column(blk.row(q), kv))
        hq = self.w_q(self.ln_q(q[:, :, 0]))
        hc = self.w_c(self.ln_u(st.u))
        logits = (hq.float() @ hc.float().transpose(1, 2)) / math.sqrt(self.cfg.dim)
        return logits.masked_fill(~st.slot_mask[:, None, :], NEG)

    def forward(self, xs, ys, xq, slot_mask, anchor_idx=None, gen=None) -> torch.Tensor:
        return self.predict(self.encode_support(xs, ys, slot_mask, anchor_idx, gen), xq)
