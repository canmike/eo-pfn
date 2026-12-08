"""EO-PFN v0: a Prior-Fitted Network over pixel rows (experiment 2 in docs/EXPERIMENTS.md).

One transformer over a set of rows (Müller et al. 2022; TabPFN v1). A row is a pixel embedding; context rows also
carry a label slot, query rows a "query" marker. Context rows attend to all context rows, query rows attend to the
context rows only, so queries never influence each other or the context. The context's keys and values are therefore
computed once (`encode_context`) and any number of queries can be predicted from them in chunks (`predict`), which
gives exactly the joint forward pass.

Every feature dimension is standardised with the context's mean and std of the episode, so the model never sees the
encoder's own scales.

Written by a Claude agent (Claude Code), 2026-12-08.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class PFNConfig:
    in_dim: int = 768
    dim: int = 512
    depth: int = 12
    heads: int = 8
    mlp_ratio: int = 4
    n_slots: int = 10
    clamp: float = 10.0   # standardised features are clipped to [-clamp, clamp]


@dataclass
class ContextCache:
    mean: torch.Tensor                             # (B, 1, in_dim)
    std: torch.Tensor                              # (B, 1, in_dim)
    kv: list[tuple[torch.Tensor, torch.Tensor]]    # per block: keys, values (B, heads, Nc, head_dim)


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: int):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, mlp_ratio * dim), nn.GELU(), nn.Linear(mlp_ratio * dim, dim))

    def _split(self, t: torch.Tensor) -> torch.Tensor:  # (B, N, dim) -> (B, heads, N, head_dim)
        b, n, d = t.shape
        return t.view(b, n, self.heads, d // self.heads).transpose(1, 2)

    def _finish(self, h: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        b, _, n, _ = a.shape
        h = h + self.proj(a.transpose(1, 2).reshape(b, n, -1))
        return h + self.mlp(self.norm2(h))

    def context(self, h: torch.Tensor) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        q, k, v = (self._split(t) for t in self.qkv(self.norm1(h)).chunk(3, dim=-1))
        return self._finish(h, F.scaled_dot_product_attention(q, k, v)), (k, v)

    def query(self, h: torch.Tensor, kv: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        d = h.shape[-1]
        q = self._split(F.linear(self.norm1(h), self.qkv.weight[:d], self.qkv.bias[:d]))
        return self._finish(h, F.scaled_dot_product_attention(q, *kv))


class EOPFN(nn.Module):
    def __init__(self, cfg: PFNConfig = PFNConfig()):
        super().__init__()
        self.cfg = cfg
        self.x_embed = nn.Linear(cfg.in_dim, cfg.dim)
        self.y_embed = nn.Embedding(cfg.n_slots + 1, cfg.dim)  # index n_slots marks a query row
        self.blocks = nn.ModuleList(Block(cfg.dim, cfg.heads, cfg.mlp_ratio) for _ in range(cfg.depth))
        self.norm = nn.LayerNorm(cfg.dim)
        self.head = nn.Sequential(nn.Linear(cfg.dim, cfg.dim), nn.GELU(), nn.Linear(cfg.dim, cfg.n_slots))

    def _standardise(self, x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        return ((x.float() - mean) / std).clamp(-self.cfg.clamp, self.cfg.clamp)

    def encode_context(self, xc: torch.Tensor, yc: torch.Tensor) -> ContextCache:
        """xc (B, Nc, in_dim), yc (B, Nc) label slots -> per-block keys/values of the context."""
        mean = xc.float().mean(1, keepdim=True)
        std = xc.float().std(1, keepdim=True).clamp(min=1e-6)
        h = self.x_embed(self._standardise(xc, mean, std)) + self.y_embed(yc)
        kv = []
        for blk in self.blocks:
            h, kv_b = blk.context(h)
            kv.append(kv_b)
        return ContextCache(mean, std, kv)

    def predict(self, ctx: ContextCache, xq: torch.Tensor, slot_mask: torch.Tensor | None = None) -> torch.Tensor:
        """xq (B, Nq, in_dim) -> logits (B, Nq, n_slots) float32; slots outside `slot_mask` (B, n_slots) get -inf."""
        marker = torch.full(xq.shape[:2], self.cfg.n_slots, dtype=torch.long, device=xq.device)
        h = self.x_embed(self._standardise(xq, ctx.mean, ctx.std)) + self.y_embed(marker)
        for blk, kv in zip(self.blocks, ctx.kv):
            h = blk.query(h, kv)
        logits = self.head(self.norm(h)).float()
        if slot_mask is not None:
            logits = logits.masked_fill(~slot_mask[:, None, :], float("-inf"))
        return logits

    def forward(self, xc, yc, xq, slot_mask=None) -> torch.Tensor:
        return self.predict(self.encode_context(xc, yc), xq, slot_mask)
