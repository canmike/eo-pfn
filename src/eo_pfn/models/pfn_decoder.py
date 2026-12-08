"""Decoder PFN: an in-context, Mask2Former-style segmentation decoder on frozen encoder token maps.

Given labelled *support* patches and unlabelled *target* patches (token grids G x G x D, TerraMind-base: 14 x 14 x 768),
it segments the targets into the classes of the support. Class identities are random label slots per episode, so
nothing in the weights can stand for a fixed class: the class queries are built from the support.

    1. z-score every feature dim with the support's statistics of the episode, project D -> dim
    2. pixel decoder (shared by support and targets): transformer layers on the G x G tokens, learned 2x upsampling
       twice -> multi-scale features {G, 2G, 4G}; mask features at 4G (56 x 56 for TerraMind)
    3. one query per class slot, initialised from its prototype: masked average pooling of the support's mask features
       under the slot's label mask (+ a slot embedding, which only tells the queries apart)
    4. decoder layers, round-robin over the scales (Mask2Former): masked cross-attention to the target features,
       cross-attention to the labelled support tokens at 2G (features + embedding of their slot fractions),
       self-attention among the episode's queries, FFN
    5. mask logits = query embedding . target mask features (4G x 4G); upsampled bilinearly to the patch size outside

`encode_support` runs once per support; `decode` can then segment any number of targets in chunks.

Written by a Claude agent (Claude Code), 2026-12-08.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class DecoderPFNConfig:
    in_dim: int = 768
    dim: int = 256
    heads: int = 8
    ffn_dim: int = 1024
    pixel_layers: int = 2
    decoder_layers: int = 9
    n_slots: int = 10
    clamp: float = 10.0


def sine_pos_2d(h: int, w: int, dim: int, device=None) -> torch.Tensor:
    """DETR-style normalised 2-D sine position embedding, (h * w, dim)."""
    n = dim // 4
    freq = 10000 ** (-torch.arange(n, device=device, dtype=torch.float32) / n)
    ys = (torch.arange(h, device=device, dtype=torch.float32) + 0.5) / h * 2 * math.pi
    xs = (torch.arange(w, device=device, dtype=torch.float32) + 0.5) / w * 2 * math.pi
    py, px = ys[:, None] * freq, xs[:, None] * freq                     # (h, n), (w, n)
    py = torch.cat([py.sin(), py.cos()], -1)[:, None, :].expand(h, w, 2 * n)
    px = torch.cat([px.sin(), px.cos()], -1)[None, :, :].expand(h, w, 2 * n)
    return torch.cat([py, px], -1).reshape(h * w, 4 * n)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.q, self.k, self.v, self.o = (nn.Linear(dim, dim) for _ in range(4))

    def forward(self, q, k, v, mask: torch.Tensor | None = None) -> torch.Tensor:
        """q (B, Nq, d), k/v (B, Nk, d); mask (B, Nq, Nk) or broadcastable, True = may attend."""
        b, nq, d = q.shape
        h = self.heads
        split = lambda t: t.view(b, -1, h, d // h).transpose(1, 2)  # noqa: E731
        out = F.scaled_dot_product_attention(split(self.q(q)), split(self.k(k)), split(self.v(v)),
                                             attn_mask=None if mask is None else mask.unsqueeze(1))
        return self.o(out.transpose(1, 2).reshape(b, nq, d))


class DecoderLayer(nn.Module):
    def __init__(self, dim: int, heads: int, ffn_dim: int):
        super().__init__()
        self.n_tgt, self.n_sup, self.n_self, self.n_ffn = (nn.LayerNorm(dim) for _ in range(4))
        self.tgt_attn, self.sup_attn, self.self_attn = (Attention(dim, heads) for _ in range(3))
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(), nn.Linear(ffn_dim, dim))

    def forward(self, q, q_pos, tgt, tgt_pos, tgt_mask, sup, sup_pos, slot_mask):
        x = self.n_tgt(q)
        q = q + self.tgt_attn(x + q_pos, tgt + tgt_pos, tgt, tgt_mask)
        x = self.n_sup(q)
        q = q + self.sup_attn(x + q_pos, sup + sup_pos, sup)
        x = self.n_self(q)
        q = q + self.self_attn(x + q_pos, x + q_pos, x, slot_mask[:, None, :])
        return q + self.ffn(self.n_ffn(q))


class PixelDecoder(nn.Module):
    def __init__(self, cfg: DecoderPFNConfig):
        super().__init__()
        d = cfg.dim
        self.proj = nn.Linear(cfg.in_dim, d)
        layer = nn.TransformerEncoderLayer(d, cfg.heads, cfg.ffn_dim, dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, cfg.pixel_layers, enable_nested_tensor=False)

        def up():
            return nn.Sequential(nn.ConvTranspose2d(d, d, 2, stride=2), nn.GroupNorm(32, d), nn.GELU(),
                                 nn.Conv2d(d, d, 3, padding=1), nn.GroupNorm(32, d), nn.GELU())
        self.up1, self.up2 = up(), up()
        self.mask_proj = nn.Conv2d(d, d, 1)

    def forward(self, x: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
        """x (N, G, G, in_dim) standardised -> ([f_G, f_2G, f_4G] each (N, d, s, s), mask features (N, d, 4G, 4G))."""
        n, g = x.shape[0], x.shape[1]
        t = self.proj(x).reshape(n, g * g, -1)
        t = self.encoder(t + sine_pos_2d(g, g, t.shape[-1], t.device).to(t.dtype))
        f1 = t.transpose(1, 2).reshape(n, -1, g, g)
        f2 = self.up1(f1)
        f4 = self.up2(f2)
        return [f1, f2, f4], self.mask_proj(f4)


@dataclass
class SupportCache:
    mean: torch.Tensor        # (B, 1, 1, 1, in_dim)
    std: torch.Tensor
    queries: torch.Tensor     # (B, C, d) initial class queries
    slot_mask: torch.Tensor   # (B, C) bool
    sup: torch.Tensor         # (B, K * (2G)^2, d) labelled support tokens
    sup_pos: torch.Tensor     # (1, K * (2G)^2, d)


class DecoderPFN(nn.Module):
    def __init__(self, cfg: DecoderPFNConfig = DecoderPFNConfig()):
        super().__init__()
        self.cfg = cfg
        d, c = cfg.dim, cfg.n_slots
        self.pixel = PixelDecoder(cfg)
        self.proto = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
        self.slot_embed = nn.Embedding(c, d)
        self.label_embed = nn.Linear(c + 1, d)   # slot fractions of a support token (+ unlabelled fraction)
        self.level_embed = nn.Embedding(3, d)
        self.layers = nn.ModuleList(DecoderLayer(d, cfg.heads, cfg.ffn_dim) for _ in range(cfg.decoder_layers))
        self.out_norm = nn.LayerNorm(d)
        self.mask_embed = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))

    # ---- helpers ----
    def _standardise(self, x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        return ((x.float() - mean) / std).clamp(-self.cfg.clamp, self.cfg.clamp)

    def _slot_fractions(self, y: torch.Tensor, size: int) -> torch.Tensor:
        """Label slots (N, H, W) with -100 = unlabelled -> fractions (N, C + 1, size, size); last channel = unlabelled."""
        c = self.cfg.n_slots
        onehot = F.one_hot(torch.where(y >= 0, y, c), c + 1).permute(0, 3, 1, 2).float()
        return F.interpolate(onehot, size=(size, size), mode="area")

    def _masks(self, q: torch.Tensor, mask_feat: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bcd,bdhw->bchw", self.mask_embed(self.out_norm(q)), mask_feat)

    # ---- support ----
    def encode_support(self, fs: torch.Tensor, ys: torch.Tensor, slot_mask: torch.Tensor) -> SupportCache:
        """fs (B, K, G, G, D) support token grids, ys (B, K, H, W) label slots (-100 = ignore), slot_mask (B, C)."""
        b, k, g = fs.shape[:3]
        mean = fs.float().mean((1, 2, 3), keepdim=True)
        std = fs.float().std((1, 2, 3), keepdim=True).clamp(min=1e-6)
        feats, mask_feat = self.pixel(self._standardise(fs, mean, std).flatten(0, 1))
        d = mask_feat.shape[1]
        flat_y = ys.flatten(0, 1)

        # prototypes: masked average pooling of the support mask features under each slot
        s4 = mask_feat.shape[-1]
        frac4 = self._slot_fractions(flat_y, s4)[:, :-1].view(b, k, -1, s4, s4)          # (B, K, C, 4G, 4G)
        mf = mask_feat.view(b, k, d, s4, s4).float()
        area = frac4.sum((1, 3, 4))                                                       # (B, C)
        proto = torch.einsum("bkchw,bkdhw->bcd", frac4, mf) / area.clamp(min=1e-6)[..., None]
        queries = self.proto(proto) + self.slot_embed.weight[None]

        # labelled support tokens at 2G
        s2 = feats[1].shape[-1]
        frac2 = self._slot_fractions(flat_y, s2)                                          # (B*K, C+1, 2G, 2G)
        tok = feats[1] + self.label_embed(frac2.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        sup = tok.flatten(2).transpose(1, 2).reshape(b, k * s2 * s2, d)
        pos = sine_pos_2d(s2, s2, d, fs.device) + self.level_embed.weight[1]
        return SupportCache(mean, std, queries, slot_mask, sup, pos.repeat(k, 1)[None].to(sup.dtype))

    # ---- targets ----
    def decode(self, cache: SupportCache, ft: torch.Tensor, all_layers: bool = False):
        """ft (B, T, G, G, D) target token grids -> mask logits (B, T, C, 4G, 4G); a list over the initial prediction
        and every layer if `all_layers`. Unused slots get -inf."""
        b, t = ft.shape[:2]
        rep = lambda x: x.repeat_interleave(t, 0)  # noqa: E731  (B, ...) -> (B * T, ...)
        feats, mask_feat = self.pixel(self._standardise(ft, cache.mean, cache.std).flatten(0, 1))
        slot_mask = rep(cache.slot_mask)
        q = rep(cache.queries)
        q_pos = self.slot_embed.weight[None].expand_as(q)
        sup = rep(cache.sup)
        levels = []
        for i, f in enumerate(feats):
            s = f.shape[-1]
            levels.append((f.flatten(2).transpose(1, 2),
                           (sine_pos_2d(s, s, f.shape[1], f.device) + self.level_embed.weight[i])[None].to(f.dtype), s))

        def predict(q):
            return self._masks(q, mask_feat).float().masked_fill(~slot_mask[:, :, None, None], float("-inf"))

        out = [predict(q)]
        for i, layer in enumerate(self.layers):
            tgt, tgt_pos, s = levels[i % len(levels)]
            # Mask2Former masked attention: attend where the previous mask is >= 0.5; nowhere -> everywhere
            prev = F.interpolate(out[-1].nan_to_num(neginf=-1e4), size=(s, s), mode="bilinear", align_corners=False)
            attn = (prev.sigmoid() >= 0.5).flatten(2)
            attn = attn | ~attn.any(-1, keepdim=True)
            q = layer(q, q_pos, tgt, tgt_pos, attn, sup, cache.sup_pos, slot_mask)
            out.append(predict(q))
        out = [o.view(b, t, *o.shape[1:]) for o in out]
        return out if all_layers else out[-1]

    def forward(self, fs, ys, slot_mask, ft, all_layers: bool = False):
        return self.decode(self.encode_support(fs, ys, slot_mask), ft, all_layers)


def decoder_loss(logits: list[torch.Tensor], yt: torch.Tensor, slot_mask: torch.Tensor, out_size: int,
                 w_bce: float = 5.0, w_dice: float = 5.0, w_ce: float = 2.0) -> tuple[torch.Tensor, dict]:
    """Mask2Former-style loss summed over all predictions (deep supervision).

    logits: list of (B, T, C, s, s); yt (B, T, H, W) slots (-100 = ignore); slot_mask (B, C).
    Per prediction: w_bce * BCE + w_dice * dice over each used slot's mask (dice only for slots present in the
    target) + w_ce * pixel cross-entropy over the used slots; only labelled pixels of an episode class count.
    Returns (total, parts): parts are detached tensors (mean over predictions), for logging.
    """
    y = yt.flatten(0, 1)
    b, t = yt.shape[:2]
    used = slot_mask.repeat_interleave(t, 0)                                              # (BT, C)
    valid = (y >= 0).unsqueeze(1).float()                                                 # (BT, 1, H, W)
    target = F.one_hot(y.clamp(min=0), used.shape[1]).permute(0, 3, 1, 2).float() * valid
    present = (target.sum((2, 3)) > 0) & used
    n_valid = valid.sum().clamp(min=1)
    total, parts = 0.0, {"bce": 0.0, "dice": 0.0, "ce": 0.0}
    for lg in logits:
        up = F.interpolate(lg.flatten(0, 1).nan_to_num(neginf=-1e4), size=(out_size, out_size), mode="bilinear",
                           align_corners=False)
        bce = F.binary_cross_entropy_with_logits(up, target, reduction="none")
        bce = (bce * valid * used[:, :, None, None]).sum() / (n_valid * used.sum(1).float().mean().clamp(min=1))
        p = up.sigmoid() * valid
        dice = 1 - (2 * (p * target).sum((2, 3)) + 1) / (p.sum((2, 3)) + target.sum((2, 3)) + 1)
        dice = dice[present].mean() if present.any() else up.sum() * 0
        ce = F.cross_entropy(up.masked_fill(~used[:, :, None, None], -1e4), y, ignore_index=-100)
        total = total + w_bce * bce + w_dice * dice + w_ce * ce
        parts["bce"] += bce.detach() / len(logits)
        parts["dice"] += dice.detach() / len(logits)
        parts["ce"] += ce.detach() / len(logits)
    return total, parts
