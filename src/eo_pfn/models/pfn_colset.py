"""Column-set PFN (experiment 9a): an in-context segmenter on frozen encoder token grids that never sees the
encoder's feature basis. Design and motivation: docs/EXPERIMENTS.md, experiment 9.

Per episode: labelled support patches and unlabelled target patches, as token grids (G x G x D, any D) of one
frozen encoder; the support's label maps hold random class slots.

0. Canonicalisation (no parameters, `canonicalise`): PCA on the support and target tokens together (centred on their
   mean), F' = min(n_components, D, N - 1) leading components; each component's sign makes its skewness positive;
   values are whitened (divided by the component's standard deviation). Each column gets a descriptor: log of its
   share of the total variance, and its rank / n_components. An orthogonal change of basis (a permutation included)
   applied to support and targets alike leaves all of this unchanged, up to PCA's sign and degenerate-eigenvalue
   conventions, and D can be anything.
1. Column-set stage (`depth` layers, width `dim`). Every token is a row of F' value cells and one label cell.
   - value cell = MLP(value) + MLP(descriptor) + a random column ID (`id_dim` Gaussian numbers drawn per episode,
     linearly embedded), which lets attention tell the columns apart without giving any column a fixed meaning;
   - label cell = support tokens: linear embedding of the token's slot fractions (+ the unlabelled fraction; a token
     covers about 9 x 9 pixels, so labels are soft); target tokens: a learned "unknown" vector; plus a learned
     label-column vector;
   - each layer (pre-LayerNorm, residuals): attention across the cells of a row; attention across rows within each
     column, where support rows attend to support rows and target rows to support rows only; FFN.
2. Head: the final label-cell state of each target token -> MLP -> one logit per slot (unused slots: NEG), on the
   G x G grid; bilinear upsampling to the patch size is left to the caller (`colset_loss`, the evaluation method).

Support rows never attend to targets, so `predict` encodes the support once (caching each layer's normalised support
states, the keys/values of the column attention) and runs the targets in chunks. Only the PCA sees all targets of the
call together.

Written by a Claude agent (Claude Code), 2026-12-09.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

NEG = -1e4    # logit of slots that are not in the episode
QUERY_IGNORE = -100


@dataclass
class ColSetPFNConfig:
    n_slots: int = 10
    n_components: int = 64
    dim: int = 192
    depth: int = 8
    heads: int = 6
    ffn_dim: int = 384
    id_dim: int = 16
    clamp: float = 10.0
    pca_dtype: str = "float64"    # "float64" or "float32"
    target_chunk: int = 16        # target patches per chunk in `predict`
    grad_checkpoint: bool = True  # activation checkpointing per layer while training
    col_desc: str = "share_rank"  # column descriptors: "share_rank" (log variance share and rank), "rank" (no
                                  # eigenvalue spectrum) or "none" (random column IDs only)


@torch.no_grad()
def canonicalise(xs: torch.Tensor, xt: torch.Tensor, n_components: int, dtype: torch.dtype = torch.float64,
                 flip_p: float = 0.0, gen: torch.Generator | None = None):
    """PCA canonicalisation of one batch of episodes.

    xs (B, Ns, D) support tokens, xt (B, Nt, D) target tokens -> zs (B, Ns, F'), zt (B, Nt, F') whitened component
    scores and desc (B, F', 2) column descriptors (log variance share, rank / n_components), all float32.
    `flip_p` > 0 (training): each column's sign is flipped with that probability, so the model does not rely on
    the skewness convention.
    """
    with torch.autocast(xs.device.type, enabled=False):
        ns = xs.shape[1]
        x = torch.cat([xs, xt], 1).to(dtype)
        xc = x - x.mean(1, keepdim=True)
        n = xc.shape[1]
        evals, evecs = torch.linalg.eigh(xc.transpose(1, 2) @ xc / n)              # ascending
        f = min(n_components, x.shape[-1], n - 1)
        v = evecs[..., -f:].flip(-1)                                                # (B, D, F')
        lam = evals[..., -f:].flip(-1).clamp(min=0)                                 # (B, F')
        z = xc @ v
        sign = torch.sign((z ** 3).sum(1, keepdim=True))
        z = z * torch.where(sign == 0, torch.ones_like(sign), sign)
        if flip_p > 0:
            flip = torch.rand(z.shape[0], 1, f, generator=gen, device=z.device) < flip_p
            z = torch.where(flip, -z, z)
        z = z / lam.sqrt().clamp(min=1e-12)[:, None]
        share = lam / evals.clamp(min=0).sum(-1, keepdim=True).clamp(min=1e-30)
        rank = torch.arange(f, device=z.device, dtype=z.dtype) / max(n_components - 1, 1)
        desc = torch.stack([torch.log(share + 1e-6), rank.expand_as(share)], -1)
        return z[:, :ns].float(), z[:, ns:].float(), desc.float()


def slot_fractions(y: torch.Tensor, n_slots: int, g: int) -> torch.Tensor:
    """Label slots (B, P, H, W), -100 = unlabelled / not an episode class -> (B, P * g * g, n_slots + 1) fractions per
    token of a g x g grid (area-averaged; last channel = unlabelled)."""
    b, p = y.shape[:2]
    onehot = F.one_hot(torch.where(y >= 0, y, n_slots).long().flatten(0, 1), n_slots + 1).permute(0, 3, 1, 2).float()
    frac = F.interpolate(onehot, size=(g, g), mode="area")                       # (B * P, C + 1, g, g)
    return frac.permute(0, 2, 3, 1).reshape(b, p * g * g, n_slots + 1)


def tokens(f: torch.Tensor) -> torch.Tensor:
    """(B, P, G, G, D) token grids -> (B, P * G * G, D)."""
    return f.reshape(f.shape[0], -1, f.shape[-1])


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.q, self.kv, self.o = nn.Linear(dim, dim), nn.Linear(dim, 2 * dim), nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        """x (M, Nq, d) attends to ctx (M, Nk, d)."""
        m, nq, d = x.shape
        h = self.heads
        q = self.q(x).view(m, nq, h, d // h).transpose(1, 2)
        k, v = self.kv(ctx).view(m, ctx.shape[1], 2, h, d // h).permute(2, 0, 3, 1, 4)
        return self.o(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(m, nq, d))


class ColSetLayer(nn.Module):
    def __init__(self, dim: int, heads: int, ffn_dim: int):
        super().__init__()
        self.n_row, self.n_col, self.n_ffn = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.row_attn, self.col_attn = Attention(dim, heads), Attention(dim, heads)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(), nn.Linear(ffn_dim, dim))

    def forward(self, x: torch.Tensor, n_sup: int, sup: torch.Tensor | None = None):
        """x (B, N, C, d): rows [:n_sup] are support rows. With `sup` (B, C, Ns, d), the cached normalised support
        states of this layer, x holds only target rows (n_sup = 0). Returns (x, the normalised support states used
        as keys/values of the column attention)."""
        b, n, c, d = x.shape
        h = self.n_row(x).reshape(b * n, c, d)
        x = x + self.row_attn(h, h).reshape(b, n, c, d)
        h = self.n_col(x).transpose(1, 2)                                        # (B, C, N, d)
        kv = h[:, :, :n_sup] if sup is None else sup
        out = self.col_attn(h.reshape(b * c, n, d), kv.reshape(b * c, kv.shape[2], d))
        x = x + out.reshape(b, c, n, d).transpose(1, 2)
        return x + self.ffn(self.n_ffn(x)), kv


class ColSetPFN(nn.Module):
    def __init__(self, cfg: ColSetPFNConfig = ColSetPFNConfig()):
        super().__init__()
        if cfg.col_desc not in ("share_rank", "rank", "none"):
            raise ValueError(f"col_desc {cfg.col_desc!r}: expected share_rank, rank or none")
        self.cfg = cfg
        d, c = cfg.dim, cfg.n_slots
        self.value_embed = nn.Sequential(nn.Linear(1, d), nn.GELU(), nn.Linear(d, d))
        self.desc_embed = nn.Sequential(nn.Linear(2, d), nn.GELU(), nn.Linear(d, d))
        self.id_embed = nn.Linear(cfg.id_dim, d, bias=False)
        self.label_embed = nn.Linear(c + 1, d)
        self.unknown = nn.Parameter(torch.randn(d) * 0.02)
        self.label_col = nn.Parameter(torch.randn(d) * 0.02)
        self.layers = nn.ModuleList(ColSetLayer(d, cfg.heads, cfg.ffn_dim) for _ in range(cfg.depth))
        self.out_norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, c))

    # ---- pieces ----
    def _prepare(self, fs, ys, ft, gen, flip_p: float = 0.0):
        """Canonicalised support/target values, column embedding and support label embedding."""
        cfg = self.cfg
        zs, zt, desc = canonicalise(tokens(fs), tokens(ft), cfg.n_components, getattr(torch, cfg.pca_dtype),
                                    flip_p, gen)
        ids = torch.randn(zs.shape[0], zs.shape[-1], cfg.id_dim, generator=gen, device=zs.device)
        col = self.id_embed(ids)                                                  # (B, F', d)
        if cfg.col_desc == "rank":
            col = col + self.desc_embed(torch.cat([torch.zeros_like(desc[..., :1]), desc[..., 1:]], -1))
        elif cfg.col_desc == "share_rank":
            col = col + self.desc_embed(desc)
        frac = slot_fractions(ys, cfg.n_slots, fs.shape[2])                       # (B, Ns, C + 1)
        return zs, zt, col, frac

    def _rows(self, z: torch.Tensor, col: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        """z (B, N, F') values, col (B, F', d), label (B, N, d) or (d,) -> rows (B, N, F' + 1, d)."""
        vals = self.value_embed(z.clamp(-self.cfg.clamp, self.cfg.clamp)[..., None]) + col[:, None]
        label = (label + self.label_col).expand(z.shape[0], z.shape[1], -1)
        return torch.cat([vals, label[:, :, None].to(vals.dtype)], 2)

    def _logits(self, h: torch.Tensor, slot_mask: torch.Tensor, t: int, g: int) -> torch.Tensor:
        """h (B, T * g * g, d) final target label-cell states -> (B, T, C, g, g) slot logits."""
        logits = self.head(self.out_norm(h)).float().masked_fill(~slot_mask[:, None], NEG)
        return logits.view(h.shape[0], t, g, g, -1).permute(0, 1, 4, 2, 3)

    # ---- training: support and targets in one pass ----
    def forward(self, fs, ys, slot_mask, ft, gen: torch.Generator | None = None, max_support_tokens: int | None = None,
                flip_p: float = 0.0) -> torch.Tensor:
        """fs (B, K, G, G, D) support grids, ys (B, K, H, W) support slots (-100 = ignore), slot_mask (B, C),
        ft (B, T, G, G, D) target grids -> slot logits (B, T, C, G, G). With `max_support_tokens`, at most that many
        support tokens (labelled ones first, random within) enter the transformer; the PCA uses all of them."""
        b, t, g = ft.shape[0], ft.shape[1], ft.shape[2]
        zs, zt, col, frac = self._prepare(fs, ys, ft, gen, flip_p)
        if max_support_tokens and zs.shape[1] > max_support_tokens:
            labelled = (frac[..., -1] < 1).float()
            key = torch.rand(labelled.shape, generator=gen, device=zs.device) + labelled
            idx = key.topk(max_support_tokens, dim=1).indices
            zs = zs.gather(1, idx[..., None].expand(-1, -1, zs.shape[-1]))
            frac = frac.gather(1, idx[..., None].expand(-1, -1, frac.shape[-1]))
        ns = zs.shape[1]
        x = torch.cat([self._rows(zs, col, self.label_embed(frac)), self._rows(zt, col, self.unknown)], 1)
        for layer in self.layers:
            if self.cfg.grad_checkpoint and self.training:
                x, _ = checkpoint(layer, x, ns, use_reentrant=False)
            else:
                x, _ = layer(x, ns)
        return self._logits(x[:, ns:, -1], slot_mask, t, g)

    # ---- inference: support once, targets in chunks ----
    @torch.no_grad()
    def predict(self, fs, ys, slot_mask, ft, gen: torch.Generator | None = None) -> torch.Tensor:
        """Same as forward (without support subsampling), with the targets run in chunks of `target_chunk` patches
        against the cached support states. -> (B, T, C, G, G)."""
        t, g = ft.shape[1], ft.shape[2]
        zs, zt, col, frac = self._prepare(fs, ys, ft, gen)
        x = self._rows(zs, col, self.label_embed(frac))
        cache = []
        for layer in self.layers:
            x, kv = layer(x, x.shape[1])
            cache.append(kv)
        per = self.cfg.target_chunk * g * g
        out = []
        for i in range(0, zt.shape[1], per):
            x = self._rows(zt[:, i:i + per], col, self.unknown)
            for layer, kv in zip(self.layers, cache):
                x, _ = layer(x, 0, kv)
            out.append(x[:, :, -1])
        return self._logits(torch.cat(out, 1), slot_mask, t, g)


def colset_loss(logits: torch.Tensor, yt: torch.Tensor, out_size: int, w_ce: float = 1.0, w_dice: float = 1.0):
    """logits (B, T, C, g, g), yt (B, T, H, W) target slots (-100 = ignore) -> (total, parts).

    The logits are bilinearly upsampled to out_size; pixel cross-entropy over labelled pixels of an episode class,
    plus a softmax dice loss averaged over the (target patch, slot) pairs present in the target."""
    up = F.interpolate(logits.flatten(0, 1), size=(out_size, out_size), mode="bilinear", align_corners=False)
    y = yt.flatten(0, 1).long()
    ce = F.cross_entropy(up, y, ignore_index=QUERY_IGNORE)
    valid = (y >= 0).unsqueeze(1).float()
    target = F.one_hot(y.clamp(min=0), up.shape[1]).permute(0, 3, 1, 2).float() * valid
    p = up.softmax(1) * valid
    present = target.sum((2, 3)) > 0
    dice = 1 - (2 * (p * target).sum((2, 3)) + 1) / (p.sum((2, 3)) + target.sum((2, 3)) + 1)
    dice = dice[present].mean() if present.any() else up.sum() * 0
    return w_ce * ce + w_dice * dice, {"ce": ce.detach(), "dice": dice.detach()}
