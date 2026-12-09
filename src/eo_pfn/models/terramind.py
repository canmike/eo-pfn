"""Frozen TerraMind-base on our S2 L2A patches: input preprocessing, encoder and segmentation model arguments.

Input convention (see docs/EXPERIMENTS.md): raw L2A DN *with* the +1000 offset, standardised with TerraMind's own
S2L2A pretraining statistics (TerraMindViT does not normalise its input), then bilinearly resized 128 -> 224 so the
encoder sees its pretraining grid of 14 x 14 tokens (no position-embedding interpolation).

Written by a Claude agent (Claude Code), 2026-12-08.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

ENCODER_NAME = "terramind_v1_base"
# TerraMind v1 S2L2A encoders of other sizes (same input statistics, patch size and 14 x 14 grid), for the
# multi-checkpoint similarity PFN: name -> embedding dim
TERRAMIND_V1 = {"terramind_v1_tiny": 192, "terramind_v1_small": 384, "terramind_v1_base": 768,
                "terramind_v1_large": 1024}
ENCODER_SIZE = 224   # input side seen by the encoder
GRID = 14            # tokens per side (patch size 16)
EMBED_DIM = 768
_STATS_KEY = "untok_sen2l2a@224"


def s2l2a_stats() -> tuple[list[float], list[float]]:
    """TerraMind v1 S2L2A pretraining mean / std, band order B01..B12 without B10 (= our patch band order)."""
    from terratorch.models.backbones.terramind.model.terramind_register import (v1_pretraining_mean,
                                                                                v1_pretraining_std)
    return list(v1_pretraining_mean[_STATS_KEY]), list(v1_pretraining_std[_STATS_KEY])


class TerraMindInput(nn.Module):
    """Raw S2 DN (B, 12, H, W) -> standardised and bilinearly resized to (B, 12, 224, 224)."""

    def __init__(self, size: int = ENCODER_SIZE):
        super().__init__()
        mean, std = s2l2a_stats()
        self.size = size
        self.register_buffer("mean", torch.tensor(mean).view(1, -1, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).view(1, -1, 1, 1), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x.float() - self.mean) / self.std
        if x.shape[-1] != self.size or x.shape[-2] != self.size:
            x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False)
        return x


def build_encoder(pretrained: bool = True, name: str = ENCODER_NAME) -> nn.Module:
    """TerraMind S2L2A encoder (default base); forward returns one (B, 196, D) token tensor per layer, the last one
    after the encoder norm."""
    from terratorch.registry import BACKBONE_REGISTRY
    return BACKBONE_REGISTRY.build(name, pretrained=pretrained, modalities=["S2L2A"], merge_method="mean")


def segmentation_model_args(num_classes: int, decoder_channels=(512, 256, 128, 64), head_dropout: float = 0.1,
                            pretrained: bool = True) -> dict:
    """EncoderDecoderFactory arguments: TerraMind-base + UNet decoder (recipe from fasteo-uq's terramind_unet.py)."""
    return {
        "backbone": ENCODER_NAME,
        "backbone_pretrained": pretrained,
        "backbone_modalities": ["S2L2A"],
        "backbone_merge_method": "mean",
        "necks": [
            {"name": "SelectIndices", "indices": [2, 5, 8, 11]},
            {"name": "ReshapeTokensToImage", "remove_cls_token": False},  # TerraMind has no cls token
            {"name": "LearnedInterpolateToPyramidal"},
        ],
        "decoder": "UNetDecoder",
        "decoder_channels": list(decoder_channels),
        "head_dropout": head_dropout,
        "num_classes": num_classes,
    }
