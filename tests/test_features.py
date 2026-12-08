"""Pixel embeddings from token grids equal PyTorch's bilinear upsampling."""
import torch
import torch.nn.functional as F

from eo_pfn.data.features import PixelFeatures


def test_gather_equals_interpolate():
    g = torch.Generator().manual_seed(0)
    feats = torch.randn(3, 14, 14, 5, generator=g)
    up = F.interpolate(feats.permute(0, 3, 1, 2), size=128, mode="bilinear", align_corners=False)  # (3, 5, 128, 128)
    pf = PixelFeatures(feats)
    p = torch.randint(0, 3, (2000,), generator=g)
    r = torch.randint(0, 128, (2000,), generator=g)
    c = torch.randint(0, 128, (2000,), generator=g)
    torch.testing.assert_close(pf.gather(p, r, c), up[p, :, r, c], rtol=1e-5, atol=1e-5)
    # corners and edges, where the source index is clamped
    edge = torch.tensor([0, 1, 126, 127])
    rr, cc = torch.meshgrid(edge, edge, indexing="ij")
    pp = torch.full((16,), 2)
    torch.testing.assert_close(pf.gather(pp, rr.reshape(-1), cc.reshape(-1)), up[2, :, rr.reshape(-1), cc.reshape(-1)].T,
                               rtol=1e-5, atol=1e-5)


def test_patch_pixels_row_major():
    feats = torch.randn(2, 14, 14, 4)
    up = F.interpolate(feats.permute(0, 3, 1, 2), size=128, mode="bilinear", align_corners=False)
    got = PixelFeatures(feats).patch_pixels(1)
    torch.testing.assert_close(got, up[1].reshape(4, -1).T, rtol=1e-5, atol=1e-5)
