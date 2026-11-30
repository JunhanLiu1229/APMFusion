import torch
import torch.nn as nn
import torch.nn.functional as F
from apmfusion.modules import ConvBlock

# -------------------------
# helpers
# -------------------------
def _up_to(x: torch.Tensor, ref: torch.Tensor, align_corners: bool = False):
    if x.shape[-2:] == ref.shape[-2:]:
        return x
    return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=align_corners)


class ResBlock(nn.Module):
    """Small residual block (safe backbone)."""
    def __init__(self, dim: int):
        super().__init__()
        self.c1 = nn.Conv2d(dim, dim, 3, 1, 1, bias=True)
        self.a  = nn.ReLU(inplace=True)
        self.c2 = nn.Conv2d(dim, dim, 3, 1, 1, bias=True)

    def forward(self, x):
        r = x
        x = self.c1(x)
        x = self.a(x)
        x = self.c2(x)
        return x + r


class HINBlock(nn.Module):
    def __init__(self, dim: int, expansion: int = 2):
        super().__init__()
        hidden = int(dim * expansion)

        self.conv1 = nn.Conv2d(dim, hidden, kernel_size=3, padding=1, bias=True)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(hidden, dim, kernel_size=3, padding=1, bias=True)

        self.half = hidden // 2
        self.inorm = nn.InstanceNorm2d(self.half, affine=True, eps=1e-5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r = x
        y = self.conv1(x)

        if self.half > 0:
            y1, y2 = torch.split(y, [self.half, y.shape[1] - self.half], dim=1)
            y1 = self.inorm(y1)
            y = torch.cat([y1, y2], dim=1)

        y = self.act(y)
        y = self.conv2(y)
        return y + r


class Decoder(nn.Module):
    def __init__(self, factor_dim=256, out_dim=3, num_levels=4, base_level=0, align_corners=False, bias=False):
        super().__init__()
        self.num_levels = int(num_levels)
        self.base_level = int(base_level)
        self.align_corners = bool(align_corners)
        assert 0 <= self.base_level < self.num_levels

        dec_dim = max(16, factor_dim // 2)
        embed_dim = max(16, factor_dim // 4)

        # ---- per-level projection ----
        self.mu_proj = nn.ModuleList([
            ConvBlock(factor_dim, dec_dim, kernel_size=1, act=True, norm=False)
            for _ in range(self.num_levels)
        ])
        self.var_proj = nn.ModuleList([
            ConvBlock(factor_dim, dec_dim, kernel_size=1, act=False, norm=False)
            for _ in range(self.num_levels)
        ])

        in_ch = self.num_levels * dec_dim
        self.fuse_in = nn.Conv2d(in_ch, embed_dim, kernel_size=1, bias=bias)
        self.fuse_out = nn.Conv2d(embed_dim, dec_dim, kernel_size=1, bias=True)

        # ---- output head ----
        self.out_head = nn.Conv2d(dec_dim, out_dim, kernel_size=3, padding=1, bias=True)

    def _resize_to_base(self, x, base_hw):
        return F.interpolate(x, size=base_hw, mode="bilinear", align_corners=self.align_corners)

    def forward(self, env_list, out_size=None):

        base_hw = env_list[self.base_level].shape[-2:]

        env_maps= []
        for i in range(self.num_levels):
            env_i = self._resize_to_base(self.mu_proj[i](env_list[i]), base_hw)
            env_maps.append(env_i)

        x = torch.cat(env_maps, dim=1)   # [B, L*dec_dim, Hb, Wb]
        x = self.fuse_in(x)                        # [B, embed_dim, Hb, Wb]
        x = self.fuse_out(x)                       # [B, dec_dim, Hb, Wb]

        out = self.out_head(x)                     # [B, out_dim, Hb, Wb]

        if out_size is not None:
            out = F.interpolate(out, size=out_size, mode="bilinear", align_corners=self.align_corners)

        out = torch.sigmoid(out)

        return out


class SemanticHeadSingleLevel(nn.Module):
    """Single-level semantic head.

    Predict semantic labels from the selected factor-feature scale.

    Args:
        factor_dim: channel dim of each mu feature (e.g., 96).
        num_classes: segmentation classes.
        in_level: which pyramid level to use (default=2 for 3-level encoder outputs).
        fpn_dim: internal hidden dim (default=factor_dim//2).
    """

    def __init__(
        self,
        factor_dim: int = 96,
        num_classes: int = 15,
        in_level: int = 2,
        fpn_dim: int | None = None,
        dropout: float = 0.1,
        align_corners: bool = False,
    ):
        super().__init__()
        self.in_level = int(in_level)
        self.align_corners = bool(align_corners)
        fpn_dim = int(fpn_dim) if fpn_dim is not None else int(factor_dim // 2)

        self.proj = ConvBlock(factor_dim, fpn_dim, kernel_size=1, act=True, norm=False)

        self.trunk = nn.Sequential(
            ConvBlock(fpn_dim, fpn_dim, kernel_size=3, act=True, norm=True),
            ConvBlock(fpn_dim, fpn_dim, kernel_size=3, act=True, norm=True),
        )

        self.head = nn.Sequential(
            nn.Dropout2d(p=float(dropout)),
            nn.Conv2d(fpn_dim, num_classes, kernel_size=1, bias=True),
        )

    def forward(self, mu_list, out_size=None):
        if not isinstance(mu_list, (list, tuple)):
            raise TypeError(f"mu_list must be a list/tuple, got {type(mu_list)}")
        if self.in_level < 0 or self.in_level >= len(mu_list):
            raise ValueError(f"in_level={self.in_level} out of range for mu_list length={len(mu_list)}")

        x = mu_list[self.in_level]
        x = self.proj(x)
        x = self.trunk(x)
        logits = self.head(x)

        if out_size is not None and logits.shape[-2:] != tuple(out_size):
            logits = F.interpolate(logits, size=out_size, mode="bilinear", align_corners=self.align_corners)

        return logits


# -------------------------
# Fusion Head
# -------------------------
class MultiScaleFusionHead(nn.Module):
    def __init__(self, factor_dim = 96,
        base_dim = 48, env_depth = 2, d_depth = 1, fuse_depth = 2, heads = 2, out_act = "sigmoid"):
        super().__init__()
        self.factor_dim = int(factor_dim)
        self.base_dim = int(base_dim)

        out_act = out_act.lower()
        assert out_act in ("sigmoid", "tanh", "none")
        self.out_act = out_act

        in_cat = self.factor_dim * 3  # 3 levels -> upsample to level1 then concat

        self.env_reduce = nn.Conv2d(in_cat, base_dim, 1, bias=True)
        self.env_body = nn.Sequential(*[ResBlock(base_dim) for _ in range(int(env_depth))])

        self.d_reduce = nn.Conv2d(in_cat, base_dim, 1, bias=True)
        self.d_hin = HINBlock(base_dim)
        self.d_body = nn.Sequential(*[ResBlock(base_dim) for _ in range(int(d_depth))])

        # fuse: concat(mu_feat, d_feat) -> reduce -> Res* (+ optional restormer)
        self.fuse_reduce = nn.Conv2d(base_dim * 2, base_dim, 1, bias=True)
        fuse_blocks = [ResBlock(base_dim) for _ in range(int(fuse_depth))]
        fuse_blocks.append(ResBlock(dim=base_dim))
        self.fuse_body = nn.Sequential(*fuse_blocks)

        # output 1-channel Y
        self.to_y = nn.Conv2d(base_dim, 1, kernel_size=3, padding=1, bias=True)

    def _apply_out_act(self, y: torch.Tensor) -> torch.Tensor:
        if self.out_act == "sigmoid":
            y = torch.sigmoid(y)
        elif self.out_act == "tanh":
            y = (torch.tanh(y) + 1.0) * 0.5
        return y

    def forward(self, env_list):

        env1, env2, env3 = env_list
        ref = env1

        env_cat = torch.cat([env1, _up_to(env2, ref, False), _up_to(env3, ref, False)], dim=1)

        env_feat = self.env_body(self.env_reduce(env_cat))
        d_feat  = self.d_body(self.d_hin(self.d_reduce(env_cat)))

        feat = torch.cat([env_feat, d_feat], dim=1)
        feat = self.fuse_body(self.fuse_reduce(feat))

        y = self.to_y(feat)
        y = self._apply_out_act(y)

        return y
