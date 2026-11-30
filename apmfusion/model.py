# model.py
# -----------------------------------------------------------------------------
# APMFusion: the final single-stage joint model in the manuscript.
#
# Encoder outputs:
#   (mu_list, fv_list, fi_list) = APMFusionEncoder(x_vis, x_ir)
#
# Forward pass:
#   out = APMFusion(x_vis, x_ir, return_dict=True)
#   out['fused'], out['logits'], out['rec_vis'], out['rec_ir']
# -----------------------------------------------------------------------------

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# Core model components.
from apmfusion.modules import (
    APMFusionEncoder,
    MARM,
    AMFG,
)
from apmfusion.heads import Decoder, SemanticHeadSingleLevel, MultiScaleFusionHead


# =========================================================
# Apply MARM and AMFG independently at all three feature scales.
# =========================================================

def _default_marm_level_cfg(num_levels: int) -> List[dict]:
    """Safe defaults for MARM across pyramid levels.

    We keep head_dim ~= 32 and use larger sr_ratio on higher-res levels
    to control attention memory.
    """
    n = int(num_levels)
    if n == 3:
        return [
            dict(attn_dim=32, num_heads=1, sr_ratio=16), # lvl0 (H, W)
            dict(attn_dim=64, num_heads=2, sr_ratio=8),  # lvl1 (H/2, W/2)
            dict(attn_dim=96, num_heads=3, sr_ratio=4),  # lvl2 (H/4, W/4)
        ]
    cfg: List[dict] = []
    for li in range(n):
        # progressively relax sr_ratio as resolution goes down
        sr = max(1, 2 ** max(0, n - li - 1))
        cfg.append(dict(attn_dim=64, num_heads=2, sr_ratio=sr))
    return cfg

class MultiScaleMARM(nn.Module):
    """Apply a list of operator modules over (fv_list, fi_list) level-wise."""

    def __init__(self, ops: List[nn.Module]):
        super().__init__()
        if len(ops) <= 0:
            raise ValueError("ops must be a non-empty list of operator modules.")
        self.ops = nn.ModuleList(list(ops))

    def forward(self, fv_list: List[torch.Tensor], fi_list: List[torch.Tensor]) -> List[torch.Tensor]:
        if len(fv_list) != len(fi_list):
            raise ValueError(f"fv_list and fi_list must have same length, got {len(fv_list)} vs {len(fi_list)}")

        out: List[torch.Tensor] = []
        if len(self.ops) not in (1, len(fv_list)):
            raise ValueError(f"ops length must be 1 or num_levels={len(fv_list)}, got {len(self.ops)}")

        for i, (fv, fi) in enumerate(zip(fv_list, fi_list)):
            if fi.shape[-2:] != fv.shape[-2:]:
                fi = F.interpolate(fi, size=fv.shape[-2:], mode="bilinear", align_corners=False)
            op = self.ops[0] if len(self.ops) == 1 else self.ops[i]
            out.append(op(fv, fi))
        return out

def build_marm(
    dim: int,
    *,
    num_levels: int,
    level_cfg: Optional[List[dict]] = None
) -> MultiScaleMARM:
    n = int(num_levels)
    if level_cfg is None:
        level_cfg = _default_marm_level_cfg(n)
    if len(level_cfg) != n:
        raise ValueError(f"operator_level_cfg must have length={n}, got {len(level_cfg)}")

    ops: List[nn.Module] = []
    for cfg in level_cfg:
        cfg = dict(cfg)
        nh = int(cfg.get("num_heads", 1))
        ad = int(cfg.get("attn_dim", dim))
        sr = int(cfg.get("sr_ratio", 1))
        if nh <= 0:
            raise ValueError(f"num_heads must be positive, got {nh}")
        if ad % nh != 0:
            raise ValueError(f"attn_dim={ad} must be divisible by num_heads={nh}")
        if sr <= 0:
            raise ValueError(f"sr_ratio must be >=1, got {sr}")
        op_cls = MARM
        ops.append(op_cls(dim=dim, out_dim=dim, **cfg))
    return MultiScaleMARM(ops)

class MultiScaleAMFG(nn.Module):
    """Apply AMFG modules to semantic and modality features at each scale."""

    def __init__(self, renders: List[nn.Module]):
        super().__init__()
        if len(renders) <= 0:
            raise ValueError("renders must be a non-empty list.")
        self.renders = nn.ModuleList(list(renders))

    def forward(self, mu_list: List[torch.Tensor], p_list: List[torch.Tensor]) -> List[torch.Tensor]:
        if len(mu_list) != len(p_list):
            raise ValueError(f"mu_list and p_list must have same length, got {len(mu_list)} vs {len(p_list)}")
        if len(self.renders) not in (1, len(mu_list)):
            raise ValueError(f"renders length must be 1 or num_levels={len(mu_list)}, got {len(self.renders)}")

        out: List[torch.Tensor] = []
        for i, (mu, p) in enumerate(zip(mu_list, p_list)):
            if p.shape[-2:] != mu.shape[-2:]:
                p = F.interpolate(p, size=mu.shape[-2:], mode="bilinear", align_corners=False)
            r = self.renders[0] if len(self.renders) == 1 else self.renders[i]
            out.append(r(mu, p))
        return out

def build_amfg(
    dim: int,
    *,
    num_levels: int,
    level_cfg: Optional[List[dict]] = None
) -> MultiScaleAMFG:
    n = int(num_levels)
    if level_cfg is None:
        level_cfg = [dict() for _ in range(n)]
    if len(level_cfg) != n:
        raise ValueError(f"render_level_cfg must have length={n}, got {len(level_cfg)}")

    renders: List[nn.Module] = []
    for cfg in level_cfg:
        renders.append(AMFG(dim=dim, p_dim=dim, **dict(cfg)))
    return MultiScaleAMFG(renders)

def _rgb_to_ycbcr(x: torch.Tensor):
    """RGB -> YCbCr (expects x in [0,1])."""
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    y  = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 0.5
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 0.5
    return y, cb, cr

def _ycbcr_to_rgb(y: torch.Tensor, cb: torch.Tensor, cr: torch.Tensor):
    """YCbCr -> RGB (expects cb/cr in [0,1])."""
    r = y + 1.402 * (cr - 0.5)
    g = y - 0.344136 * (cb - 0.5) - 0.714136 * (cr - 0.5)
    b = y + 1.772 * (cb - 0.5)
    return torch.cat([r, g, b], dim=1)


class APMFusion(nn.Module):
    """Joint fusion, semantic prediction, and source reconstruction model.

    Forward outputs (all in one pass):
      - fused  : RGB fused image
      - logits : semantic segmentation logits (head consumes mu_list[semantic_in_level])
      - rec_vis/rec_ir : visible/infrared reconstructions
    """

    def __init__(
        self,
        in_chans: int = 3,
        num_classes: int = 15,
        embed_dims=(32, 64, 128),
        factor_dim: int = 96,
        align_corners: bool = False,
        operator_level_cfg: Optional[List[dict]] = None,
        semantic_in_level: int = 2,
    ):
        super().__init__()

        self.align_corners = bool(align_corners)

        self.encoder = APMFusionEncoder(
            in_chans=in_chans,
            embed_dims=embed_dims,
            factor_dim=factor_dim,
            sidecar_depths=(1, 2, 2),
            mu_depths=(1, 2, 2),
        )

        # Semantic prediction uses the lowest-resolution semantic feature.
        self.semantic_head = SemanticHeadSingleLevel(
            factor_dim=factor_dim,
            num_classes=num_classes,
            in_level=int(semantic_in_level),
            align_corners=align_corners,
        )

        # Build modality-appearance features at every scale.
        self.marm = build_marm(
            dim=factor_dim,
            num_levels=3,
            level_cfg=operator_level_cfg
        )

        self.amfg = build_amfg(
            dim=factor_dim,
            num_levels=3,
        )

        # Reconstruct each source modality for the joint objective.
        self.decoder = Decoder(
            factor_dim=factor_dim,
            out_dim=in_chans,
            num_levels=3,
            base_level=0,
            align_corners=align_corners,
        )

        # Predict fused luminance at multiple scales.
        self.fusion = MultiScaleFusionHead(
            factor_dim=factor_dim,
        )

    @staticmethod
    def _rgb_to_ycbcr(x: torch.Tensor):
        # x: [B,3,H,W] in [0,1]
        r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        y  = 0.299 * r + 0.587 * g + 0.114 * b
        cb = (b - y) * 0.564 + 0.5
        cr = (r - y) * 0.713 + 0.5
        return y, cb, cr

    @staticmethod
    def _ycbcr_to_rgb(y: torch.Tensor, cb: torch.Tensor, cr: torch.Tensor):
        r = y + 1.403 * (cr - 0.5)
        b = y + 1.773 * (cb - 0.5)
        g = y - 0.714 * (cr - 0.5) - 0.344 * (cb - 0.5)
        return torch.cat([r, g, b], dim=1)

    def forward(
        self,
        x_vis: torch.Tensor,
        x_ir: torch.Tensor,
        *,
        return_dict: bool = True,
    ):
        if x_vis.dim() != 4 or x_vis.shape[1] != 3:
            raise ValueError(f"x_vis must be [B,3,H,W], got {tuple(x_vis.shape)}")
        if x_vis.shape != x_ir.shape:
            raise ValueError(f"x_vis and x_ir must have the same shape, got {tuple(x_vis.shape)} vs {tuple(x_ir.shape)}")

        out_size = x_vis.shape[-2:]

        # 1) Take CbCr from visible (bypass)
        x_vis_01 = x_vis.clamp(0.0, 1.0)
        y_vis, cb_vis, cr_vis = self._rgb_to_ycbcr(x_vis_01)

        # 2) Encode
        mu_list, fv_list, fi_list = self.encoder(x_vis, x_ir)

        # 3) semantic logits (single-level mu_list[semantic_in_level])
        logits = self.semantic_head(mu_list, out_size=y_vis.shape[-2:])

        # 4) Source reconstructions
        env_vis_list = self.amfg(mu_list, fv_list)
        env_ir_list = self.amfg(mu_list, fi_list)
        rec_vis = self.decoder(env_vis_list, out_size=out_size)
        rec_ir = self.decoder(env_ir_list, out_size=out_size)

        # 5) Fused image
        p_list = self.marm(fv_list, fi_list)
        env_list = self.amfg(mu_list, p_list)
        y_fused = self.fusion(env_list)
        if y_fused.dim() == 3:
            y_fused = y_fused.unsqueeze(1)
        if y_fused.dim() != 4 or y_fused.shape[1] != 1:
            raise ValueError(f"fusion head must output Y as [B,1,H,W], got {tuple(y_fused.shape)}")

        if y_fused.shape[-2:] != y_vis.shape[-2:]:
            y_fused = F.interpolate(y_fused, size=y_vis.shape[-2:], mode="bilinear", align_corners=False)

        fused = self._ycbcr_to_rgb(y_fused, cb_vis, cr_vis).clamp(0.0, 1.0)

        if return_dict:
            return {"fused": fused, "logits": logits, "rec_vis": rec_vis, "rec_ir": rec_ir}
        return fused, logits, rec_vis, rec_ir
