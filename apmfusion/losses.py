from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gray_y(rgb: torch.Tensor) -> torch.Tensor:
    return 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]


def _gaussian_window(size: int, sigma: float, channels: int, device, dtype) -> torch.Tensor:
    coord = torch.arange(size, device=device, dtype=dtype) - (size - 1) / 2
    kernel = torch.exp(-(coord.square()) / (2 * sigma * sigma))
    kernel = kernel / kernel.sum().clamp_min(1e-12)
    window = torch.outer(kernel, kernel)[None, None]
    return window.expand(channels, 1, size, size).contiguous()


def _ssim(x: torch.Tensor, y: torch.Tensor, size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    channels = x.shape[1]
    if min(x.shape[-2:]) < size:
        size = max(3, (min(x.shape[-2:]) // 2) * 2 + 1)
    window = _gaussian_window(size, sigma, channels, x.device, x.dtype)
    pad = size // 2
    mu_x = F.conv2d(x, window, padding=pad, groups=channels)
    mu_y = F.conv2d(y, window, padding=pad, groups=channels)
    var_x = (F.conv2d(x * x, window, padding=pad, groups=channels) - mu_x.square()).clamp_min(0)
    var_y = (F.conv2d(y * y, window, padding=pad, groups=channels) - mu_y.square()).clamp_min(0)
    cov_xy = F.conv2d(x * y, window, padding=pad, groups=channels) - mu_x * mu_y
    c1, c2 = 0.01**2, 0.03**2
    score = ((2 * mu_x * mu_y + c1) * (2 * cov_xy + c2)) / (
        (mu_x.square() + mu_y.square() + c1) * (var_x + var_y + c2) + 1e-6
    )
    return score.mean()


def _local_variance(x: torch.Tensor, size: int = 9, sigma: float = 1.5) -> torch.Tensor:
    window = _gaussian_window(size, sigma, x.shape[1], x.device, x.dtype)
    mean = F.conv2d(x, window, padding=size // 2, groups=x.shape[1])
    second = F.conv2d(x.square(), window, padding=size // 2, groups=x.shape[1])
    return second - mean.square()


def _sobel(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    kx = x.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])[None, None]
    ky = x.new_tensor([[1, 2, 1], [0, 0, 0], [-1, -2, -1]])[None, None]
    return F.conv2d(x, kx, padding=1), F.conv2d(x, ky, padding=1)


class APMFusionObjective(nn.Module):
    """Final fusion, semantic, and reconstruction objective from the manuscript."""

    def __init__(self, num_classes: int, ignore_index: int = 255) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.ignore_index = int(ignore_index)
        self.semantic_loss = nn.CrossEntropyLoss(ignore_index=self.ignore_index)

    @staticmethod
    def _masked_mean(value: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        return (value * valid).sum() / valid.sum().clamp_min(1.0)

    def forward(
        self,
        visible: torch.Tensor,
        infrared: torch.Tensor,
        labels: torch.Tensor,
        valid: torch.Tensor,
        outputs: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        fused = outputs["fused"]
        y_vis, y_ir, y_fused = _gray_y(visible), _gray_y(infrared), _gray_y(fused)

        mask_ir = (_local_variance(y_ir) > _local_variance(y_vis)).to(y_fused.dtype)
        mask_vis = 1.0 - mask_ir
        mask_target = ((labels > 0) & (labels != self.ignore_index) & (valid[:, 0] > 0)).to(y_fused.dtype)[:, None]
        weight_ir = torch.sigmoid(mask_ir + mask_target)
        weight_vis = torch.sigmoid(mask_vis + 1.0 - mask_target)
        intensity_map = weight_ir * (y_fused - y_ir).abs() + weight_vis * (y_fused - y_vis).abs()
        loss_intensity = self._masked_mean(intensity_map, valid)

        grad_fx, grad_fy = _sobel(y_fused)
        grad_vx, grad_vy = _sobel(y_vis)
        grad_ix, grad_iy = _sobel(y_ir)
        grad_f = torch.sqrt(grad_fx.square() + grad_fy.square() + 1e-12)
        grad_v = torch.sqrt(grad_vx.square() + grad_vy.square() + 1e-12)
        grad_i = torch.sqrt(grad_ix.square() + grad_iy.square() + 1e-12)
        tex_map = (grad_f - torch.maximum(grad_v, grad_i)).abs()
        loss_texture = self._masked_mean(tex_map, valid)
        loss_fusion = loss_intensity + 10.0 * loss_texture

        loss_semantic = self.semantic_loss(outputs["logits"], labels)
        rec_vis = outputs["rec_vis"].clamp(0.0, 1.0)
        rec_ir = outputs["rec_ir"].clamp(0.0, 1.0)
        loss_reconstruction = (
            F.l1_loss(rec_vis, visible) + 0.1 * (1.0 - _ssim(rec_vis, visible))
            + F.l1_loss(rec_ir, infrared) + 0.1 * (1.0 - _ssim(rec_ir, infrared))
        )

        total = loss_fusion + 0.25 * loss_semantic + loss_reconstruction
        return total, {
            "fusion": loss_fusion,
            "intensity": loss_intensity,
            "texture": loss_texture,
            "semantic": loss_semantic,
            "reconstruction": loss_reconstruction,
        }
