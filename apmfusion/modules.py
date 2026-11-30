import torch
import torch.nn as nn
import torch.nn.functional as F

# =========================================================
# Basic blocks
# =========================================================

class ConvBlock(nn.Module):
    """
    通用卷积模块（保持原实现，供其它模块使用）
    """
    def __init__(self, in_channels, out_channels, kernel_size=1, stride=1, act=False, norm=False, bias=None):
        super().__init__()
        if bias is None:
            bias = not norm
        padding = (kernel_size - 1) // 2
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride,
                            padding=padding, bias=bias)]
        if norm:
            layers.append(nn.BatchNorm2d(out_channels))
        if act:
            layers.append(nn.ReLU(inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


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


class ChannelAttention(nn.Module):
    """CBAM-style channel attention."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        c = int(channels)
        r = max(1, int(reduction))
        hidden = max(1, c // r)
        self.mlp = nn.Sequential(
            nn.Conv2d(c, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, c, kernel_size=1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = F.adaptive_avg_pool2d(x, 1)
        mx = F.adaptive_max_pool2d(x, 1)
        w = torch.sigmoid(self.mlp(avg) + self.mlp(mx))
        return x * w


class SpatialAttention(nn.Module):
    """CBAM-style spatial attention."""

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        k = int(kernel_size)
        if k not in (3, 5, 7):
            k = 7
        pad = k // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=k, padding=pad, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = torch.mean(x, dim=1, keepdim=True)
        mx = torch.max(x, dim=1, keepdim=True)[0]
        w = torch.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))
        return x * w


class CrossAttention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0., sr_ratio=1):
        super(CrossAttention, self).__init__()
        assert dim % num_heads == 0, f"dim {dim} should be divided by num_heads {num_heads}."
        self.sr_ratio = sr_ratio
        self.dim = dim
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        # Linear embedding
        self.q1 = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv2 = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        if sr_ratio > 1:
            self.sr = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio)
            self.norm = nn.LayerNorm(dim)

    def forward(self, x1, x2, H, W):
        B1, N1, C1 = x1.shape
        B2, N2, C2 = x2.shape
        assert B1 == B2 and C1 == C2 and N1 == N2, "x1 and x2 should have the same dimensions"

        # B N C -> B N num_head C//num_head -> B C//num_head N num_heads
        q1 = self.q1(x1).reshape(B1, N1, self.num_heads, C1 // self.num_heads).permute(0, 2, 1, 3)

        if self.sr_ratio > 1:
            x2_ = x2.permute(0, 2, 1).reshape(B2, C2, H, W)
            x2_ = self.sr(x2_).reshape(B2, C2, -1).permute(0, 2, 1)
            x2_ = self.norm(x2_)
            kv2 = self.kv2(x2_).reshape(B2, -1, 2, self.num_heads, C2 // self.num_heads).permute(2, 0, 3, 1, 4)
        else:
            kv2 = self.kv2(x2).reshape(B2, -1, 2, self.num_heads, C2 // self.num_heads).permute(2, 0, 3, 1, 4)

            # kv2 = self.kv2(x2).reshape(B2, -1, 2, self.num_heads, C2 // self.num_heads).permute(2, 0, 3, 1, 4)
        k2, v2 = kv2[0], kv2[1]

        attn = (q1 @ k2.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x_atten = (attn @ v2).transpose(1, 2).reshape(B2, N2, C2)
        x_out = self.proj(x_atten + x1)
        x_out = self.proj_drop(x_out)

        return x_out


# =========================================================
# 1) Dual-Modality Feature Extractor (HIN-style sidecar)
# =========================================================

class HINBlock(nn.Module):
    """HINet-style: normalize half channels with InstanceNorm to stabilize low-level statistics."""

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


class SidecarStage(nn.Module):
    """A stage for modality evidence: stack HINBlocks + optional downsample."""

    def __init__(self, dim: int, depth: int = 2, down_to: int | None = None):
        super().__init__()
        self.blocks = nn.Sequential(*[HINBlock(dim) for _ in range(depth)])
        self.down = None
        if down_to is not None:
            self.down = ConvBlock(dim, down_to, kernel_size=3, stride=2, act=True, norm=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.blocks(x)
        if self.down is not None:
            x = self.down(x)
        return x


# =========================================================
# 2) ConvLSTM Memory
# =========================================================

class ConvLSTMCell(nn.Module):
    """Lightweight ConvLSTM cell."""

    def __init__(self, dim: int, kernel_size: int = 3):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(dim * 2, dim * 4, kernel_size=kernel_size, padding=padding, bias=True)

    def forward(self, x: torch.Tensor, h: torch.Tensor, c: torch.Tensor):
        gates = self.conv(torch.cat([x, h], dim=1))
        i, f, o, g = torch.chunk(gates, chunks=4, dim=1)
        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        o = torch.sigmoid(o)
        g = torch.tanh(g)
        c = f * c + i * g
        h = o * torch.tanh(c)
        return h, c


class ConvLSTMSeq(nn.Module):
    """Seq wrapper: input list[Tensor] -> output h_T."""

    def __init__(self, dim: int, step: int = 3, kernel_size: int = 3, norm: bool = True):
        super().__init__()
        self.dim = int(dim)
        self.step = int(step)
        self.cell = ConvLSTMCell(dim=self.dim, kernel_size=kernel_size)
        self.norm = nn.BatchNorm2d(self.dim) if norm else None
        self.act = nn.ReLU(inplace=True)

    def forward(self, features, return_all_states: bool = False):
        assert len(features) == self.step, f"ConvLSTMSeq expects step={self.step}, got {len(features)}"
        h = features[0]
        c = torch.zeros_like(h)
        states = [h]

        for t in range(1, self.step):
            x_t = features[t]
            h, c = self.cell(x_t, h, c)
            if self.norm is not None:
                h = self.act(self.norm(h))
            states.append(h)

        if return_all_states:
            return h, states
        return h


# =========================================================
# 3) Perturbation-guided semantic aggregation
# =========================================================

class ISAM(nn.Module):
    """Accumulate multi-receptive-field evidence and compete spatially by modality."""

    def __init__(self, dim: int, embed_dim: int):
        super().__init__()

        # fixed hyper-params (as used in the best setting)
        self.alpha_down = 4

        # stem align
        self.stem_vis = ConvBlock(dim, embed_dim, kernel_size=3, act=True, norm=True)
        self.stem_inf = ConvBlock(dim, embed_dim, kernel_size=3, act=True, norm=True)

        # multiscale extractors
        self.vis_p1 = ConvBlock(embed_dim, embed_dim, kernel_size=1, act=True, norm=False)
        self.vis_p3 = ConvBlock(embed_dim, embed_dim, kernel_size=3, act=True, norm=False)
        self.vis_p5 = ConvBlock(embed_dim, embed_dim, kernel_size=5, act=True, norm=False)
        self.vis_refine = ConvBlock(embed_dim, embed_dim, kernel_size=3, act=True, norm=True)

        self.inf_p1 = ConvBlock(embed_dim, embed_dim, kernel_size=1, act=True, norm=False)
        self.inf_p3 = ConvBlock(embed_dim, embed_dim, kernel_size=3, act=True, norm=False)
        self.inf_p5 = ConvBlock(embed_dim, embed_dim, kernel_size=5, act=True, norm=False)
        self.inf_refine = ConvBlock(embed_dim, embed_dim, kernel_size=3, act=True, norm=True)

        self.low_fuse_pre = ConvBlock(in_channels=embed_dim * 2, out_channels=embed_dim, kernel_size=3, act=True, norm=True)

        # memory
        self.vis_mem = ConvLSTMSeq(dim=embed_dim, step=3, kernel_size=3, norm=True)
        self.inf_mem = ConvLSTMSeq(dim=embed_dim, step=3, kernel_size=3, norm=True)

        # projections for each modality feature
        self.proj_vis = ConvBlock(embed_dim, embed_dim, kernel_size=1, act=True, norm=True)
        self.proj_inf = ConvBlock(embed_dim, embed_dim, kernel_size=1, act=True, norm=True)

        # spatial weights from fused feat (2-channel weights over {vis, inf})
        self.spatial_weight = nn.Conv2d(embed_dim, 2, kernel_size=1, bias=True)

    @staticmethod
    def _mem_forward(mem: nn.Module, feats: list[torch.Tensor]) -> torch.Tensor:
        return mem(feats, return_all_states=False)

    def _scene_vis(self, x: torch.Tensor) -> torch.Tensor:
        f1 = self.vis_p1(x)
        f3 = self.vis_p3(x)
        f5 = self.vis_p5(x)
        mem_out = self._mem_forward(self.vis_mem, [f5, f3, f1])
        x_ctx = x + mem_out
        return self.vis_refine(x_ctx)

    def _scene_inf(self, x: torch.Tensor) -> torch.Tensor:
        f1 = self.inf_p1(x)
        f3 = self.inf_p3(x)
        f5 = self.inf_p5(x)
        mem_out = self._mem_forward(self.inf_mem, [f5, f3, f1])
        x_ctx = x + mem_out
        return self.inf_refine(x_ctx)

    def _spatial_competition_fusion(self, scene_vis: torch.Tensor, scene_inf: torch.Tensor) -> torch.Tensor:
        # Joint evidence anchor followed by spatial competition between modalities.
        feat_cat = torch.cat([scene_vis, scene_inf], dim=1)   # [B,2C,H,W]
        feat = self.low_fuse_pre(feat_cat)                    # [B,C,H,W]

        # projected modality features
        pv = self.proj_vis(scene_vis)                         # [B,C,H,W]
        pi = self.proj_inf(scene_inf)                         # [B,C,H,W]

        # spatial weights from feat
        w_logits = self.spatial_weight(feat)                  # [B,2,H,W]
        w = torch.softmax(w_logits,dim=1)                    # [B,2,H,W]
        wv = w[:, 0:1]
        wi = w[:, 1:2]

        fused = wv * pv + wi * pi
        mu = feat + fused
        return mu

    def forward(self, vis: torch.Tensor, inf: torch.Tensor) -> torch.Tensor:
        if vis.shape != inf.shape:
            raise ValueError("vis and inf must have the same shape")
        vis_stem = self.stem_vis(vis)
        inf_stem = self.stem_inf(inf)

        scene_vis = self._scene_vis(vis_stem)
        scene_inf = self._scene_inf(inf_stem)

        return self._spatial_competition_fusion(scene_vis, scene_inf)


class MuBackboneStage(nn.Module):
    """Mu-only stage: RestormerBlock stack + optional downsample."""

    def __init__(self, dim: int, depth: int = 2, down_to: int | None = None, heads: int = 4):
        super().__init__()
        self.blocks = nn.Sequential(*[ResBlock(dim=dim) for _ in range(depth)])
        self.down = None
        if down_to is not None:
            self.down = ConvBlock(dim, down_to, kernel_size=3, stride=2, act=True, norm=True)

    def forward(self, mu: torch.Tensor) -> torch.Tensor:
        mu = self.blocks(mu)
        if self.down is not None:
            mu = self.down(mu)
        return mu


# =========================================================
# 5) Feature-level Appearance Perturbation Module (FAPM)
# =========================================================

class FAPM(nn.Module):
    """Apply shared and complementary appearance fields during training only.

    Fixed to the manuscript configuration:
      - Training: mix the shallow feature with structured random fields
      - Eval: identity mapping

    """

    def __init__(self):
        super().__init__()

        # fixed hyper-params (same as the previous defaults)
        self.alpha0, self.alpha1 = 0.3, 0.7
        self.lam0, self.lam1 = 0.0, 1.0
        self.r_min = 0.75

        self.u_scales = (2, 4, 8)
        self.s_scales = (8, 16, 32)
        self.eps_scales = (16, 32, 64)

        self.register_buffer("u_w", self._norm_w((0.20, 0.35, 0.45), len(self.u_scales)), persistent=False)
        self.register_buffer("s_w", self._norm_w((0.15, 0.30, 0.55), len(self.s_scales)), persistent=False)
        self.register_buffer("eps_w", self._norm_w((0.10, 0.25, 0.65), len(self.eps_scales)), persistent=False)

        self.eps_sigma = 0.25
        self.smooth_ks = 3  # smoothing kernel size

    @staticmethod
    def _norm_w(w, n: int) -> torch.Tensor:
        w = [float(x) for x in w]
        if len(w) != n:
            raise ValueError(f"weights length mismatch: {len(w)} vs {n}")
        s = sum(w)
        w = [x / s for x in w]
        return torch.tensor(w, dtype=torch.float32)

    @staticmethod
    def _maybe_smooth(x: torch.Tensor, ks: int) -> torch.Tensor:
        if ks is None or ks <= 1:
            return x
        pad = ks // 2
        return F.avg_pool2d(x, kernel_size=ks, stride=1, padding=pad)

    def _rand_field(self, B, H, W, scales, weights, device, dtype, smooth_ks: int = 0) -> torch.Tensor:
        """Multi-scale exogenous random field in [0,1], shape [B,1,H,W]."""
        acc = torch.zeros((B, 1, H, W), device=device, dtype=dtype)
        w = weights.to(device=device, dtype=dtype)

        for i, s in enumerate(scales):
            h = max(1, int(round(H / float(s))))
            w0 = max(1, int(round(W / float(s))))
            n = torch.randn((B, 1, h, w0), device=device, dtype=dtype)
            n = F.interpolate(n, size=(H, W), mode="bilinear", align_corners=False)
            acc = acc + w[i] * n

        field = torch.sigmoid(acc)
        field = self._maybe_smooth(field, smooth_ks)
        return field

    def forward(self, fv: torch.Tensor, fi: torch.Tensor):
        # Eval: identity
        if not self.training:
            return fv, fi

        if fv.dim() != 4 or fi.dim() != 4:
            raise ValueError("fv/fi must be 4D [B,C,H,W]")
        if fv.shape != fi.shape:
            raise ValueError(f"fv/fi shape mismatch: {fv.shape} vs {fi.shape}")

        B, C, H, W = fv.shape
        device, dtype = fv.device, fv.dtype

        alpha = torch.empty((B, 1, 1, 1), device=device, dtype=dtype).uniform_(self.alpha0, self.alpha1)
        lam = torch.empty((B, 1, 1, 1), device=device, dtype=dtype).uniform_(self.lam0, self.lam1)
        U = self._rand_field(B, H, W, self.u_scales, self.u_w, device, dtype, smooth_ks=self.smooth_ks)
        S = self._rand_field(B, H, W, self.s_scales, self.s_w, device, dtype, smooth_ks=max(self.smooth_ks, 3))

        Dv = lam * S + (1.0 - lam) * U
        Di = lam * S + (1.0 - lam) * (1.0 - U)

        rv = torch.clamp(1.0 - alpha * Dv, min=self.r_min, max=1.0)
        ri = torch.clamp(1.0 - alpha * Di, min=self.r_min, max=1.0)

        eps_v = self._rand_field(B, H, W, self.eps_scales, self.eps_w, device, dtype, smooth_ks=max(self.smooth_ks, 5))
        eps_i = self._rand_field(B, H, W, self.eps_scales, self.eps_w, device, dtype, smooth_ks=max(self.smooth_ks, 5))
        eps_v = (eps_v - 0.5) * (2.0 * self.eps_sigma)
        eps_i = (eps_i - 0.5) * (2.0 * self.eps_sigma)

        rv = rv.expand(B, C, H, W)
        ri = ri.expand(B, C, H, W)
        eps_v = eps_v.expand(B, C, H, W)
        eps_i = eps_i.expand(B, C, H, W)

        fv_e = rv * fv + (1.0 - rv) * eps_v
        fi_e = ri * fi + (1.0 - ri) * eps_i
        return fv_e, fi_e


# =========================================================
# 6) Modality Appearance Representation Module (MARM)
# =========================================================

class MARM(nn.Module):
    def __init__(self, dim, hidden_dim=None, out_dim=None, attn_dim=None,
                 num_heads=1, sr_ratio=1, eps=1e-6):
        super().__init__()
        self.dim = int(dim)
        self.hidden_dim = int(hidden_dim) if hidden_dim is not None else int(dim)
        self.out_dim = int(out_dim) if out_dim is not None else int(dim)

        self.attn_dim = int(attn_dim) if attn_dim is not None else self.out_dim
        self.num_heads = int(num_heads)
        self.sr_ratio = int(sr_ratio)
        self.eps = float(eps)

        if self.attn_dim % self.num_heads != 0:
            raise ValueError(f"attn_dim={self.attn_dim} must be divisible by num_heads={self.num_heads}")

        # evidence extractor
        self.evi = nn.Sequential(
            nn.Conv2d(self.dim * 2, self.hidden_dim, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.hidden_dim, self.hidden_dim, kernel_size=1, bias=True),
        )

        # 两路权重：VIS / IR
        self.w_logits = nn.Conv2d(self.hidden_dim, 2, kernel_size=1, bias=True)

        self.to_pv = nn.Sequential(
            nn.Conv2d(self.dim, self.out_dim, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.out_dim, self.out_dim, kernel_size=1, bias=True),
        )
        self.to_pi = nn.Sequential(
            nn.Conv2d(self.dim, self.out_dim, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.out_dim, self.out_dim, kernel_size=1, bias=True),
        )

        # query / context projection
        self.q_proj = nn.Conv2d(self.out_dim, self.attn_dim, kernel_size=1, bias=True)
        self.ctx_v_proj = nn.Conv2d(self.dim, self.attn_dim, kernel_size=1, bias=True)
        self.ctx_i_proj = nn.Conv2d(self.dim, self.attn_dim, kernel_size=1, bias=True)

        # 串行 cross-attention
        # 第一步：用 P_base 查询 VIS context
        self.attn_v = CrossAttention(dim=self.attn_dim, num_heads=self.num_heads, sr_ratio=self.sr_ratio)
        # 第二步：用 z1 查询 IR context
        self.attn_i = CrossAttention(dim=self.attn_dim, num_heads=self.num_heads, sr_ratio=self.sr_ratio)

        self.imp_v_out = nn.Conv2d(self.attn_dim, self.out_dim, kernel_size=1, bias=True)
        self.imp_i_out = nn.Conv2d(self.attn_dim, self.out_dim, kernel_size=1, bias=True)

    @staticmethod
    def _to_tokens(x_4d: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x_4d.shape
        return x_4d.permute(0, 2, 3, 1).reshape(b, h * w, c)

    @staticmethod
    def _to_map(x_3d: torch.Tensor, h: int, w: int) -> torch.Tensor:
        b, hw, c = x_3d.shape
        if hw != h * w:
            raise ValueError(f"token length mismatch: hw={hw} vs H*W={h*w}")
        return x_3d.reshape(b, h, w, c).permute(0, 3, 1, 2)

    def forward(self, fv: torch.Tensor, fi: torch.Tensor) -> torch.Tensor:
        if fv.dim() != 4 or fi.dim() != 4:
            raise ValueError(f"fv/fi must be 4D [B,C,H,W], got {tuple(fv.shape)} and {tuple(fi.shape)}")
        if fv.shape[1] != self.dim or fi.shape[1] != self.dim:
            raise ValueError(f"fv/fi channel mismatch: expect {self.dim}")

        # ---------- P_base ----------
        e = self.evi(torch.cat([fv, fi], dim=1))              # [B, hidden, H, W]

        w = torch.softmax(self.w_logits(e), dim=1)            # [B, 2, H, W]
        w_v, w_i = w[:, 0:1], w[:, 1:2]

        P_v = self.to_pv(fv)                                  # [B, out, H, W]
        P_i = self.to_pi(fi)

        P_base = w_v * P_v + w_i * P_i                        # [B, out, H, W]

        _, _, H, W = P_base.shape

        # ---------- shared contexts ----------
        ctx_v = self.ctx_v_proj(fv)                           # [B, attn_dim, H, W]
        ctx_i = self.ctx_i_proj(fi)

        ctx_v_tok = self._to_tokens(ctx_v)                    # [B, HW, attn_dim]
        ctx_i_tok = self._to_tokens(ctx_i)

        # =========================================================
        # step 1: z1 = P_base + CA_v(P_base, ctx_v)
        # =========================================================
        q0 = self.q_proj(P_base)                              # [B, attn_dim, H, W]
        q0_tok = self._to_tokens(q0)

        imp_v_tok = self.attn_v(q0_tok, ctx_v_tok, H, W)      # [B, HW, attn_dim]
        imp_v_map = self._to_map(imp_v_tok, H, W)             # [B, attn_dim, H, W]
        imp_v = self.imp_v_out(imp_v_map)                     # [B, out, H, W]

        z1 = P_base + imp_v                                   # [B, out, H, W]

        # =========================================================
        # step 2: z2 = z1 + CA_i(z1, ctx_i)
        # =========================================================
        q1 = self.q_proj(z1)                                  # [B, attn_dim, H, W]
        q1_tok = self._to_tokens(q1)

        imp_i_tok = self.attn_i(q1_tok, ctx_i_tok, H, W)      # [B, HW, attn_dim]
        imp_i_map = self._to_map(imp_i_tok, H, W)             # [B, attn_dim, H, W]
        imp_i = self.imp_i_out(imp_i_map)                     # [B, out, H, W]

        z2 = z1 + imp_i                                       # [B, out, H, W]

        P = z2
        return P

# =========================================================
# 7) Appearance-Modulated Fusion Generator (AMFG)
# =========================================================

class AMFG(nn.Module):
    def __init__(self, dim: int, p_dim: int = None, groups: int = None):
        super().__init__()
        self.dim = int(dim)
        self.p_dim = int(p_dim) if p_dim is not None else int(dim)

        self.kernel_sizes = (1, 3)
        if groups is None:
            groups = self.dim
        self.groups = int(groups)
        if self.dim % self.groups != 0:
            raise ValueError(f"AMFG dim={self.dim} must be divisible by groups={self.groups}")

        self.scale_convs = nn.ModuleList([
            nn.Conv2d(
                self.dim, self.dim,
                kernel_size=k, padding=k // 2,
                groups=self.groups, bias=False
            )
            for k in self.kernel_sizes
        ])

        self.num_bases = 2
        self.alpha_logits = nn.Conv2d(self.p_dim, self.num_bases, kernel_size=1, bias=True)

        self.proj = nn.Sequential(
            nn.Conv2d(self.dim, self.dim, kernel_size=5, padding=2, groups=self.dim, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.dim, self.dim, kernel_size=1, bias=True),
        )

        # eta_head: full-resolution DW 3x3 + ReLU + PW 1x1 -> full-channel logits
        self.eta_head = nn.Sequential(
            nn.Conv2d(self.p_dim, self.p_dim, kernel_size=3, padding=1, groups=self.p_dim, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.p_dim, self.dim, kernel_size=1, bias=True),
        )

        self.ca = ChannelAttention(self.dim, reduction=16)
        self.sa = SpatialAttention(kernel_size=7)

    def _apply_branch_attn(self, y1: torch.Tensor, y3: torch.Tensor):
        return self.ca(y1)+y1, self.sa(y3)+y3

    def forward(self, S: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
        if S.dim() != 4 or P.dim() != 4:
            raise ValueError(f"AMFG inputs must be 4D [B,C,H,W], got {tuple(S.shape)} and {tuple(P.shape)}")
        if S.shape[1] != self.dim:
            raise ValueError(f"AMFG semantic feature channel mismatch: expected {self.dim}, got {S.shape[1]}")
        if P.shape[1] != self.p_dim:
            raise ValueError(f"AMFG modality feature channel mismatch: expected {self.p_dim}, got {P.shape[1]}")

        B, C, H, W = S.shape

        # alpha logits from P (may need upsample)
        logits = self.alpha_logits(P)  # [B,2,h,w]
        if logits.shape[-2:] != (H, W):
            logits = F.interpolate(logits, size=(H, W), mode="bilinear", align_corners=False)

        # render branches
        y1 = self.scale_convs[0](S)
        y3 = self.scale_convs[1](S)
        y1, y3 = self._apply_branch_attn(y1, y3)

        alpha = torch.softmax(logits, dim=1)  # [B,2,H,W]
        R = alpha[:, 0:1] * y1 + alpha[:, 1:2] * y3

        R_proj = self.proj(R) + R

        # --------- full-resolution full-channel eta map ---------
        eta_logits = self.eta_head(P)  # [B,dim,h,w]
        if eta_logits.shape[-2:] != (H, W):
            eta_logits = F.interpolate(eta_logits, size=(H, W), mode="bilinear", align_corners=False)

        eta = torch.tanh(eta_logits)  # [B,dim,H,W]
        out = (1.0 - eta) * S + eta * R_proj
        return out


class APMFusionEncoder(nn.Module):

    def __init__(self, in_chans = 3, embed_dims=(32, 64, 128), factor_dim = 96, sidecar_depths=(1, 2, 2), mu_depths=(1, 2, 2), mu_heads=(1, 2, 4)):
        super().__init__()
        d1, d2, d3 = list(embed_dims)
        self.num_levels = 3
        self.factor_dim = int(factor_dim)

        # fixed IV hyper-params
        self._fixed_tau = 1.0
        self._fixed_hp_ks = (3, 5, 7)

        # Keep the first feature scale at the input spatial resolution.
        self.vis_stem = ConvBlock(in_chans, d1, kernel_size=7, stride=1, act=True, norm=True)
        self.ir_stem  = ConvBlock(in_chans, d1, kernel_size=7, stride=1, act=True, norm=True)

        # stage1 sidecar (shared)
        self.sc_vis_s1 = SidecarStage(d1, depth=sidecar_depths[0], down_to=None)
        self.sc_ir_s1  = SidecarStage(d1, depth=sidecar_depths[0], down_to=None)
        # environment simulator
        self.fapm = FAPM()

        # deeper evidence sidecars
        self.sc_vis_s2 = SidecarStage(d1, depth=sidecar_depths[1], down_to=d2)  # /2
        self.sc_vis_s3 = SidecarStage(d2, depth=sidecar_depths[2], down_to=d3)  # /4
        self.sc_ir_s2  = SidecarStage(d1, depth=sidecar_depths[1], down_to=d2)
        self.sc_ir_s3  = SidecarStage(d2, depth=sidecar_depths[2], down_to=d3)

        # Aggregate multi-receptive-field evidence at the input resolution.
        self.isam = ISAM(dim=d1, embed_dim=d1)

        # mu backbone
        self.mu_s2 = MuBackboneStage(d1, depth=mu_depths[1], down_to=d2, heads=mu_heads[1])
        self.mu_s3 = MuBackboneStage(d2, depth=mu_depths[2], down_to=d3, heads=mu_heads[2])

        # project to factor_dim
        self.mu_proj = nn.ModuleList([
            ConvBlock(d1, factor_dim, kernel_size=1, act=False, norm=False),
            ConvBlock(d2, factor_dim, kernel_size=1, act=False, norm=False),
            ConvBlock(d3, factor_dim, kernel_size=1, act=False, norm=False),
        ])
        self.fv_proj = nn.ModuleList([
            ConvBlock(d1, factor_dim, kernel_size=1, act=False, norm=False),
            ConvBlock(d2, factor_dim, kernel_size=1, act=False, norm=False),
            ConvBlock(d3, factor_dim, kernel_size=1, act=False, norm=False),
        ])
        self.fi_proj = nn.ModuleList([
            ConvBlock(d1, factor_dim, kernel_size=1, act=False, norm=False),
            ConvBlock(d2, factor_dim, kernel_size=1, act=False, norm=False),
            ConvBlock(d3, factor_dim, kernel_size=1, act=False, norm=False),
        ])

    def forward(self, x_vis: torch.Tensor, x_ir: torch.Tensor):
        assert x_vis.shape == x_ir.shape, "x_vis and x_ir must have the same shape"

        # ----- Stem -----
        fv1 = self.vis_stem(x_vis)   # [B,d1,H,W]
        fi1 = self.ir_stem(x_ir)     # [B,d1,H,W]

        # ----- Shallow modality features and appearance perturbation -----
        fv1_s = self.sc_vis_s1(fv1)
        fi1_s = self.sc_ir_s1(fi1)
        fv1_e, fi1_e = self.fapm(fv1_s, fi1_s)

        # ----- deeper evidence sidecars -----
        fv2 = self.sc_vis_s2(fv1_s)  # [B,d2,H/2,W/2]
        fi2 = self.sc_ir_s2(fi1_s)
        fv3 = self.sc_vis_s3(fv2)    # [B,d3,H/4,W/4]
        fi3 = self.sc_ir_s3(fi2)

        fv_raw = [fv1_s, fv2, fv3]
        fi_raw = [fi1_s, fi2, fi3]

        # ----- mu (Agg at stage1) + mu-only backbone propagate -----
        mu1 = self.isam(fv1_e, fi1_e)  # [B,d1,H,W]
        mu2 = self.mu_s2(mu1)          # [B,d2,H/2,W/2]
        mu3 = self.mu_s3(mu2)          # [B,d3,H/4,W/4]
        mu_raw = [mu1, mu2, mu3]

        # ----- project to factor_dim -----
        mu_list = [self.mu_proj[i](mu_raw[i]) for i in range(3)]
        fv_list = [self.fv_proj[i](fv_raw[i]) for i in range(3)]
        fi_list = [self.fi_proj[i](fi_raw[i]) for i in range(3)]

        return mu_list, fv_list, fi_list
