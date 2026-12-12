"""Module 0: Zero-Overhead Deployment Detector Core + External Fusion/DG Hooks.

Architecture (identical deployment core across RadAnchor and Base Early-Concat-6Ch):
  - Pretrained Vision Backbone: MobileNetV3-Large (MNv3, primary) or ResNet-18 (R18, scaling)
    producing P2 (1/4), P3 (1/8), P4 (1/16), P5 (1/32)
  - Lightweight MultiScaleRCNet: 6-ch deconfounded radar (or 3-ch for Achelous) producing R3, R4, R5
  - Fusion Layer:
      * residual (default for RadAnchor & Base): F_fuse = CBR(Concat[F_v, F_r]) + F_v
      * saf (SAF-FCOS, Chang et al. T-MM 2020): radar-driven spatial attention modulating F_v
      * cross_attn (CRN/TransCAR paradigm): multi-head cross-attention vision querying radar
      * vision_only (YOLOX, Ge et al. CVPR 2021): F_fuse = F_v
  - Dual-Path PAFPN (Top-Down + Bottom-Up) at uniform width C_fpn
  - YOLOX Decoupled Anchor-Free 2D Detection Heads at P3 (s=8), P4 (s=16), P5 (s=32)
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm


class ConvBNSiLU(nn.Module):
    def __init__(self, in_c: int, out_c: int, k: int = 3, s: int = 1, p: int | None = None, g: int = 1):
        super().__init__()
        if p is None:
            p = k // 2
        self.block = nn.Sequential(
            nn.Conv2d(in_c, out_c, k, stride=s, padding=p, groups=g, bias=False),
            nn.BatchNorm2d(out_c),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class MixStyle2D(nn.Module):
    """MixStyle (Zhou et al., ICLR 2021): zero-parameter, zero-inference-overhead style mixing."""

    def __init__(self, p: float = 0.5, alpha: float = 0.1, eps: float = 1e-6):
        super().__init__()
        self.p = float(p)
        self.alpha = float(alpha)
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (not self.training) or (torch.rand(1).item() > self.p) or x.size(0) < 2:
            return x
        B = x.size(0)
        mu = x.mean(dim=(2, 3), keepdim=True)
        var = x.var(dim=(2, 3), keepdim=True, unbiased=False)
        sig = (var + self.eps).sqrt()
        x_norm = (x - mu) / sig

        beta_dist = torch.distributions.Beta(self.alpha, self.alpha)
        lmda = beta_dist.sample((B, 1, 1, 1)).to(device=x.device, dtype=x.dtype)
        perm = torch.randperm(B, device=x.device)
        mu_mix = lmda * mu + (1.0 - lmda) * mu[perm]
        sig_mix = lmda * sig + (1.0 - lmda) * sig[perm]
        return x_norm * sig_mix + mu_mix


def perturb_feature_style(x: torch.Tensor, scale: float = 0.25, eps: float = 1e-6) -> torch.Tensor:
    """Randomized channel-wise style perturbation for Single-DGOD (Wu & Deng, CVPR 2022) self-distillation."""
    mu = x.mean(dim=(2, 3), keepdim=True)
    sig = (x.var(dim=(2, 3), keepdim=True, unbiased=False) + eps).sqrt()
    x_norm = (x - mu) / sig
    # Random per-instance affine perturbation of style statistics
    d_mu = torch.randn_like(mu) * (scale * sig.detach())
    d_sig = 1.0 + torch.randn_like(sig) * scale
    sig_p = (sig * d_sig.clamp(0.5, 1.5)).clamp(min=eps)
    mu_p = mu + d_mu
    return x_norm * sig_p + mu_p


class PretrainedMobileNetV3Backbone(nn.Module):
    """ImageNet-pretrained MobileNetV3-Large producing P2(24), P3(40), P4(112), P5(160)."""

    def __init__(self, pretrained: bool = True, use_mixstyle: bool = False):
        super().__init__()
        weights = tvm.MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained else None
        feats = tvm.mobilenet_v3_large(weights=weights).features
        self.stage2 = nn.Sequential(*feats[0:4])   # stride 4,  24 ch
        self.stage3 = nn.Sequential(*feats[4:7])   # stride 8,  40 ch
        self.stage4 = nn.Sequential(*feats[7:13])  # stride 16, 112 ch
        self.stage5 = nn.Sequential(*feats[13:16]) # stride 32, 160 ch
        self.widths = [24, 40, 112, 160]
        self.fpn_width = 128
        self.mixstyle = MixStyle2D(p=0.5, alpha=0.1) if use_mixstyle else None
        self.register_buffer("im_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("im_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward_early(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xn = (x - self.im_mean) / self.im_std
        p2 = self.stage2(xn)
        p3 = self.stage3(p2)
        return p2, p3

    def forward_stage3(self, p2: torch.Tensor) -> torch.Tensor:
        return self.stage3(p2)

    def forward_late(self, p3: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        p4 = self.stage4(p3)
        p5 = self.stage5(p4)
        return p4, p5

    def forward(
        self, x: torch.Tensor, perturb_style: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        xn = (x - self.im_mean) / self.im_std
        p2 = self.stage2(xn)
        if self.mixstyle is not None:
            p2 = self.mixstyle(p2)
        if perturb_style:
            p2 = perturb_feature_style(p2)
        p3 = self.stage3(p2)
        if self.mixstyle is not None:
            p3 = self.mixstyle(p3)
        if perturb_style:
            p3 = perturb_feature_style(p3)
        p4 = self.stage4(p3)
        p5 = self.stage5(p4)
        return p2, p3, p4, p5


class PretrainedResNet18Backbone(nn.Module):
    """ImageNet-pretrained ResNet-18 backbone producing compact P2(48), P3(96), P4(160), P5(224)."""

    def __init__(self, pretrained: bool = True, use_mixstyle: bool = False):
        super().__init__()
        weights = tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        rn = tvm.resnet18(weights=weights)
        self.stem = nn.Sequential(rn.conv1, rn.bn1, rn.relu, rn.maxpool)
        self.layer1 = rn.layer1  # stride 4,  64
        self.layer2 = rn.layer2  # stride 8,  128
        self.layer3 = rn.layer3  # stride 16, 256
        self.layer4 = rn.layer4  # stride 32, 512
        self.proj2 = ConvBNSiLU(64, 48, k=1, s=1, p=0)
        self.proj3 = ConvBNSiLU(128, 96, k=1, s=1, p=0)
        self.proj4 = ConvBNSiLU(256, 160, k=1, s=1, p=0)
        self.proj5 = ConvBNSiLU(512, 224, k=1, s=1, p=0)
        self.widths = [48, 96, 160, 224]
        self.fpn_width = 160
        self.mixstyle = MixStyle2D(p=0.5, alpha=0.1) if use_mixstyle else None
        self.register_buffer("im_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("im_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward_early(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xn = (x - self.im_mean) / self.im_std
        c2 = self.layer1(self.stem(xn))
        c3 = self.layer2(c2)
        return self.proj2(c2), self.proj3(c3)

    def forward_stage3(self, p2_raw_c2: torch.Tensor) -> torch.Tensor:
        return self.proj3(self.layer2(p2_raw_c2))

    def forward_late_from_c3(self, c3: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return self.proj4(c4), self.proj5(c5)

    def forward_early_raw(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        xn = (x - self.im_mean) / self.im_std
        c2 = self.layer1(self.stem(xn))
        c3 = self.layer2(c2)
        return c2, c3, self.proj2(c2), self.proj3(c3)

    def forward(
        self, x: torch.Tensor, perturb_style: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        xn = (x - self.im_mean) / self.im_std
        x0 = self.stem(xn)
        c2 = self.layer1(x0)
        if self.mixstyle is not None:
            c2 = self.mixstyle(c2)
        if perturb_style:
            c2 = perturb_feature_style(c2)
        c3 = self.layer2(c2)
        if self.mixstyle is not None:
            c3 = self.mixstyle(c3)
        if perturb_style:
            c3 = perturb_feature_style(c3)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return self.proj2(c2), self.proj3(c3), self.proj4(c4), self.proj5(c5)


class MultiScaleRCNet(nn.Module):
    """Lightweight multi-receptive-field Radar Encoder for sparse 4D radar projections."""

    def __init__(self, in_ch: int = 6, vision_widths: list[int] | None = None):
        super().__init__()
        w = vision_widths or [24, 40, 112, 160]
        rw = [max(c // 3, 16) for c in w]
        self.r_widths = rw

        def r_stage(cin: int, cout: int) -> nn.Sequential:
            return nn.Sequential(
                nn.AvgPool2d(3, stride=1, padding=1),
                ConvBNSiLU(cin, cout, k=3, s=2, p=1),
                nn.Conv2d(cout, cout, kernel_size=3, stride=1, padding=2, dilation=2, bias=False),
                nn.BatchNorm2d(cout),
                nn.SiLU(inplace=True),
            )

        self.s1 = ConvBNSiLU(in_ch, rw[0], k=3, s=2)  # 1/2
        self.s2 = r_stage(rw[0], rw[0])                # 1/4
        self.s3 = r_stage(rw[0], rw[1])                # 1/8  (R3)
        self.s4 = r_stage(rw[1], rw[2])                # 1/16 (R4)
        self.s5 = r_stage(rw[2], rw[3])                # 1/32 (R5)

    def forward(self, x_r: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.s2(self.s1(x_r))
        r3 = self.s3(x)
        r4 = self.s4(r3)
        r5 = self.s5(r4)
        return r3, r4, r5


class ResidualFusionBlock(nn.Module):
    """Zero-overhead minimal residual fusion: F_fuse = CBR(Concat[F_v, F_r]) + F_v."""

    def __init__(self, v_ch: int, r_ch: int):
        super().__init__()
        self.fuse = ConvBNSiLU(v_ch + r_ch, v_ch, k=1, s=1, p=0)

    def forward(self, fv: torch.Tensor, fr: torch.Tensor) -> torch.Tensor:
        return self.fuse(torch.cat([fv, fr], dim=1)) + fv


class SpatialAttentionFusionBlock(nn.Module):
    """SAF-FCOS Spatial Attention Fusion (Chang et al., IEEE T-MM 2020)."""

    def __init__(self, v_ch: int, r_ch: int):
        super().__init__()
        self.r_attn = nn.Sequential(
            ConvBNSiLU(r_ch, r_ch, k=3, s=1, p=1),
            nn.Conv2d(r_ch, v_ch, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.out_proj = ConvBNSiLU(v_ch + r_ch, v_ch, k=1, s=1, p=0)

    def forward(self, fv: torch.Tensor, fr: torch.Tensor) -> torch.Tensor:
        attn = self.r_attn(fr)
        fv_mod = fv * (1.0 + attn)
        return self.out_proj(torch.cat([fv_mod, fr], dim=1)) + fv


class CrossAttentionFusionBlock(nn.Module):
    """Symmetric Cross-Attention Radar-Camera Fusion (CRN / TransCAR paradigm)."""

    def __init__(self, v_ch: int, r_ch: int, num_heads: int = 4, pool_h: int = 6, pool_w: int = 10):
        super().__init__()
        self.d_model = max((v_ch // num_heads) * num_heads, num_heads * 8)
        self.num_heads = num_heads
        self.head_dim = self.d_model // num_heads
        self.q_proj = nn.Conv2d(v_ch, self.d_model, 1, bias=False)
        self.kv_pool = nn.AdaptiveAvgPool2d((pool_h, pool_w))
        self.k_proj = nn.Conv2d(r_ch, self.d_model, 1, bias=False)
        self.v_proj = nn.Conv2d(r_ch, self.d_model, 1, bias=False)
        self.out_proj = ConvBNSiLU(self.d_model + v_ch, v_ch, k=1, s=1, p=0)

    def forward(self, fv: torch.Tensor, fr: torch.Tensor) -> torch.Tensor:
        B, _, H, W = fv.shape
        q = self.q_proj(fv).view(B, self.num_heads, self.head_dim, H * W).transpose(2, 3)
        fr_p = self.kv_pool(fr)
        K_tok = fr_p.shape[2] * fr_p.shape[3]
        k = self.k_proj(fr_p).view(B, self.num_heads, self.head_dim, K_tok)
        v = self.v_proj(fr_p).view(B, self.num_heads, self.head_dim, K_tok).transpose(2, 3)
        attn = torch.softmax(torch.matmul(q, k) * (self.head_dim ** -0.5), dim=-1)
        out = torch.matmul(attn, v).transpose(2, 3).contiguous().view(B, self.d_model, H, W)
        return self.out_proj(torch.cat([fv, out], dim=1)) + fv


class PAFPN(nn.Module):
    """Standard Dual-Path PAFPN (Top-Down + Bottom-Up) shared identically across ALL methods."""

    def __init__(self, in_channels: list[int], out_ch: int = 128):
        super().__init__()
        c3, c4, c5 = in_channels
        self.lat3 = ConvBNSiLU(c3, out_ch, k=1, s=1, p=0)
        self.lat4 = ConvBNSiLU(c4, out_ch, k=1, s=1, p=0)
        self.lat5 = ConvBNSiLU(c5, out_ch, k=1, s=1, p=0)

        # Top-down refinement
        self.td4 = ConvBNSiLU(out_ch * 2, out_ch, k=3, s=1, p=1)
        self.td3 = ConvBNSiLU(out_ch * 2, out_ch, k=3, s=1, p=1)

        # Bottom-up path aggregation
        self.down3 = ConvBNSiLU(out_ch, out_ch, k=3, s=2, p=1)
        self.bu4 = ConvBNSiLU(out_ch * 2, out_ch, k=3, s=1, p=1)
        self.down4 = ConvBNSiLU(out_ch, out_ch, k=3, s=2, p=1)
        self.bu5 = ConvBNSiLU(out_ch * 2, out_ch, k=3, s=1, p=1)

    def forward(
        self, f3: torch.Tensor, f4: torch.Tensor, f5: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        l3 = self.lat3(f3)
        l4 = self.lat4(f4)
        l5 = self.lat5(f5)

        p4_td = self.td4(torch.cat([l4, F.interpolate(l5, size=l4.shape[-2:], mode="bilinear", align_corners=False)], dim=1))
        p3_out = self.td3(torch.cat([l3, F.interpolate(p4_td, size=l3.shape[-2:], mode="bilinear", align_corners=False)], dim=1))

        p4_out = self.bu4(torch.cat([p4_td, self.down3(p3_out)], dim=1))
        p5_out = self.bu5(torch.cat([l5, self.down4(p4_out)], dim=1))
        return p3_out, p4_out, p5_out


class YOLOXDecoupledHead(nn.Module):
    """Official YOLOX Anchor-Free Decoupled Detection Head (separate reg/obj & cls towers)."""

    def __init__(self, in_c: int, num_classes: int = 7, prior_prob: float = 0.01):
        super().__init__()
        self.stem = ConvBNSiLU(in_c, in_c, k=1, s=1, p=0)
        self.reg_tower = nn.Sequential(ConvBNSiLU(in_c, in_c, 3), ConvBNSiLU(in_c, in_c, 3))
        self.cls_tower = nn.Sequential(ConvBNSiLU(in_c, in_c, 3), ConvBNSiLU(in_c, in_c, 3))
        self.reg_out = nn.Conv2d(in_c, 4, 1)
        self.obj_out = nn.Conv2d(in_c, 1, 1)
        self.cls_out = nn.Conv2d(in_c, num_classes, 1)

        bias_init = -math.log((1.0 - prior_prob) / prior_prob)
        nn.init.zeros_(self.reg_out.bias)
        nn.init.constant_(self.obj_out.bias, bias_init)
        nn.init.constant_(self.cls_out.bias, bias_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        rf = self.reg_tower(h)
        cf = self.cls_tower(h)
        return torch.cat([self.reg_out(rf), self.obj_out(rf), self.cls_out(cf)], dim=1)


class DeploymentDetectorCore(nn.Module):
    """Pure 2D Inference-Time Detector Core (Module 0).

    When RadAnchor finishes training, calling `export_deploy_model()` returns ONLY this
    `DeploymentDetectorCore` instance — physically free of Module 1 (Env Router), Module 2
    (Domain Discriminators + GRL), and Module 3 (3D kNN-EdgeConv Teacher + Anchor-InfoNCE).
    """

    def __init__(
        self,
        backbone_name: str = "MNv3",
        pretrained: bool = True,
        num_classes: int = 7,
        fusion_type: str = "residual",  # residual | saf | cross_attn | vision_only
        radar_in_ch: int = 6,
        use_mixstyle: bool = False,
        blackin_prob: float = 0.0,      # >0 for CRF-Net (Nobis et al., IEEE SDF 2019)
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.num_classes = int(num_classes)
        self.fusion_type = fusion_type
        self.radar_in_ch = int(radar_in_ch)
        self.blackin_prob = float(blackin_prob)

        if backbone_name.lower() in ("mnv3", "mobilenetv3"):
            self.vision_backbone = PretrainedMobileNetV3Backbone(pretrained=pretrained, use_mixstyle=use_mixstyle)
        elif backbone_name.lower() in ("r18", "resnet18"):
            self.vision_backbone = PretrainedResNet18Backbone(pretrained=pretrained, use_mixstyle=use_mixstyle)
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")

        w = self.vision_backbone.widths  # [c2, c3, c4, c5]
        self.vision_widths = w
        fpn_c = self.vision_backbone.fpn_width
        self.fpn_width = fpn_c

        if fusion_type != "vision_only":
            self.radar_encoder = MultiScaleRCNet(in_ch=radar_in_ch, vision_widths=w)
            rw = self.radar_encoder.r_widths
            if fusion_type == "residual":
                self.fuse3 = ResidualFusionBlock(w[1], rw[1])
                self.fuse4 = ResidualFusionBlock(w[2], rw[2])
                self.fuse5 = ResidualFusionBlock(w[3], rw[3])
            elif fusion_type == "saf":
                self.fuse3 = SpatialAttentionFusionBlock(w[1], rw[1])
                self.fuse4 = SpatialAttentionFusionBlock(w[2], rw[2])
                self.fuse5 = SpatialAttentionFusionBlock(w[3], rw[3])
            elif fusion_type == "cross_attn":
                self.fuse3 = CrossAttentionFusionBlock(w[1], rw[1], num_heads=4, pool_h=6, pool_w=10)
                self.fuse4 = CrossAttentionFusionBlock(w[2], rw[2], num_heads=4, pool_h=6, pool_w=10)
                self.fuse5 = CrossAttentionFusionBlock(w[3], rw[3], num_heads=4, pool_h=6, pool_w=10)
            else:
                raise ValueError(f"Unsupported fusion_type: {fusion_type}")
        else:
            self.radar_encoder = None

        self.pafpn = PAFPN(in_channels=w[1:], out_ch=fpn_c)
        self.det_head3 = YOLOXDecoupledHead(fpn_c, num_classes=num_classes)
        self.det_head4 = YOLOXDecoupledHead(fpn_c, num_classes=num_classes)
        self.det_head5 = YOLOXDecoupledHead(fpn_c, num_classes=num_classes)

    def forward_from_vision_pyramid(
        self,
        p2: torch.Tensor,
        p3: torch.Tensor,
        p4: torch.Tensor,
        p5: torch.Tensor,
        rmap: torch.Tensor | None = None,
        return_features: bool = False,
    ) -> dict[str, torch.Tensor | list[torch.Tensor]]:
        if self.fusion_type == "vision_only" or self.radar_encoder is None:
            f3, f4, f5 = p3, p4, p5
        else:
            assert rmap is not None, "Radar map required for multimodal detector"
            xr_in = rmap[:, : self.radar_in_ch]
            r3, r4, r5 = self.radar_encoder(xr_in)
            f3 = self.fuse3(p3, r3)
            f4 = self.fuse4(p4, r4)
            f5 = self.fuse5(p5, r5)

        n3, n4, n5 = self.pafpn(f3, f4, f5)
        det_outs = [self.det_head3(n3), self.det_head4(n4), self.det_head5(n5)]

        out: dict[str, torch.Tensor | list[torch.Tensor]] = {"det_outs": det_outs}
        if return_features:
            out["p2"] = p2
            out["p3"] = p3
            out["p4"] = p4
            out["p5"] = p5
            out["f3"] = f3
            out["f4"] = f4
            out["f5"] = f5
            out["n3"] = n3
            out["n4"] = n4
            out["n5"] = n5
        return out

    def forward(
        self,
        img: torch.Tensor,
        rmap: torch.Tensor | None = None,
        return_features: bool = False,
        perturb_style: bool = False,
    ) -> dict[str, torch.Tensor | list[torch.Tensor]]:
        x_img = img
        x_r = rmap
        # CRF-Net BlackIn modality dropout (training only)
        if self.training and self.blackin_prob > 0.0 and self.fusion_type != "vision_only":
            B = x_img.size(0)
            drop_img = (torch.rand(B, device=x_img.device) < self.blackin_prob).view(B, 1, 1, 1)
            x_img = torch.where(drop_img, torch.zeros_like(x_img), x_img)

        p2, p3, p4, p5 = self.vision_backbone(x_img, perturb_style=perturb_style)
        return self.forward_from_vision_pyramid(p2, p3, p4, p5, rmap=x_r, return_features=return_features)
