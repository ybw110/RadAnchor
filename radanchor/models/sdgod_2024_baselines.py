"""2024-2025 Single-Source DGOD Baselines & Box-Only Pseudo Point-Label Generator.

Implements three clean, GPU-vectorized components on the identical Module 0 deployment core:
  1. `build_box_pseudo_pc_labels`: Zero-point-label pseudo supervision generated strictly
     from 2D GT bounding boxes (u, v) and deconfounded height z_w > -0.35 m, removing any
     dependency on manual 3D point-level semantic labels `y_pc`.
  2. `DivAlign` (Danish et al., CVPR 2024): Source-domain visual diversification +
     multi-view detection prediction alignment (objectness, classification, localization).
  3. `PhysAug` (Xu et al., AAAI 2025): Atmospheric-optics frequency-domain augmentation
     combining global low-frequency Gaussian amplitude filtering and planar sinusoidal
     particle-occlusion wave perturbation.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


@torch.no_grad()
def build_box_pseudo_pc_labels(
    pc_gpu: torch.Tensor,
    pc_val: torch.Tensor,
    boxes_gpu: list[torch.Tensor],
    z_thresh_norm: float = -0.035,
) -> torch.Tensor:
    """Generate pseudo point-level semantic labels strictly from 2D GT boxes and height.

    Args:
        pc_gpu: (B, N, 8) normalized point tensor where
                [:, :, 2] = z_w / 10.0, [:, :, 6] = u_norm, [:, :, 7] = v_norm.
        pc_val: (B, N) bool valid-point mask.
        boxes_gpu: list of B tensors of shape (M_b, 5) with [cls_0to6, cx, cy, w, h] in [0, 1].
        z_thresh_norm: deconfounded height threshold (-0.035 corresponds to z_w > -0.35 m).

    Returns:
        pseudo_lbl: (B, N) int64 tensor in {0 (clutter), 1..7 (foreground classes)}.
    """
    B, N, _ = pc_gpu.shape
    device = pc_gpu.device
    pseudo_lbl = torch.zeros((B, N), dtype=torch.long, device=device)

    u_all = pc_gpu[:, :, 6]
    v_all = pc_gpu[:, :, 7]
    above_water = pc_val & (pc_gpu[:, :, 2] > z_thresh_norm)

    for b in range(B):
        bxs = boxes_gpu[b]
        M = int(bxs.size(0))
        if M == 0:
            continue

        # Sort descending by box area so smaller foreground boxes (higher index) overwrite larger ones
        areas = bxs[:, 3] * bxs[:, 4]
        order = torch.argsort(areas, descending=True)
        bxs_sorted = bxs[order]

        u_b = u_all[b]
        v_b = v_all[b]
        valid_b = above_water[b]
        cls_ids = bxs_sorted[:, 0].long().clamp(0, 6) + 1  # map 0..6 -> 1..7
        x1 = bxs_sorted[:, 1] - 0.5 * bxs_sorted[:, 3]
        x2 = bxs_sorted[:, 1] + 0.5 * bxs_sorted[:, 3]
        y1 = bxs_sorted[:, 2] - 0.5 * bxs_sorted[:, 4]
        y2 = bxs_sorted[:, 2] + 0.5 * bxs_sorted[:, 4]

        # 100% sync-free vectorized containment: (M, N), highest matching index (smallest box) wins
        inside = (
            (u_b.unsqueeze(0) >= x1.unsqueeze(1))
            & (u_b.unsqueeze(0) <= x2.unsqueeze(1))
            & (v_b.unsqueeze(0) >= y1.unsqueeze(1))
            & (v_b.unsqueeze(0) <= y2.unsqueeze(1))
            & valid_b.unsqueeze(0)
        )
        priority = torch.arange(1, M + 1, device=device, dtype=torch.long).unsqueeze(1) * inside.long()
        best_idx = priority.argmax(dim=0)   # (N,)
        has_hit = inside.any(dim=0)         # (N,)
        pseudo_lbl[b] = torch.where(has_hit, cls_ids[best_idx], pseudo_lbl[b])

    return pseudo_lbl


# =============================================================================
# DivAlign (Danish et al., CVPR 2024): Source Diversification + Multi-View Align
# =============================================================================

@torch.no_grad()
def apply_divalign_diversification(img: torch.Tensor) -> torch.Tensor:
    """Create diversified RGB view via randomized weather/photometric/blur/noise corruptions.

    Geometry is strictly preserved so 2D boxes and 6-ch radar projections remain aligned.
    Args:
        img: (B, 3, H, W) float tensor in [0, 1].
    """
    B, C, H, W = img.shape
    device = img.device
    dtype = img.dtype
    x = img.float().clone()

    # 1. Gamma / low-light / overexposure shift (simulates nightfall, dim overcast, glare)
    p_gamma = torch.rand((B, 1, 1, 1), device=device)
    gamma = torch.where(
        p_gamma < 0.5,
        torch.empty((B, 1, 1, 1), device=device).uniform_(1.25, 2.60),  # dim / dark
        torch.empty((B, 1, 1, 1), device=device).uniform_(0.55, 0.90),  # glare / bright
    )
    apply_g = (torch.rand((B, 1, 1, 1), device=device) < 0.75).float()
    x_g = x.clamp(1e-4, 1.0).pow(gamma)
    x = apply_g * x_g + (1.0 - apply_g) * x

    # 2. Atmospheric haze / fog veil scattering: I' = t * I + (1 - t) * A
    apply_haze = (torch.rand((B, 1, 1, 1), device=device) < 0.55).float()
    trans = torch.empty((B, 1, 1, 1), device=device).uniform_(0.45, 0.85)
    airlight = torch.empty((B, 3, 1, 1), device=device).uniform_(0.62, 0.92)
    x_haze = trans * x + (1.0 - trans) * airlight
    x = apply_haze * x_haze + (1.0 - apply_haze) * x

    # 3. Color-channel cast & desaturation (simulates rainy/overcast blue-gray water tint)
    ch_scale = torch.empty((B, 3, 1, 1), device=device).uniform_(0.78, 1.22)
    gray = x.mean(dim=1, keepdim=True)
    sat = torch.empty((B, 1, 1, 1), device=device).uniform_(0.35, 1.20)
    x = (gray + sat * (x - gray)) * ch_scale

    # 4. Mild spatial blur (5x5 box/Gaussian approximation) on ~40% of frames
    apply_blur = (torch.rand((B, 1, 1, 1), device=device) < 0.40).float()
    if bool((apply_blur > 0).any().item()):
        k1d = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], device=device) / 16.0
        k2d = (k1d[:, None] * k1d[None, :]).view(1, 1, 5, 5).expand(C, 1, 5, 5)
        x_blur = F.conv2d(F.pad(x, (2, 2, 2, 2), mode="reflect"), k2d, groups=C)
        x = apply_blur * x_blur + (1.0 - apply_blur) * x

    # 5. Sensor shot/read noise on ~45% of frames
    apply_noise = (torch.rand((B, 1, 1, 1), device=device) < 0.45).float()
    sigma = torch.empty((B, 1, 1, 1), device=device).uniform_(0.015, 0.055)
    x = x + apply_noise * sigma * torch.randn_like(x)

    return x.clamp_(0.0, 1.0).to(dtype)


def compute_divalign_pred_alignment(
    det_clean: list[torch.Tensor],
    det_div: list[torch.Tensor],
) -> torch.Tensor:
    """Multi-view detection prediction alignment (Danish et al., CVPR 2024).

    Aligns classification probabilities, objectness confidence, and box regression outputs
    between the clean view (detached teacher target) and diversified view across P3–P5.
    Each tensor in det_clean/det_div has shape (B, 4 + 1 + C, H_l, W_l).
    """
    total_loss = det_div[0].new_zeros((), dtype=torch.float32)
    eps = 1e-6

    for out_c, out_d in zip(det_clean, det_div):
        c_f = out_c.detach().float()
        d_f = out_d.float()

        reg_c, obj_c, cls_c = c_f[:, :4], c_f[:, 4:5], c_f[:, 5:]
        reg_d, obj_d, cls_d = d_f[:, :4], d_f[:, 4:5], d_f[:, 5:]

        p_obj_c = torch.sigmoid(obj_c).clamp(eps, 1.0 - eps)
        p_obj_d = torch.sigmoid(obj_d).clamp(eps, 1.0 - eps)
        # Bernoulli KL(p_clean || p_div) on objectness across all cells
        kl_obj = (
            p_obj_c * torch.log(p_obj_c / p_obj_d)
            + (1.0 - p_obj_c) * torch.log((1.0 - p_obj_c) / (1.0 - p_obj_d))
        ).mean()

        # Foreground-weighted classification KL & box localization alignment
        fg_w = p_obj_c.detach()
        fg_norm = fg_w.sum() + 1e-4

        p_cls_c = torch.sigmoid(cls_c).clamp(eps, 1.0 - eps)
        p_cls_d = torch.sigmoid(cls_d).clamp(eps, 1.0 - eps)
        kl_cls_map = (
            p_cls_c * torch.log(p_cls_c / p_cls_d)
            + (1.0 - p_cls_c) * torch.log((1.0 - p_cls_c) / (1.0 - p_cls_d))
        ).mean(dim=1, keepdim=True)
        loss_cls = (kl_cls_map * fg_w).sum() / fg_norm

        reg_err = F.smooth_l1_loss(reg_d, reg_c, reduction="none").mean(dim=1, keepdim=True)
        loss_reg = (reg_err * fg_w).sum() / fg_norm

        total_loss = total_loss + (kl_obj + loss_cls + 0.5 * loss_reg)

    return total_loss / max(len(det_clean), 1)


# =============================================================================
# PhysAug (Xu et al., AAAI 2025): Atmospheric-Optics Frequency-Domain Augmentation
# =============================================================================

@torch.no_grad()
def apply_physaug_frequency_perturbation(
    img: torch.Tensor,
    apply_prob: float = 0.70,
) -> torch.Tensor:
    """Apply physics-guided atmospheric-optics frequency perturbation (Xu et al., AAAI 2025).

    Combines:
      1. Global non-uniform illumination & scattering via low-frequency Gaussian amplitude
         modulation in 2D Fourier space: I_g = F^{-1}(F(I) * G_freq).
      2. Particle-induced local occlusion via planar sinusoidal frequency/phase waves:
         S^P(x, y) = Re(C * exp(j * 2*pi * f * (x*cos(w) + y*sin(w) + phi))).
    Geometry is strictly preserved so 2D boxes and 6-ch radar projections remain aligned.
    """
    B, C, H, W = img.shape
    device = img.device
    dtype = img.dtype

    apply_mask = torch.rand((B,), device=device) < apply_prob
    if not bool(apply_mask.any().item()):
        return img

    idx = apply_mask.nonzero(as_tuple=False).squeeze(1)
    M = idx.numel()
    x = img[idx].float()

    # 1. Global non-uniform illumination / scattering in 2D FFT frequency spectrum
    F_img = torch.fft.rfft2(x, norm="ortho")
    fy = torch.fft.fftfreq(H, device=device).view(1, 1, H, 1)
    fx = torch.fft.rfftfreq(W, device=device).view(1, 1, 1, W // 2 + 1)
    freq_r2 = fx * fx + fy * fy

    # Randomized Gaussian frequency transfer filter G(fx, fy)
    sigma_f = torch.empty((M, 1, 1, 1), device=device).uniform_(0.14, 0.55)
    g_filter = torch.exp(-0.5 * freq_r2 / (sigma_f * sigma_f))
    # Preserve DC & perturb low-mid amplitude spectrum
    amp_gain = torch.empty((M, C, 1, 1), device=device).uniform_(0.68, 1.28)
    blend_g = torch.empty((M, 1, 1, 1), device=device).uniform_(0.25, 0.80)
    H_freq = (1.0 - blend_g) + blend_g * g_filter
    x_global = torch.fft.irfft2(F_img * H_freq, s=(H, W), norm="ortho") * amp_gain

    # Add randomized atmospheric veil / dark shift
    veil = torch.empty((M, 1, 1, 1), device=device).uniform_(-0.14, 0.20)
    x_global = (x_global + veil).clamp(0.0, 1.0)

    # 2. Particle-induced local occlusion via planar sinusoidal waves S^P(x, y)
    yy = torch.linspace(-1.0, 1.0, H, device=device).view(1, 1, H, 1)
    xx = torch.linspace(-1.0, 1.0, W, device=device).view(1, 1, 1, W)

    # Superpose 2 planar waves (coarse haze band + fine rain/snow streak frequency)
    wave_total = torch.zeros((M, 1, H, W), device=device)
    for f_lo, f_hi in ((0.8, 3.5), (6.0, 24.0)):
        freq = torch.empty((M, 1, 1, 1), device=device).uniform_(f_lo, f_hi)
        omega = torch.empty((M, 1, 1, 1), device=device).uniform_(0.0, 2.0 * math.pi)
        phi = torch.empty((M, 1, 1, 1), device=device).uniform_(-math.pi, math.pi)
        proj = xx * torch.cos(omega) + yy * torch.sin(omega)
        wave = torch.cos(2.0 * math.pi * freq * proj + phi)
        # Unit-RMS normalization (analogous to L2-norm constraint C)
        wave = wave / (wave.pow(2).mean(dim=(2, 3), keepdim=True).sqrt() + 1e-6)
        wave_total = wave_total + 0.5 * wave

    beta = torch.empty((M, 1, 1, 1), device=device).uniform_(0.04, 0.16)
    x_pert = (x_global * (1.0 - beta * wave_total) + 0.5 * beta * wave_total.clamp(min=0.0)).clamp(0.0, 1.0)

    out = img.clone()
    out[idx] = x_pert.to(dtype)
    return out
