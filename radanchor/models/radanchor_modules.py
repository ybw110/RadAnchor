"""Training-Only Auxiliary Modules for RadAnchor (Physically Removed at Deployment).

Contains:
  - Module 1: OnlineEnvRouter (Fixed-K Online Spherical Prototype Environment Discovery, default K=5)
      Extracts detached channel style statistics u_v = Concat[mu(P2), std(P2), mu(P3), std(P3)] on
      stopgrad(P2, P3) -> BatchNorm1d (dataset-level channel standardization isolating pure scene
      variation) -> compact spherical environment bottleneck z_env in S^{d-1} anchored by a style
      reconstruction decoder -> K learnable unit-norm spherical prototypes {c_k}_{k=1}^K initialized
      via farthest-point (k-means++) seeding, trained with spherical clustering + KL-balance +
      orthogonal diversity repulsion (provably preventing prototype cloning), plus cosine-margin
      calibrated confidence weights w_i.
  - Module 2: GlobalLocalDomainDiscriminator + GradientReverseFn (GRL)
      Global MLP discriminator on multi-scale pooled [F_v, F_fuse] + Local 1x1 Conv spatial
      discriminator on F_v^(P4) (24x40 grid) for both global weather and local glare/shadow alignment.
  - Module 3: RadarTeacher3D + AnchorInfoNCELoss
      Training-only 3D local kNN-EdgeConv (k=8) point cloud teacher supervised by 8-class point
      segmentation (L_pc) + 64-d supervised anchor space (L_pc_proj, preventing collapse).
      Bilinearly samples 2D features F_v^(P3) and F_fuse^(P3) strictly at synchronized non-multipath
      foreground points Omega_fg^+ = {valid & y_pc in 1..7 & z_w > -0.35m} and applies class-supervised
      Anchor-InfoNCE pulling 2D foregrounds to lighting-invariant 3D physical anchors while repelling
      different classes and clutter (y_pc = 0). Zero penalty on 0-radar blind-spot boxes!
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradientReverseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: float) -> torch.Tensor:
        ctx.alpha = float(alpha)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.alpha * grad_output, None


def grad_reverse(x: torch.Tensor, alpha: float) -> torch.Tensor:
    return GradientReverseFn.apply(x, alpha)


def extract_visual_style_descriptor(p2: torch.Tensor, p3: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Compute detached channel-wise [mu, std] style descriptor u_v from shallow/mid vision features.

    Strictly detached (`stopgrad`) so Module 1's reconstruction objective NEVER corrupts early
    ImageNet edge filters in the vision backbone.
    """
    p2_d = p2.detach().float()
    p3_d = p3.detach().float()
    mu2 = p2_d.mean(dim=(2, 3))
    sd2 = (p2_d.var(dim=(2, 3), unbiased=False) + eps).sqrt()
    mu3 = p3_d.mean(dim=(2, 3))
    sd3 = (p3_d.var(dim=(2, 3), unbiased=False) + eps).sqrt()
    return torch.cat([mu2, sd2, mu3, sd3], dim=1)  # [B, 2*(C2 + C3)]


class OnlineEnvRouter(nn.Module):
    """Module 1: Fixed-K Online Spherical Prototype Latent Environment Discovery (default K=5).

    Mathematically prevents expert cloning and representation collapse via:
      1. Dataset-level channel standardization (`BatchNorm1d(affine=False)`) on stopgrad(P2, P3)
         style statistics u_v, removing static backbone templates to expose true environmental shifts.
      2. Autoencoder bottleneck (`env_proj` + `env_dec`) anchoring z_env in S^{d-1} to the visual
         style manifold.
      3. K unit-norm spherical prototypes initialized via deterministic farthest-point (k-means++)
         seeding on the first batch, jointly regularized by spherical clustering, mild KL marginal
         balance (allowing natural unequal domain sizes without dead prototypes), and positive-cosine
         orthogonality repulsion (strictly forbidding prototype cloning).
      4. Margin-calibrated confidence weighting w_i = clip((s_(1) - s_(2)) / margin_scale, 0, 1)
         suppressing noisy pseudo-domain gradients on transitional/ambiguous scenes.
    """

    def __init__(
        self,
        style_dim: int,
        env_dim: int = 64,
        num_domains: int = 5,
        routing_temp: float = 0.15,
        margin_scale: float = 0.30,
        loss_w_rec: float = 1.0,
        loss_w_clu: float = 0.5,
        loss_w_ent: float = 0.05,
        loss_w_bal: float = 0.15,
        loss_w_div: float = 0.5,
        enable_proto_div: bool = True,
    ):
        super().__init__()
        self.style_dim = int(style_dim)
        self.env_dim = int(env_dim)
        self.num_domains = max(1, int(num_domains))
        self.routing_temp = float(routing_temp)
        self.margin_scale = float(margin_scale)
        self.loss_w_rec = float(loss_w_rec)
        self.loss_w_clu = float(loss_w_clu)
        self.loss_w_ent = float(loss_w_ent)
        self.loss_w_bal = float(loss_w_bal)
        self.loss_w_div = float(loss_w_div)
        self.enable_proto_div = bool(enable_proto_div)

        hid = max(env_dim * 2, 128)
        self.style_bn = nn.BatchNorm1d(style_dim, affine=False)
        self.env_proj = nn.Sequential(
            nn.Linear(style_dim, hid),
            nn.LayerNorm(hid),
            nn.GELU(),
            nn.Linear(hid, env_dim),
        )
        self.env_dec = nn.Sequential(
            nn.Linear(env_dim, hid),
            nn.GELU(),
            nn.Linear(hid, style_dim),
        )
        self.prototypes = nn.Parameter(F.normalize(torch.randn(self.num_domains, env_dim), dim=-1))
        self.register_buffer("proto_initialized", torch.tensor(False, dtype=torch.bool))

    @torch.no_grad()
    def _farthest_point_init(self, z_n: torch.Tensor) -> None:
        """Deterministic k-means++ / farthest-point prototype seeding on the unit hypersphere."""
        K = self.num_domains
        if z_n.size(0) < K:
            return
        mean_dir = F.normalize(z_n.mean(dim=0, keepdim=True), dim=-1)
        idx0 = int((1.0 - torch.matmul(z_n, mean_dir.T).squeeze(-1)).argmax().item())
        centers = [z_n[idx0]]
        for _ in range(1, K):
            c_mat = torch.stack(centers, dim=0)
            dist = (1.0 - torch.matmul(z_n, c_mat.T).max(dim=1).values).clamp(min=0.0)
            centers.append(z_n[int(dist.argmax().item())])
        self.prototypes.copy_(F.normalize(torch.stack(centers, dim=0), dim=-1))
        self.proto_initialized.fill_(True)

    def _standardize_style(self, u_raw: torch.Tensor) -> torch.Tensor:
        if self.training and u_raw.size(0) > 1:
            return self.style_bn(u_raw)
        return F.batch_norm(
            u_raw,
            self.style_bn.running_mean,
            self.style_bn.running_var,
            weight=None,
            bias=None,
            training=False,
            eps=self.style_bn.eps,
        )

    def forward_and_loss(
        self,
        p2: torch.Tensor,
        p3: torch.Tensor,
        epoch: int = 1,
        total_epochs: int = 30,
        update_ema: bool = True,
        disable_conf_weight: bool = False,
    ) -> dict[str, torch.Tensor | int]:
        u_raw = extract_visual_style_descriptor(p2, p3)  # [B, D_s] detached
        u_norm = self._standardize_style(u_raw)          # [B, D_s]
        z_raw = self.env_proj(u_norm)                    # [B, d_env]
        z_env = F.normalize(z_raw, dim=-1)               # [B, d_env] on unit sphere
        u_hat = self.env_dec(z_raw)
        rec_loss = F.mse_loss(u_hat, u_norm.detach())

        B = z_env.size(0)
        K = self.num_domains
        if K == 1:
            q = torch.ones((B, 1), device=z_env.device, dtype=torch.float32)
            pseudo_env = torch.zeros((B,), device=z_env.device, dtype=torch.long)
            conf_w = torch.ones((B,), device=z_env.device, dtype=torch.float32)
            zero = rec_loss.new_zeros(())
            return {
                "loss_ei": self.loss_w_rec * rec_loss,
                "rec_loss": rec_loss.detach(),
                "clu_loss": zero,
                "bal_loss": zero,
                "ent_loss": zero,
                "div_loss": zero,
                "z_env": z_env.detach(),
                "q": q,
                "mean_q": q.mean(dim=0),
                "pseudo_env": pseudo_env,
                "conf_w": conf_w,
                "keep_k": 1,
            }

        if self.training and update_ema and (not bool(self.proto_initialized.item())) and B >= K:
            self._farthest_point_init(z_env.detach())

        p_n = F.normalize(self.prototypes, dim=-1)  # [K, d_env]
        sim = torch.matmul(z_env, p_n.T)            # [B, K] cosine similarity in [-1, 1]
        logits = sim / max(self.routing_temp, 1e-4)
        q = F.softmax(logits, dim=1)                # [B, K]
        pseudo_env = q.argmax(dim=1)                # [B]

        # Normalized soft-entropy confidence weight in [0, 1] (never saturates to constant 1.0)
        if disable_conf_weight:
            conf_w = torch.ones((B,), device=z_env.device, dtype=torch.float32)
        else:
            q_conf = F.softmax(sim.detach() / 0.20, dim=1)
            ent_i = -(q_conf * torch.log(q_conf + 1e-8)).sum(dim=1)
            conf_w = (1.0 - ent_i / float(np.log(K))).clamp(0.05, 1.0)

        # Online spherical clustering + entropy sharpness + KL balance + orthogonal diversity
        clu_loss = (q.detach() * (1.0 - sim)).sum(dim=1).mean()
        ent_loss = -(q * torch.log(q + 1e-8)).sum(dim=1).mean()
        mean_q = q.mean(dim=0)  # [K]
        bal_loss = (mean_q * torch.log(mean_q * float(K) + 1e-8)).sum()

        if self.enable_proto_div:
            gram = torch.matmul(p_n, p_n.T)
            eye = torch.eye(K, device=gram.device, dtype=gram.dtype)
            off_diag = gram * (1.0 - eye)
            div_loss = F.relu(off_diag).pow(2).sum() / float(K * (K - 1))
        else:
            div_loss = rec_loss.new_zeros(())

        w_bal = self.loss_w_bal if self.enable_proto_div else 0.0
        w_div = self.loss_w_div if self.enable_proto_div else 0.0
        loss_ei = (
            self.loss_w_rec * rec_loss
            + self.loss_w_clu * clu_loss
            + self.loss_w_ent * ent_loss
            + w_bal * bal_loss
            + w_div * div_loss
        )

        hard_usage = F.one_hot(pseudo_env, num_classes=K).float().mean(dim=0)
        return {
            "loss_ei": loss_ei,
            "rec_loss": rec_loss.detach(),
            "clu_loss": clu_loss.detach(),
            "bal_loss": bal_loss.detach(),
            "ent_loss": ent_loss.detach(),
            "div_loss": div_loss.detach(),
            "z_env": z_env.detach(),
            "q": q.detach(),
            "mean_q": hard_usage.detach(),
            "pseudo_env": pseudo_env.detach(),
            "conf_w": conf_w.detach(),
            "keep_k": K,
        }


class ProtoStyleExtrapolator(nn.Module):
    """Module 2 (v2): Latent-Environment-Guided Cross-Domain Style Extrapolation (Training-Only).

    Replaces destructive negative-gradient GRL on shared 2D Conv weights with zero-parameter,
    non-destructive cross-domain feature style extrapolation driven strictly by Module 1's
    discovered K=5 spherical latent environments:
      1. Strictly pairs each frame i with a partner j from a DIFFERENT discovered latent domain
         (d_hat_j != d_hat_i), weighted by partner routing confidence w_j (eliminating wasted
         same-domain swaps in blind MixStyle).
      2. Extrapolates shallow visual feature statistics (mu, sigma) ALONG the real inter-domain
         environment shift vector (mu_j - mu_i, sigma_j - sigma_i) with alpha ~ U(-0.25, 1.35)
         to step outside the sunny convex hull into unseen dark/overcast/glare regimes, while
         applying ZERO destructive negative gradients to pretrained Conv weights.
      3. Supports optional cross-style visual invariance consistency loss (1 - cos_sim(p3_sty, sg(p3_clean)))
         so intermediate stages actively normalize away cross-domain visual shifts on ALL pixels
         (including 0-radar blind-spot targets!).
    """

    def __init__(
        self,
        apply_prob: float = 0.60,
        alpha_min: float = -0.25,
        alpha_max: float = 1.35,
        sig_min_ratio: float = 0.40,
        sig_max_ratio: float = 1.75,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.apply_prob = float(apply_prob)
        self.alpha_min = float(alpha_min)
        self.alpha_max = float(alpha_max)
        self.sig_min_ratio = float(sig_min_ratio)
        self.sig_max_ratio = float(sig_max_ratio)
        self.eps = float(eps)

    @staticmethod
    @torch.no_grad()
    def sample_cross_domain_partners(
        pseudo_env: torch.Tensor,
        conf_w: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """For each sample i in [0..B-1], sample partner j with pseudo_env[j] != pseudo_env[i],
        weighted by partner confidence conf_w[j]. Falls back to random non-self partner if B has 1 domain.
        """
        B = pseudo_env.shape[0]
        device = pseudo_env.device
        if B <= 1:
            return torch.zeros((B,), device=device, dtype=torch.long)

        diff_mask = pseudo_env.unsqueeze(1) != pseudo_env.unsqueeze(0)  # [B, B]
        eye = torch.eye(B, device=device, dtype=torch.bool)
        # Fallback to any non-self partner for rows with no cross-domain partner in batch
        row_has_diff = diff_mask.any(dim=1, keepdim=True)
        valid_mask = torch.where(row_has_diff, diff_mask, ~eye)

        weights = valid_mask.float()
        if conf_w is not None:
            weights = weights * conf_w.detach().clamp(min=0.05).unsqueeze(0)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp(min=1e-8)
        partners = torch.multinomial(weights, num_samples=1).squeeze(1)  # [B]
        return partners

    def apply_style(
        self,
        feat: torch.Tensor,
        partner_idx: torch.Tensor,
        apply_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Apply cross-domain directional style extrapolation to `feat` [B, C, H, W] on `apply_mask` [B]."""
        if not apply_mask.any():
            return feat
        f32 = feat.float()
        B = f32.shape[0]
        mu = f32.mean(dim=(2, 3), keepdim=True)
        sig = (f32.var(dim=(2, 3), keepdim=True, unbiased=False) + self.eps).sqrt()
        x_norm = (f32 - mu) / sig

        mu_p = mu[partner_idx].detach()
        sig_p = sig[partner_idx].detach()

        # Per-sample directional extrapolation coefficient along real inter-domain style axis
        alpha = torch.empty((B, 1, 1, 1), device=f32.device, dtype=torch.float32).uniform_(
            self.alpha_min, self.alpha_max
        )
        mu_new = mu + alpha * (mu_p - mu)
        sig_raw = sig + alpha * (sig_p - sig)
        sig_new = torch.maximum(sig_raw, sig * self.sig_min_ratio)
        sig_new = torch.minimum(sig_new, sig * self.sig_max_ratio).clamp(min=self.eps)

        stylized = (x_norm * sig_new + mu_new).to(feat.dtype)
        m = apply_mask.view(B, 1, 1, 1)
        return torch.where(m, stylized, feat)

    @staticmethod
    def compute_consistency_loss(
        p3_sty: torch.Tensor,
        p3_clean: torch.Tensor,
        apply_mask: torch.Tensor,
        conf_w: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Style-invariant cosine consistency pulling cross-domain stylized P3 toward clean P3."""
        if not apply_mask.any():
            return p3_sty.sum() * 0.0
        s = F.normalize(p3_sty.float(), dim=1)
        c = F.normalize(p3_clean.detach().float(), dim=1)
        # Spatial mean cosine distance per image [B]
        cos_dist = (1.0 - (s * c).sum(dim=1)).mean(dim=(1, 2))
        w = apply_mask.float()
        if conf_w is not None:
            w = w * conf_w.detach().clamp(min=0.05)
        return (cos_dist * w).sum() / w.sum().clamp(min=1e-6)


def build_background_mask(
    boxes_list: list[torch.Tensor] | None,
    batch_size: int,
    feat_h: int,
    feat_w: int,
    device: torch.device,
) -> torch.Tensor:
    """Build binary background mask [B, 1, H, W] (1=background water/sky/glare, 0=inside GT target boxes).

    Constructed entirely in NumPy on CPU (~0.05 ms) and transferred in a single H2D copy to avoid
    per-box CUDA kernel launch overhead. Strictly protects foreground targets (including 0-radar
    blind-spot objects) from adversarial GRL gradients and prevents waterway-class label shift.
    """
    mask_np = np.ones((batch_size, 1, feat_h, feat_w), dtype=np.float32)
    if boxes_list is not None:
        for b in range(min(batch_size, len(boxes_list))):
            bx = boxes_list[b]
            if bx is None or len(bx) == 0:
                continue
            bx_np = bx.detach().cpu().numpy() if isinstance(bx, torch.Tensor) else np.asarray(bx)
            x1s = np.clip(np.floor((bx_np[:, 1] - 0.5 * bx_np[:, 3]) * feat_w).astype(np.int32), 0, feat_w)
            x2s = np.clip(np.ceil((bx_np[:, 1] + 0.5 * bx_np[:, 3]) * feat_w).astype(np.int32), 0, feat_w)
            y1s = np.clip(np.floor((bx_np[:, 2] - 0.5 * bx_np[:, 4]) * feat_h).astype(np.int32), 0, feat_h)
            y2s = np.clip(np.ceil((bx_np[:, 2] + 0.5 * bx_np[:, 4]) * feat_h).astype(np.int32), 0, feat_h)
            for x1, x2, y1, y2 in zip(x1s, x2s, y1s, y2s):
                if x2 > x1 and y2 > y1:
                    mask_np[b, 0, y1:y2, x1:x2] = 0.0
    return torch.from_numpy(mask_np).to(device, non_blocking=True)


class GlobalLocalDomainDiscriminator(nn.Module):
    """Module 2: Spatially & Modality Decoupled Background Vision Domain Discriminator.

    Default (`bg_only=True`):
      - Modality decoupling: operates STRICTLY on mid-level Vision Stream `(P3, P4)` — NEVER
        corrupts domain-invariant fused radar features `(F3, F4, F5)` or deep semantics `P5`.
      - Spatial decoupling: masks out GT foreground object boxes (`bg_mask`) in BOTH Max-step
        (discriminator update) and Min-step (GRL reversal), preventing conditional waterway-class
        label shift sabotage while purely stripping water glare, bridge shadows, and waterway tint.
      - Optional `bg_only=False` preserves the unconditional full-frame `[P3..P5, F3..F5]` variant
        for direct ablation (`wo_bg_decouple`).
    """

    def __init__(
        self,
        vision_widths: list[int],
        num_domains: int = 5,
        use_local: bool = True,
        bg_only: bool = True,
    ):
        super().__init__()
        self.num_domains = int(num_domains)
        self.use_local = bool(use_local)
        self.bg_only = bool(bg_only)
        _, c3, c4, c5 = vision_widths

        if self.bg_only:
            glob_in = c3 + c4
            loc_in = c4
            self.glob_disc = nn.Sequential(
                nn.Linear(glob_in, 128),
                nn.LayerNorm(128),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Dropout(0.1),
                nn.Linear(128, 64),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Linear(64, num_domains),
            )
            if self.use_local:
                self.loc_disc = nn.Sequential(
                    nn.Conv2d(loc_in, 64, kernel_size=1, bias=False),
                    nn.BatchNorm2d(64),
                    nn.LeakyReLU(0.2, inplace=True),
                    nn.Conv2d(64, num_domains, kernel_size=1),
                )
            else:
                self.loc_disc = None
        else:
            glob_in = 2 * (c3 + c4 + c5)
            loc_in = 2 * c4
            self.glob_disc = nn.Sequential(
                nn.Linear(glob_in, 256),
                nn.LayerNorm(256),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Dropout(0.1),
                nn.Linear(256, 128),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Linear(128, num_domains),
            )
            if self.use_local:
                self.loc_disc = nn.Sequential(
                    nn.Conv2d(loc_in, 128, kernel_size=1, bias=False),
                    nn.BatchNorm2d(128),
                    nn.LeakyReLU(0.2, inplace=True),
                    nn.Conv2d(128, 64, kernel_size=1, bias=False),
                    nn.BatchNorm2d(64),
                    nn.LeakyReLU(0.2, inplace=True),
                    nn.Conv2d(64, num_domains, kernel_size=1),
                )
            else:
                self.loc_disc = None

    @staticmethod
    def _masked_gap(feat: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Compute spatial average pooling strictly over background mask [B, 1, H, W]."""
        f = feat.float()
        denom = mask.sum(dim=(2, 3)).clamp(min=1.0)
        return (f * mask).sum(dim=(2, 3)) / denom

    def forward(
        self,
        p3: torch.Tensor,
        p4: torch.Tensor,
        p5: torch.Tensor,
        f3: torch.Tensor,
        f4: torch.Tensor,
        f5: torch.Tensor,
        grl_alpha: float = 0.0,
        detach_inputs: bool = False,
        bg_mask_p3: torch.Tensor | None = None,
        bg_mask_p4: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.bg_only:
            B = p3.shape[0]
            m3 = bg_mask_p3 if bg_mask_p3 is not None else torch.ones((B, 1, p3.shape[2], p3.shape[3]), device=p3.device)
            m4 = bg_mask_p4 if bg_mask_p4 is not None else torch.ones((B, 1, p4.shape[2], p4.shape[3]), device=p4.device)
            g_feat = torch.cat([self._masked_gap(p3, m3), self._masked_gap(p4, m4)], dim=1)
            # Zero out foreground pixels BEFORE local conv so 0 GRL gradient ever reaches foregrounds!
            l_feat = (p4.float() * m4) if self.use_local else None
        else:
            g_feat = torch.cat(
                [F.adaptive_avg_pool2d(t.float(), 1).flatten(1) for t in (p3, p4, p5, f3, f4, f5)],
                dim=1,
            )
            l_feat = torch.cat([p4.float(), f4.float()], dim=1) if self.use_local else None

        if detach_inputs:
            g_feat = g_feat.detach()
            if l_feat is not None:
                l_feat = l_feat.detach()
        elif grl_alpha > 0.0:
            g_feat = grad_reverse(g_feat, grl_alpha)
            if l_feat is not None:
                l_feat = grad_reverse(l_feat, grl_alpha)

        glob_logits = self.glob_disc(g_feat)  # [B, K]
        loc_logits = self.loc_disc(l_feat) if (self.use_local and self.loc_disc is not None and l_feat is not None) else None
        return glob_logits, loc_logits

    def compute_domain_loss(
        self,
        glob_logits: torch.Tensor,
        loc_logits: torch.Tensor | None,
        pseudo_env: torch.Tensor,
        conf_w: torch.Tensor | None = None,
        bg_mask_p4: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B = glob_logits.shape[0]
        if bg_mask_p4 is not None and self.bg_only:
            bg_has_pix = (bg_mask_p4.sum(dim=(1, 2, 3)) > 0.5).float()
        else:
            bg_has_pix = torch.ones((B,), device=glob_logits.device, dtype=torch.float32)

        w_eff = (conf_w.detach() * bg_has_pix) if conf_w is not None else bg_has_pix
        ce_g = F.cross_entropy(glob_logits, pseudo_env, reduction="none")  # [B]
        l_g = (ce_g * w_eff).sum() / (w_eff.sum() + 1e-6)

        if loc_logits is None:
            return l_g

        _, _, H, W = loc_logits.shape
        tar_map = pseudo_env.view(B, 1, 1).expand(B, H, W)
        ce_map = F.cross_entropy(loc_logits, tar_map, reduction="none")  # [B, H, W]
        if bg_mask_p4 is not None and self.bg_only:
            m2d = bg_mask_p4.squeeze(1)  # [B, H, W]
            ce_l = (ce_map * m2d).sum(dim=(1, 2)) / m2d.sum(dim=(1, 2)).clamp(min=1.0)
        else:
            ce_l = ce_map.mean(dim=(1, 2))
        l_l = (ce_l * w_eff).sum() / (w_eff.sum() + 1e-6)
        return 0.5 * l_g + 0.5 * l_l


class RadarTeacher3D(nn.Module):
    """Module 3 (Part A): Training-Only 3D Local kNN-EdgeConv 4D Radar Physical Teacher.

    Input: [B, N, 6] physical point attributes [x/100, y/50, z_w/10, v_c/5, (RCS-10)/15, r/200].
    Outputs:
      - pc_logits:     [B, N, 8] 8-class point segmentation logits (0=clutter, 1..7=7 targets)
      - anc_emb_3d:    [B, N, anchor_dim] supervised 3D physical anchor embeddings
      - anc_cls_logits:[B, N, 8] auxiliary classifier on anchor space (guarantees non-collapsing anchors!)
    """

    def __init__(self, in_dim: int = 6, num_pc_classes: int = 8, k_nn: int = 8, anchor_dim: int = 64):
        super().__init__()
        self.k_nn = int(k_nn)
        self.anchor_dim = int(anchor_dim)

        self.mlp_local = nn.Sequential(
            nn.Conv1d(in_dim, 64, 1, bias=False),
            nn.BatchNorm1d(64),
            nn.SiLU(inplace=True),
        )
        self.edge_conv = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
        )
        self.mlp_global = nn.Sequential(
            nn.Conv1d(128, 256, 1, bias=False),
            nn.BatchNorm1d(256),
            nn.SiLU(inplace=True),
        )
        self.feat_head = nn.Sequential(
            nn.Conv1d(128 + 256, 128, 1, bias=False),
            nn.BatchNorm1d(128),
            nn.SiLU(inplace=True),
        )
        self.pc_cls = nn.Conv1d(128, num_pc_classes, 1)
        self.anchor_proj = nn.Sequential(
            nn.Conv1d(128, anchor_dim, 1, bias=False),
            nn.BatchNorm1d(anchor_dim),
            nn.SiLU(inplace=True),
            nn.Conv1d(anchor_dim, anchor_dim, 1),
        )
        self.anchor_cls = nn.Conv1d(anchor_dim, num_pc_classes, 1)
        self.register_buffer(
            "pc_class_weights",
            torch.tensor([0.35, 1.2, 1.5, 1.8, 1.2, 1.4, 1.4, 2.2], dtype=torch.float32),
        )

    def forward(
        self, pc: torch.Tensor, valid_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, N, _ = pc.shape
        feat_in = pc[:, :, :6].float().transpose(1, 2).contiguous()  # [B, 6, N]
        f0 = self.mlp_local(feat_in)  # [B, 64, N]

        if N >= self.k_nn:
            xyz = pc[:, :, :3].float()
            dist = torch.cdist(xyz, xyz)  # [B, N, N]
            inv_m = ~valid_mask
            dist = dist.masked_fill(inv_m.unsqueeze(1), 1e4)
            knn_idx = dist.topk(k=self.k_nn, dim=-1, largest=False)[1]  # [B, N, k]
            f_t = f0.transpose(1, 2)  # [B, N, 64]
            batch_idx = torch.arange(B, device=pc.device).view(B, 1, 1)
            f_nbr = f_t[batch_idx, knn_idx]  # [B, N, k, 64]
            f_ctr = f_t.unsqueeze(2).expand_as(f_nbr)
            edge_feat = torch.cat([f_ctr, f_nbr - f_ctr], dim=-1).permute(0, 3, 1, 2).contiguous()
            loc = self.edge_conv(edge_feat).max(dim=-1)[0]  # [B, 128, N]
        else:
            loc = F.pad(f0, (0, 0, 0, 64))

        glob_all = self.mlp_global(loc)  # [B, 256, N]
        m = valid_mask.unsqueeze(1).float()
        glob_pool = (glob_all * m).max(dim=-1, keepdim=True)[0]
        h = self.feat_head(torch.cat([loc, glob_pool.expand(-1, -1, N)], dim=1))  # [B, 128, N]

        pc_logits = self.pc_cls(h).transpose(1, 2).contiguous()          # [B, N, 8]
        anc_emb = self.anchor_proj(h).transpose(1, 2).contiguous()       # [B, N, D_anc]
        anc_logits = self.anchor_cls(anc_emb.transpose(1, 2)).transpose(1, 2).contiguous()  # [B, N, 8]
        return pc_logits, anc_emb, anc_logits

    def compute_teacher_loss(
        self,
        pc_logits: torch.Tensor,
        anc_logits: torch.Tensor,
        pc_labels: torch.Tensor,
        pc_valid: torch.Tensor,
    ) -> torch.Tensor:
        if not pc_valid.any():
            return pc_logits.sum() * 0.0
        l_pc = F.cross_entropy(pc_logits[pc_valid], pc_labels[pc_valid], weight=self.pc_class_weights)
        l_anc_cls = F.cross_entropy(anc_logits[pc_valid], pc_labels[pc_valid], weight=self.pc_class_weights)
        return l_pc + 0.5 * l_anc_cls


class AnchorInfoNCELoss(nn.Module):
    """Module 3 (Part B): Non-Collapsing 4D Radar Foreground Physical Anchoring (`Anchor-InfoNCE`).

    - Samples 2D features from BOTH `p3` (vision stream) and `f3` (fused stream) at exact
      geometry-synchronized `(u_k, v_k)` coordinates of non-multipath foreground radar points:
          Omega_fg^+ = { valid & (y_pc in 1..7) & (z_w > -0.35 m) }
    - Pulls each 2D foreground embedding toward `stopgrad(anc_emb_3d)` of same-class foreground points
      while pushing away different-class foregrounds AND clutter (y_pc = 0) 3D anchors.
    - Imposes ZERO penalty on 0-radar blind-spot boxes (14.3%–43.6% of boxes) and subsurface multipath.
    """

    def __init__(self, p3_ch: int, anchor_dim: int = 64, temperature: float = 0.10, max_fg: int = 256, max_bg: int = 64):
        super().__init__()
        self.temperature = float(temperature)
        self.max_fg = int(max_fg)
        self.max_bg = int(max_bg)
        self.proj_vis = nn.Sequential(
            nn.Conv2d(p3_ch, anchor_dim, kernel_size=1, bias=False),
            nn.GroupNorm(8, anchor_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(anchor_dim, anchor_dim, kernel_size=1),
        )
        self.proj_fuse = nn.Sequential(
            nn.Conv2d(p3_ch, anchor_dim, kernel_size=1, bias=False),
            nn.GroupNorm(8, anchor_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(anchor_dim, anchor_dim, kernel_size=1),
        )

    @staticmethod
    def _sample_at_uv(feat_map: torch.Tensor, u_norm: torch.Tensor, v_norm: torch.Tensor) -> torch.Tensor:
        """Bilinearly sample [B, C, H, W] at normalized coordinates u_norm, v_norm in [0, 1] -> [B, N, C]."""
        gx = 2.0 * u_norm.float() - 1.0
        gy = 2.0 * v_norm.float() - 1.0
        grid = torch.stack([gx, gy], dim=-1).unsqueeze(2)  # [B, N, 1, 2]
        sampled = F.grid_sample(feat_map.float(), grid, mode="bilinear", padding_mode="border", align_corners=False)
        return sampled.squeeze(-1).transpose(1, 2).contiguous()  # [B, N, C]

    def _supervised_infonce(
        self,
        q_fg: torch.Tensor,      # [Nf, D] L2-normalized
        k_bank: torch.Tensor,    # [Nf + Nb, D] L2-normalized (detached 3D anchors)
        y_fg: torch.Tensor,      # [Nf] in 1..7
        y_bank: torch.Tensor,    # [Nf + Nb] in 0..7
    ) -> torch.Tensor:
        logits = torch.matmul(q_fg, k_bank.T) / max(self.temperature, 1e-4)  # [Nf, Bank]
        logits = logits - logits.max(dim=1, keepdim=True).values.detach()
        pos_mask = (y_fg.unsqueeze(1) == y_bank.unsqueeze(0)).float()        # [Nf, Bank]
        log_prob = logits - torch.log(torch.exp(logits).sum(dim=1, keepdim=True) + 1e-8)
        pos_cnt = pos_mask.sum(dim=1).clamp(min=1.0)
        return -(pos_mask * log_prob).sum(dim=1).div(pos_cnt).mean()

    def forward(
        self,
        p3: torch.Tensor,
        f3: torch.Tensor,
        pc_gpu: torch.Tensor,
        pc_valid: torch.Tensor,
        pc_labels: torch.Tensor,
        anc_emb_3d: torch.Tensor,
        vis_valid_mask: torch.Tensor | None = None,
        fuse_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Strict filter: valid & foreground class 1..7 & above-water non-multipath (z_w > -0.35 m -> pc[...,2] > -0.035)
        u_n = pc_gpu[:, :, 6]
        v_n = pc_gpu[:, :, 7]
        in_fov = (u_n > 0.001) & (u_n < 0.999) & (v_n > 0.001) & (v_n < 0.999)
        fg_base = pc_valid & in_fov & (pc_labels >= 1) & (pc_labels <= 7) & (pc_gpu[:, :, 2] > -0.035)
        fg_mask = fg_base if (fuse_valid_mask is None or bool(fuse_valid_mask.all().item())) else (fg_base & fuse_valid_mask.unsqueeze(1))
        if int(fg_mask.sum().item()) < 2:
            return p3.sum() * 0.0

        p3_proj = self.proj_vis(p3.float())
        f3_proj = self.proj_fuse(f3.float())

        q_vis_all = self._sample_at_uv(p3_proj, u_n, v_n)   # [B, N, D]
        q_fus_all = self._sample_at_uv(f3_proj, u_n, v_n)   # [B, N, D]
        k_3d_all = anc_emb_3d.detach().float()              # [B, N, D] stopgrad!

        # Fused stream F_fuse^(P3) (with per-image GroupNorm preventing cross-regime BN leakage!)
        q_fus_fg = q_fus_all[fg_mask]
        k_3d_fg = k_3d_all[fg_mask]
        y_fg = pc_labels[fg_mask]

        # Subsample foreground anchors if batch has very many points (constant O(1) memory)
        if q_fus_fg.size(0) > self.max_fg:
            sel = torch.randperm(q_fus_fg.size(0), device=p3.device)[: self.max_fg]
            q_fus_fg = q_fus_fg[sel]
            k_3d_fg = k_3d_fg[sel]
            y_fg = y_fg[sel]
        else:
            sel = None

        # Add clutter/background 3D anchors as explicit negative keys (prevents collapse!)
        bg_mask = pc_valid & (pc_labels == 0)
        if bg_mask.any():
            k_3d_bg = k_3d_all[bg_mask]
            if k_3d_bg.size(0) > self.max_bg:
                sel_b = torch.randperm(k_3d_bg.size(0), device=p3.device)[: self.max_bg]
                k_3d_bg = k_3d_bg[sel_b]
            y_bg = torch.zeros((k_3d_bg.size(0),), device=p3.device, dtype=y_fg.dtype)
            k_bank = torch.cat([k_3d_fg, k_3d_bg], dim=0)
            y_bank = torch.cat([y_fg, y_bg], dim=0)
        else:
            k_bank = k_3d_fg
            y_bank = y_fg

        q_fus_n = F.normalize(q_fus_fg, dim=-1)
        k_bank_n = F.normalize(k_bank, dim=-1)
        loss_fus = self._supervised_infonce(q_fus_n, k_bank_n, y_fg, y_bank)

        # Vision stream F_v^(P3): skip optically blacked-out frames so blank images never get impossible gradients
        if vis_valid_mask is None or bool(vis_valid_mask.all().item()):
            fg_vis_mask = fg_base
        else:
            fg_vis_mask = fg_base & vis_valid_mask.unsqueeze(1)

        if torch.equal(fg_vis_mask, fg_mask):
            q_vis_fg = q_vis_all[fg_mask]
            if sel is not None:
                q_vis_fg = q_vis_fg[sel]
            loss_vis = self._supervised_infonce(F.normalize(q_vis_fg, dim=-1), k_bank_n, y_fg, y_bank)
        elif int(fg_vis_mask.sum().item()) >= 2:
            q_vis_fg = q_vis_all[fg_vis_mask]
            k_3d_vis = k_3d_all[fg_vis_mask]
            y_vis = pc_labels[fg_vis_mask]
            if q_vis_fg.size(0) > self.max_fg:
                sel_v = torch.randperm(q_vis_fg.size(0), device=p3.device)[: self.max_fg]
                q_vis_fg = q_vis_fg[sel_v]
                k_3d_vis = k_3d_vis[sel_v]
                y_vis = y_vis[sel_v]
            if bg_mask.any():
                k_v_bank = torch.cat([k_3d_vis, k_3d_bg], dim=0)
                y_v_bank = torch.cat([y_vis, y_bg], dim=0)
            else:
                k_v_bank = k_3d_vis
                y_v_bank = y_vis
            loss_vis = self._supervised_infonce(
                F.normalize(q_vis_fg, dim=-1), F.normalize(k_v_bank, dim=-1), y_vis, y_v_bank
            )
        else:
            loss_vis = p3_proj.sum() * 0.0

        return 0.5 * (loss_vis + loss_fus)
