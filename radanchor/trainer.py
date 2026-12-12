"""Unified Training, Evaluation & Physical Interpretability Probe Engine for RadAnchor V2.

Implements:
  - Single-forward 3-step alternating optimization for RadAnchor (opt_ei, opt_disc, opt_main)
  - External DG baselines: MixStyle, SWDA-Det, EIIL, Single-DGOD
  - Internal ablations: Base, w/o Radar Anchor, w/o GRL, w/o Online Routing (K-Means),
    w/o Progressive Merge, w/o Conf Weight, w/o Local Disc, w/o Height Deconfounding
  - 3-stage latent-domain & feature evolution probes (Stage 0 init / Stage 1 post-warmup / Stage 2 final)
  - Full COCO detection evaluation + Blind-Spot Recall (BSR@0.5) + fine-grained OOD condition breakdown
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data_pipeline import prepare_batch_on_device
from .losses_and_metrics import (
    compute_yolox_simota_loss,
    decode_detections,
    DetectionMetricAccumulator,
)
from .models.factory import RadAnchorDetector
from .models.radanchor_modules import (
    extract_visual_style_descriptor,
    build_background_mask,
    GlobalLocalDomainDiscriminator,
)
from .models.sdgod_2024_baselines import (
    build_box_pseudo_pc_labels,
    apply_divalign_diversification,
    compute_divalign_pred_alignment,
    apply_physaug_frequency_perturbation,
)


@dataclass
class TrainConfig:
    epochs: int = 30
    batch_size: int = 32
    img_h: int = 384
    img_w: int = 640
    lr: float = 1e-3
    lr_disc: float = 5e-4
    lr_ei: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip: float = 10.0
    # Warmup & RadAnchor schedules
    ei_warmup_epochs: int = 3        # Epochs 1..3: warm up detector + Module 1 router before GRL
    pc_warmup_epochs: int = 2        # Epochs 1..2: warm up 3D teacher before Anchor-InfoNCE
    grl_lambda_max: float = 0.15     # S-curve max GRL reversal factor
    loss_w_adv: float = 0.10         # Weight on confidence-weighted adversarial loss (GRL ablations / SWDA)
    loss_w_cons: float = 0.20        # Weight on cross-style visual consistency loss (ProtoStyle v2.3 default)
    loss_w_pc: float = 0.40          # Weight on training-only 3D teacher supervised point loss
    loss_w_anc: float = 0.10         # Weight on GroupNorm 4D radar foreground Anchor-InfoNCE loss
    blackout_prob: float = 0.15      # Modality-balancing optical blackout prob (active when spec.use_blackout=True)
    blackout_mode: str = "input"     # "input" (mixed-batch zero RGB before E_v) | "fusion" (zero F_v entering fusion)
    anchor_on_blackout: bool = True  # If True, Anchor-InfoNCE also distills 3D->2D on F_fuse^(P3) during optical blackout
    proto_apply_prob: float = 0.55   # Fraction of total batch stylized by ProtoStyle (disjoint from blackout)
    # External DG baseline hyperparams
    eiil_warmup_epochs: int = 5
    eiil_reweight: float = 2.5
    sdgod_distill_w: float = 0.25
    # Evaluation & diagnostics
    eval_every: int = 5
    conf_thresh: float = 0.05
    nms_iou: float = 0.50
    probe_max_samples: int = 1600
    seed: int = 42


def _set_requires_grad(module: nn.Module | None, enable: bool) -> None:
    if module is None:
        return
    for p in module.parameters():
        p.requires_grad = enable


def _numpy_kmeans(x: np.ndarray, k: int, n_iter: int = 20, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(x)
    if n == 0:
        return np.zeros((0,), dtype=np.int64)
    k = max(1, min(int(k), n))
    # Standardize features before clustering
    mu = x.mean(axis=0, keepdims=True)
    sd = x.std(axis=0, keepdims=True) + 1e-6
    xn = (x - mu) / sd
    centers = xn[rng.choice(n, size=k, replace=False)].copy()
    labels = np.zeros(n, dtype=np.int64)
    for _ in range(n_iter):
        d2 = ((xn[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        new_lbl = d2.argmin(axis=1)
        if np.array_equal(new_lbl, labels):
            break
        labels = new_lbl
        for j in range(k):
            m = labels == j
            if m.any():
                centers[j] = xn[m].mean(axis=0)
    return labels


def compute_grl_lambda(epoch: int, warmup_epochs: int, total_epochs: int, lam_max: float) -> float:
    if epoch <= warmup_epochs or lam_max <= 0.0:
        return 0.0
    denom = max(float(total_epochs - warmup_epochs), 1.0)
    p = min(max((epoch - warmup_epochs) / denom, 0.0), 1.0)
    return float(lam_max * (2.0 / (1.0 + math.exp(-10.0 * p)) - 1.0))


class RadAnchorTrainer:
    def __init__(
        self,
        model: RadAnchorDetector,
        cfg: TrainConfig,
        device: torch.device,
    ):
        self.model = model.to(device)
        self.spec = model.spec
        self.cfg = cfg
        self.device = device
        # Native hardware AMP selection:
        #   - Ampere+ (A100/RTX30/40, sm >= 8): BF16 (no GradScaler needed)
        #   - Volta/Turing (V100/T4, sm == 7):  FP16 TensorCores + GradScaler (2.5x speedup, losses stay FP32!)
        #   - Pascal/CPU (sm < 7):              FP32
        if device.type == "cuda":
            major_cc = torch.cuda.get_device_capability(device)[0]
            if major_cc >= 8 and torch.cuda.is_bf16_supported():
                self.amp_dtype: torch.dtype | None = torch.bfloat16
            elif major_cc == 7:
                self.amp_dtype = torch.float16
            else:
                self.amp_dtype = None
        else:
            self.amp_dtype = None
        self.use_bf16 = self.amp_dtype == torch.bfloat16
        self.amp_mode = "bf16" if self.amp_dtype == torch.bfloat16 else ("fp16" if self.amp_dtype == torch.float16 else "fp32")
        self.scaler = torch.amp.GradScaler("cuda", enabled=(self.amp_dtype == torch.float16))

        # Decoupled optimizers preventing momentum contamination between adversarial players
        self.opt_main = torch.optim.AdamW(
            self.model.main_parameters(),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
        )
        self.sched_main = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.opt_main, T_max=max(cfg.epochs, 1), eta_min=cfg.lr * 0.01
        )

        self.opt_ei = (
            torch.optim.AdamW(self.model.env_router.parameters(), lr=cfg.lr_ei, weight_decay=cfg.weight_decay)
            if self.model.env_router is not None
            else None
        )
        self.opt_disc = (
            torch.optim.AdamW(self.model.domain_disc.parameters(), lr=cfg.lr_disc, weight_decay=cfg.weight_decay)
            if self.model.domain_disc is not None
            else None
        )

        # Offline pseudo-domain cache for SWDA-Det / w/o Online Routing (K-Means) and EIIL sample weights
        self._static_pseudo_env: np.ndarray | None = None
        self._eiil_sample_weights: np.ndarray | None = None

    def _amp_ctx(self):
        if self.amp_dtype is not None:
            return torch.amp.autocast(device_type="cuda", dtype=self.amp_dtype)
        return torch.amp.autocast(device_type=self.device.type, enabled=False)

    @torch.no_grad()
    def refresh_static_kmeans_domains(self, loader: DataLoader, epoch: int) -> None:
        """Offline K-Means style clustering for SWDA-Det & `wo_online_routing_kmeans` ablation."""
        self.model.eval()
        feats, idxs = [], []
        for batch in loader:
            img, rmap, _, _, _ = prepare_batch_on_device(
                batch, self.device, img_h=self.cfg.img_h, img_w=self.cfg.img_w, augment=False
            )
            with self._amp_ctx():
                out = self.model(img, rmap, return_features=True)
            u_v = extract_visual_style_descriptor(out["p2"], out["p3"])
            feats.append(u_v.cpu().numpy())
            idxs.append(batch["sample_idx"].numpy())

        all_f = np.concatenate(feats, axis=0)
        all_i = np.concatenate(idxs, axis=0)
        labels = _numpy_kmeans(all_f, k=self.spec.num_domains, n_iter=20, seed=self.cfg.seed + epoch)
        table = np.zeros(int(all_i.max()) + 1, dtype=np.int64)
        table[all_i] = labels
        self._static_pseudo_env = table

    @torch.no_grad()
    def refresh_eiil_weights(self, loader: DataLoader) -> None:
        """EIIL (Creager et al., ICML 2021): infer worst-case 2-environment split from warmup detection loss."""
        self.model.eval()
        losses, idxs = [], []
        for batch in loader:
            img, rmap, _, _, _ = prepare_batch_on_device(
                batch, self.device, img_h=self.cfg.img_h, img_w=self.cfg.img_w, augment=False
            )
            with self._amp_ctx():
                out = self.model(img, rmap, return_features=False)
            _, per_s, _ = compute_yolox_simota_loss(
                out["det_outs"],
                batch["boxes_gpu"],
                num_classes=self.model.core.num_classes,
                img_h=self.cfg.img_h,
                img_w=self.cfg.img_w,
                return_per_sample=True,
            )
            losses.append(per_s.detach().cpu().numpy().reshape(-1, 1))
            idxs.append(batch["sample_idx"].numpy())

        all_l = np.concatenate(losses, axis=0)
        all_i = np.concatenate(idxs, axis=0)
        labels = _numpy_kmeans(all_l, k=2, n_iter=20, seed=self.cfg.seed)
        means = np.array([all_l[labels == c].mean() if (labels == c).any() else 1.0 for c in range(2)], dtype=np.float64)
        hard_env = int(np.argmax(means))
        w = np.where(labels == hard_env, float(self.cfg.eiil_reweight), 1.0).astype(np.float32)
        w = w / max(float(w.mean()), 1e-6)
        table = np.ones(int(all_i.max()) + 1, dtype=np.float32)
        table[all_i] = w
        self._eiil_sample_weights = table

    @torch.no_grad()
    def collect_diagnostic_probe(self, loader: DataLoader, epoch: int, stage_name: str) -> dict[str, Any]:
        """Collect compact latent-domain & feature snapshot for 3-stage t-SNE + physical attribution."""
        self.model.eval()
        max_n = self.cfg.probe_max_samples
        z_env_list, fv_list, ff_list, env_list, conf_list = [], [], [], [], []
        meta_cols = {"frame_key": [], "weather": [], "lighting": [], "time": [], "waterway": [], "Position": []}
        collected = 0

        for batch in loader:
            if collected >= max_n:
                break
            img, rmap, _, _, _ = prepare_batch_on_device(
                batch, self.device, img_h=self.cfg.img_h, img_w=self.cfg.img_w, augment=False
            )
            with self._amp_ctx():
                out = self.model(img, rmap, return_features=True)

            p2, p3, p4, p5 = out["p2"], out["p3"], out["p4"], out["p5"]
            f3, f4, f5 = out["f3"], out["f4"], out["f5"]
            fv_vec = torch.cat([F.adaptive_avg_pool2d(t.float(), 1).flatten(1) for t in (p3, p4, p5)], dim=1)
            ff_vec = torch.cat([F.adaptive_avg_pool2d(t.float(), 1).flatten(1) for t in (f3, f4, f5)], dim=1)

            if self.model.env_router is not None:
                ei_out = self.model.env_router.forward_and_loss(
                    p2, p3, epoch=max(epoch, 1), total_epochs=self.cfg.epochs, update_ema=False
                )
                z_env = ei_out["z_env"].cpu().numpy()
                p_env = ei_out["pseudo_env"].cpu().numpy()
                c_w = ei_out["conf_w"].cpu().numpy()
            else:
                z_env = extract_visual_style_descriptor(p2, p3).cpu().numpy()
                p_env = np.zeros((img.size(0),), dtype=np.int64)
                c_w = np.ones((img.size(0),), dtype=np.float32)

            take = min(img.size(0), max_n - collected)
            z_env_list.append(z_env[:take])
            fv_list.append(fv_vec[:take].cpu().numpy())
            ff_list.append(ff_vec[:take].cpu().numpy())
            env_list.append(p_env[:take])
            conf_list.append(c_w[:take])
            for k_src, k_dst in (
                ("frame_keys", "frame_key"),
                ("weather", "weather"),
                ("lighting", "lighting"),
                ("time", "time"),
                ("waterway", "waterway"),
                ("Position", "Position"),
            ):
                meta_cols[k_dst].extend(batch[k_src][:take])
            collected += take

        return {
            "stage": stage_name,
            "epoch": epoch,
            "z_env": np.concatenate(z_env_list, axis=0) if z_env_list else np.zeros((0, 1), dtype=np.float32),
            "fv": np.concatenate(fv_list, axis=0) if fv_list else np.zeros((0, 1), dtype=np.float32),
            "ff": np.concatenate(ff_list, axis=0) if ff_list else np.zeros((0, 1), dtype=np.float32),
            "pseudo_env": np.concatenate(env_list, axis=0) if env_list else np.zeros((0,), dtype=np.int64),
            "conf_w": np.concatenate(conf_list, axis=0) if conf_list else np.zeros((0,), dtype=np.float32),
            **{k: np.array(v, dtype=object) for k, v in meta_cols.items()},
        }

    def train_one_epoch(self, train_loader: DataLoader, epoch: int) -> dict[str, Any]:
        # Refresh offline pseudo-domains / EIIL weights when required
        if self.spec.use_static_kmeans and (self._static_pseudo_env is None or epoch == 1 or epoch % 3 == 0):
            self.refresh_static_kmeans_domains(train_loader, epoch)
        if self.spec.dg_mode == "eiil" and epoch == self.cfg.eiil_warmup_epochs + 1:
            self.refresh_eiil_weights(train_loader)

        self.model.train()
        grl_alpha = (
            compute_grl_lambda(epoch, self.cfg.ei_warmup_epochs, self.cfg.epochs, self.cfg.grl_lambda_max)
            if self.spec.use_grl
            else 0.0
        )
        anc_active = self.spec.use_radar_anchor and (epoch > self.cfg.pc_warmup_epochs)
        need_feats = (
            (self.model.env_router is not None)
            or (self.model.domain_disc is not None)
            or (self.model.anchor_loss_fn is not None)
            or (self.spec.dg_mode == "single_dgod")
        )

        # Linear 1-epoch LR warmup
        if epoch == 1:
            for pg in self.opt_main.param_groups:
                pg["lr"] = self.cfg.lr * 0.25

        meters = {
            "loss_total": 0.0,
            "loss_det": 0.0,
            "loss_obj": 0.0,
            "loss_reg": 0.0,
            "loss_cls": 0.0,
            "loss_ei": 0.0,
            "loss_disc": 0.0,
            "loss_adv": 0.0,
            "loss_cons": 0.0,
            "loss_pc": 0.0,
            "loss_anc": 0.0,
            "loss_sdgod": 0.0,
        }
        m_slots = max(1, int(self.spec.num_domains))
        usage_sum = np.zeros(m_slots, dtype=np.float64)
        keep_k_last = m_slots
        steps = 0
        proto_active = (self.model.proto_style is not None) and (epoch >= 2)

        for batch in train_loader:
            img, rmap, pc_gpu, pc_val, pc_lbl = prepare_batch_on_device(
                batch, self.device, img_h=self.cfg.img_h, img_w=self.cfg.img_w, augment=True
            )
            # Zero-point-label mode (RadAnchor Box-Only): synthesize pseudo point labels strictly from 2D GT boxes + z_w > -0.35m
            if self.spec.use_box_pseudo_pc:
                pc_lbl = build_box_pseudo_pc_labels(pc_gpu, pc_val, batch["boxes_gpu"], z_thresh_norm=-0.035)
            # PhysAug (AAAI 2025): frequency-domain atmospheric optics perturbation on RGB (geometry & radar intact)
            if self.spec.dg_mode == "physaug":
                img = apply_physaug_frequency_perturbation(img, apply_prob=0.70)

            pseudo_env: torch.Tensor | None = None
            conf_w: torch.Tensor | None = None
            loss_ei_val = 0.0
            loss_cons_t: torch.Tensor | None = None
            loss_cons_val = 0.0

            # Optional modality-balancing optical blackout (breaks sunny-source radar laziness
            # and enables 3D->2D radar physical distillation via masked Anchor-InfoNCE on F_fuse)
            B_cur = img.size(0)
            p_blk = (
                float(self.cfg.blackout_prob)
                if (
                    self.spec.dg_mode == "radanchor"
                    and self.spec.use_blackout
                    and self.model.core.fusion_type != "vision_only"
                )
                else 0.0
            )
            blk_mode = str(self.cfg.blackout_mode)
            black_m: torch.Tensor | None = None
            vis_valid_mask: torch.Tensor | None = None
            if p_blk > 0.0:
                black_m = torch.rand(B_cur, device=self.device) < p_blk
                min_clean = min(B_cur, max(2, m_slots))
                if int((~black_m).sum().item()) < min_clean:
                    black_m[:min_clean] = False
                if bool(black_m.any().item()):
                    vis_valid_mask = ~black_m
                else:
                    black_m = None

            if proto_active:
                # =====================================================================
                # Two-stage single-step ProtoStyle (+ optional Optical Blackout) forward:
                #   1. Extract shallow visual features (P2, P3) on clean or mixed-blackout batch
                #   2. Step 1 (Module 1): Online K=5 spherical prototype discovery strictly on
                #      uncorrupted non-blackout stopgrad(P2, P3)
                #   3. Step 2 (Module 2): Cross-domain style extrapolation (d_j != d_i) + L_cons
                #      on clean subset; disjoint blackout subset wakes 2D radar encoder E_r
                #   4. Complete late vision + radar fusion + PAFPN + YOLOX head ONCE!
                # =====================================================================
                bb = self.model.core.vision_backbone
                is_r18 = hasattr(bb, "forward_early_raw")
                img_in = (
                    torch.where(black_m.view(B_cur, 1, 1, 1), torch.zeros_like(img), img)
                    if (black_m is not None and blk_mode == "input")
                    else img
                )
                with self._amp_ctx():
                    if is_r18:
                        c2_clean, c3_clean, p2_clean, p3_clean = bb.forward_early_raw(img_in)
                    else:
                        p2_clean, p3_clean = bb.forward_early(img_in)

                clean_idx = (
                    torch.nonzero(~black_m, as_tuple=False).squeeze(1)
                    if (black_m is not None and blk_mode == "input")
                    else None
                )
                if self.model.env_router is not None and self.opt_ei is not None:
                    _set_requires_grad(self.model.env_router, True)
                    p2_ei = p2_clean[clean_idx] if clean_idx is not None else p2_clean
                    p3_ei = p3_clean[clean_idx] if clean_idx is not None else p3_clean
                    ei_out = self.model.env_router.forward_and_loss(
                        p2_ei,
                        p3_ei,
                        epoch=epoch,
                        total_epochs=self.cfg.epochs,
                        update_ema=True,
                        disable_conf_weight=(not self.spec.use_conf_weight),
                    )
                    self.opt_ei.zero_grad(set_to_none=True)
                    ei_out["loss_ei"].backward()
                    torch.nn.utils.clip_grad_norm_(self.model.env_router.parameters(), self.cfg.grad_clip)
                    self.opt_ei.step()

                    if clean_idx is not None:
                        pseudo_env = torch.full((B_cur,), -1, device=self.device, dtype=torch.long)
                        conf_w = torch.zeros((B_cur,), device=self.device, dtype=torch.float32)
                        pseudo_env[clean_idx] = ei_out["pseudo_env"]
                        conf_w[clean_idx] = ei_out["conf_w"]
                    else:
                        pseudo_env = ei_out["pseudo_env"]
                        conf_w = ei_out["conf_w"]
                    loss_ei_val = float(ei_out["loss_ei"].detach().item())
                    usage_sum += ei_out["mean_q"].cpu().numpy()
                    keep_k_last = int(ei_out["keep_k"])
                elif self.spec.use_static_kmeans and self._static_pseudo_env is not None:
                    s_idx = batch["sample_idx"].numpy()
                    p_np = self._static_pseudo_env[s_idx]
                    pseudo_env = torch.from_numpy(p_np).to(self.device, dtype=torch.long)
                    conf_w = torch.ones((B_cur,), device=self.device, dtype=torch.float32)
                    for c in range(m_slots):
                        usage_sum[c] += float((p_np == c).mean())

                ps = self.model.proto_style
                assert ps is not None and pseudo_env is not None
                if clean_idx is not None:
                    partners_c = ps.sample_cross_domain_partners(
                        pseudo_env[clean_idx],
                        conf_w=(conf_w[clean_idx] if (self.spec.use_conf_weight and conf_w is not None) else None),
                    )
                    partners = torch.arange(B_cur, device=self.device, dtype=torch.long)
                    partners[clean_idx] = clean_idx[partners_c]
                else:
                    partners = ps.sample_cross_domain_partners(
                        pseudo_env, conf_w=(conf_w if self.spec.use_conf_weight else None)
                    )

                p_ps_target = float(self.cfg.proto_apply_prob)
                if black_m is not None:
                    p_style_eff = min(1.0, p_ps_target / max(1.0 - p_blk, 0.25))
                    apply_m = (torch.rand(B_cur, device=self.device) < p_style_eff) & (~black_m)
                else:
                    apply_m = torch.rand(B_cur, device=self.device) < p_ps_target

                with self._amp_ctx():
                    if is_r18:
                        if apply_m.any():
                            c2_in = ps.apply_style(c2_clean, partners, apply_m)
                            c3_sub = bb.layer2(c2_in[apply_m])
                            c3_mid = c3_clean.clone()
                            c3_mid[apply_m] = c3_sub.to(c3_mid.dtype)
                            p3_mid = bb.proj3(c3_mid)
                            if self.spec.use_cons and self.cfg.loss_w_cons > 0.0:
                                loss_cons_t = ps.compute_consistency_loss(
                                    p3_mid, p3_clean, apply_m, conf_w=(conf_w if self.spec.use_conf_weight else None)
                                )
                            c3_final = ps.apply_style(c3_mid, partners, apply_m)
                            p3_final = bb.proj3(c3_final)
                        else:
                            c3_final = c3_clean
                            p3_final = p3_clean
                        p4, p5 = bb.forward_late_from_c3(c3_final)
                        p2_out = p2_clean
                    else:
                        if apply_m.any():
                            p2_in = ps.apply_style(p2_clean, partners, apply_m)
                            p3_sub = bb.forward_stage3(p2_in[apply_m])
                            p3_mid = p3_clean.clone()
                            p3_mid[apply_m] = p3_sub.to(p3_mid.dtype)
                            if self.spec.use_cons and self.cfg.loss_w_cons > 0.0:
                                loss_cons_t = ps.compute_consistency_loss(
                                    p3_mid, p3_clean, apply_m, conf_w=(conf_w if self.spec.use_conf_weight else None)
                                )
                            p3_final = ps.apply_style(p3_mid, partners, apply_m)
                        else:
                            p2_in = p2_clean
                            p3_final = p3_clean
                        p4, p5 = bb.forward_late(p3_final)
                        p2_out = p2_in

                    if black_m is not None and blk_mode == "fusion":
                        kv = (~black_m).view(B_cur, 1, 1, 1)
                        p3_f = p3_final * kv.to(p3_final.dtype)
                        p4_f = p4 * kv.to(p4.dtype)
                        p5_f = p5 * kv.to(p5.dtype)
                    else:
                        p3_f, p4_f, p5_f = p3_final, p4, p5

                    out = self.model.core.forward_from_vision_pyramid(
                        p2_out, p3_f, p4_f, p5_f, rmap=rmap, return_features=True
                    )
            else:
                # Standard single live forward pass of Module 0 core detector
                img_in = (
                    torch.where(black_m.view(B_cur, 1, 1, 1), torch.zeros_like(img), img)
                    if (black_m is not None and blk_mode == "input")
                    else img
                )
                with self._amp_ctx():
                    if black_m is not None and blk_mode == "fusion":
                        p2_e, p3_e, p4_e, p5_e = self.model.core.vision_backbone(img_in, perturb_style=False)
                        kv = (~black_m).view(B_cur, 1, 1, 1)
                        out = self.model.core.forward_from_vision_pyramid(
                            p2_e,
                            p3_e * kv.to(p3_e.dtype),
                            p4_e * kv.to(p4_e.dtype),
                            p5_e * kv.to(p5_e.dtype),
                            rmap=rmap,
                            return_features=need_feats,
                        )
                    else:
                        out = self.model(img_in, rmap, return_features=need_feats, perturb_style=False)

                # =====================================================================
                # Step 1 (EI): Online Latent Environment Discovery
                # Updates ONLY Module 1 (env_router) on stopgrad(P2, P3) style statistics
                # =====================================================================
                if self.model.env_router is not None and self.opt_ei is not None:
                    _set_requires_grad(self.model.env_router, True)
                    p2_ei = out["p2"][~black_m] if (black_m is not None and blk_mode == "input") else out["p2"]
                    p3_ei = out["p3"][~black_m] if (black_m is not None and blk_mode == "input") else out["p3"]
                    ei_out = self.model.env_router.forward_and_loss(
                        p2_ei,
                        p3_ei,
                        epoch=epoch,
                        total_epochs=self.cfg.epochs,
                        update_ema=True,
                        disable_conf_weight=(not self.spec.use_conf_weight),
                    )
                    self.opt_ei.zero_grad(set_to_none=True)
                    ei_out["loss_ei"].backward()
                    torch.nn.utils.clip_grad_norm_(self.model.env_router.parameters(), self.cfg.grad_clip)
                    self.opt_ei.step()

                    if black_m is not None and blk_mode == "input":
                        pseudo_env = torch.zeros((B_cur,), device=self.device, dtype=torch.long)
                        conf_w = torch.zeros((B_cur,), device=self.device, dtype=torch.float32)
                        pseudo_env[~black_m] = ei_out["pseudo_env"]
                        conf_w[~black_m] = ei_out["conf_w"]
                    else:
                        pseudo_env = ei_out["pseudo_env"]
                        conf_w = ei_out["conf_w"]
                    loss_ei_val = float(ei_out["loss_ei"].detach().item())
                    usage_sum += ei_out["mean_q"].cpu().numpy()
                    keep_k_last = int(ei_out["keep_k"])
                elif self.spec.use_static_kmeans and self._static_pseudo_env is not None:
                    s_idx = batch["sample_idx"].numpy()
                    p_np = self._static_pseudo_env[s_idx]
                    pseudo_env = torch.from_numpy(p_np).to(self.device, dtype=torch.long)
                    conf_w = torch.ones((B_cur,), device=self.device, dtype=torch.float32)
                    for c in range(m_slots):
                        usage_sum[c] += float((p_np == c).mean())

            # Build foreground-protected background masks once per batch when bg_only decoupling is enabled
            bg_m3: torch.Tensor | None = None
            bg_m4: torch.Tensor | None = None
            if (
                self.model.domain_disc is not None
                and self.model.domain_disc.bg_only
                and epoch > self.cfg.ei_warmup_epochs
            ):
                bg_m3 = build_background_mask(
                    batch["boxes_sync"], img.size(0), out["p3"].shape[2], out["p3"].shape[3], self.device
                )
                bg_m4 = build_background_mask(
                    batch["boxes_sync"], img.size(0), out["p4"].shape[2], out["p4"].shape[3], self.device
                )

            # =====================================================================
            # Step 2 (Max): Worst-Case Background Global + Local Domain Boundary
            # Updates ONLY Module 2 (domain_disc) on detached background features
            # =====================================================================
            loss_disc_val = 0.0
            if (
                self.model.domain_disc is not None
                and self.opt_disc is not None
                and pseudo_env is not None
                and epoch > self.cfg.ei_warmup_epochs
            ):
                self.model.domain_disc.train()
                _set_requires_grad(self.model.domain_disc, True)
                glob_d, loc_d = self.model.domain_disc(
                    out["p3"], out["p4"], out["p5"], out["f3"], out["f4"], out["f5"],
                    grl_alpha=0.0,
                    detach_inputs=True,
                    bg_mask_p3=bg_m3,
                    bg_mask_p4=bg_m4,
                )
                loss_disc = self.model.domain_disc.compute_domain_loss(
                    glob_d,
                    loc_d,
                    pseudo_env,
                    conf_w=(vis_valid_mask.float() if vis_valid_mask is not None else None),
                    bg_mask_p4=bg_m4,
                )
                self.opt_disc.zero_grad(set_to_none=True)
                loss_disc.backward()
                torch.nn.utils.clip_grad_norm_(self.model.domain_disc.parameters(), self.cfg.grad_clip)
                self.opt_disc.step()
                loss_disc_val = float(loss_disc.detach().item())

            # =====================================================================
            # Step 3 (Min): Detection + Background Vision GRL Purification
            #               + Foreground 4D Radar Physical Anchoring (Anchor-InfoNCE)
            # =====================================================================
            l_det, per_sample_det, det_parts = compute_yolox_simota_loss(
                out["det_outs"],
                batch["boxes_gpu"],
                num_classes=self.model.core.num_classes,
                img_h=self.cfg.img_h,
                img_w=self.cfg.img_w,
                return_per_sample=True,
            )

            # EIIL worst-environment reweighting on detection loss (after warmup)
            if self.spec.dg_mode == "eiil" and self._eiil_sample_weights is not None:
                s_idx = batch["sample_idx"].numpy()
                sw = torch.from_numpy(self._eiil_sample_weights[s_idx]).to(self.device)
                l_det_opt = (per_sample_det * sw).mean()
            else:
                l_det_opt = l_det

            loss_total = l_det_opt

            # Module 2 (v2): Style-Invariant Cross-Domain Consistency Loss
            if loss_cons_t is not None and self.cfg.loss_w_cons > 0.0:
                loss_total = loss_total + self.cfg.loss_w_cons * loss_cons_t
                loss_cons_val = float(loss_cons_t.detach().item())

            # Module 2 Min-Step: Confidence-weighted Background Vision GRL Purification
            loss_adv_val = 0.0
            if (
                self.model.domain_disc is not None
                and pseudo_env is not None
                and grl_alpha > 0.0
            ):
                # Freeze discriminator weights & BN running stats during Min-step
                self.model.domain_disc.eval()
                _set_requires_grad(self.model.domain_disc, False)
                glob_a, loc_a = self.model.domain_disc(
                    out["p3"], out["p4"], out["p5"], out["f3"], out["f4"], out["f5"],
                    grl_alpha=grl_alpha,
                    detach_inputs=False,
                    bg_mask_p3=bg_m3,
                    bg_mask_p4=bg_m4,
                )
                l_adv = self.model.domain_disc.compute_domain_loss(
                    glob_a,
                    loc_a,
                    pseudo_env,
                    conf_w=(conf_w if self.spec.use_conf_weight else None),
                    bg_mask_p4=bg_m4,
                )
                loss_total = loss_total + self.cfg.loss_w_adv * l_adv
                loss_adv_val = float(l_adv.detach().item())

            # Module 3: Training-Only 3D Radar Teacher + Foreground Anchor-InfoNCE
            loss_pc_val = 0.0
            loss_anc_val = 0.0
            if self.model.radar_teacher is not None and self.model.anchor_loss_fn is not None:
                pc_logits, anc_emb_3d, anc_logits = self.model.radar_teacher(pc_gpu, pc_val)
                l_pc = self.model.radar_teacher.compute_teacher_loss(pc_logits, anc_logits, pc_lbl, pc_val)
                loss_total = loss_total + self.cfg.loss_w_pc * l_pc
                loss_pc_val = float(l_pc.detach().item())

                if anc_active:
                    fuse_vm = None if (self.cfg.anchor_on_blackout and self.spec.anchor_on_blackout) else vis_valid_mask
                    l_anc = self.model.anchor_loss_fn(
                        out["p3"],
                        out["f3"],
                        pc_gpu,
                        pc_val,
                        pc_lbl,
                        anc_emb_3d,
                        vis_valid_mask=vis_valid_mask,
                        fuse_valid_mask=fuse_vm,
                    )
                    loss_total = loss_total + self.cfg.loss_w_anc * l_anc
                    loss_anc_val = float(l_anc.detach().item())

            # External Baseline: Single-DGOD (Wu & Deng, CVPR 2022) Style-Perturbed Self-Distillation
            loss_sdgod_val = 0.0
            if self.spec.dg_mode == "single_dgod":
                with self._amp_ctx():
                    out_p = self.model(img, rmap, return_features=True, perturb_style=True)
                # Feature-level & prediction-level self-distillation from clean branch (detached teacher)
                l_feat_sd = sum(
                    F.mse_loss(out_p[k].float(), out[k].detach().float()) for k in ("n3", "n4", "n5")
                ) / 3.0
                l_det_p = compute_yolox_simota_loss(
                    out_p["det_outs"],
                    batch["boxes_gpu"],
                    num_classes=self.model.core.num_classes,
                    img_h=self.cfg.img_h,
                    img_w=self.cfg.img_w,
                    return_per_sample=False,
                )
                l_sd = l_feat_sd + 0.5 * l_det_p
                loss_total = loss_total + self.cfg.sdgod_distill_w * l_sd
                loss_sdgod_val = float(l_sd.detach().item())

            # External Baseline: DivAlign (Danish et al., CVPR 2024) Diversification + Multi-View Pred Alignment
            # Also supports orthogonal plug-and-play synergy (`radanchor_divalign`) preserving RadAnchor Modules 1-3
            if self.spec.dg_mode in ("divalign", "radanchor_divalign"):
                img_div = apply_divalign_diversification(img)
                with self._amp_ctx():
                    out_div = self.model(img_div, rmap, return_features=False, perturb_style=False)
                l_det_div = compute_yolox_simota_loss(
                    out_div["det_outs"],
                    batch["boxes_gpu"],
                    num_classes=self.model.core.num_classes,
                    img_h=self.cfg.img_h,
                    img_w=self.cfg.img_w,
                    return_per_sample=False,
                )
                if black_m is not None and bool((~black_m).any().item()):
                    vm = ~black_m
                    l_align = compute_divalign_pred_alignment(
                        [t[vm] for t in out["det_outs"]],
                        [t[vm] for t in out_div["det_outs"]],
                    )
                else:
                    l_align = compute_divalign_pred_alignment(out["det_outs"], out_div["det_outs"])
                # Replace base l_det_opt with 0.5*l_det_opt + 0.5*l_det_div + 0.25*l_align while preserving all auxiliary losses
                loss_total = loss_total - 0.5 * l_det_opt + 0.5 * l_det_div + 0.25 * l_align
                loss_sdgod_val = float(l_align.detach().item())

            self.opt_main.zero_grad(set_to_none=True)
            if self.scaler.is_enabled():
                self.scaler.scale(loss_total).backward()
                self.scaler.unscale_(self.opt_main)
                torch.nn.utils.clip_grad_norm_(self.model.main_parameters(), self.cfg.grad_clip)
                self.scaler.step(self.opt_main)
                self.scaler.update()
            else:
                loss_total.backward()
                torch.nn.utils.clip_grad_norm_(self.model.main_parameters(), self.cfg.grad_clip)
                self.opt_main.step()

            # Restore discriminator grad flag cleanly
            if self.model.domain_disc is not None:
                _set_requires_grad(self.model.domain_disc, True)
                self.model.domain_disc.train()

            meters["loss_total"] += float(loss_total.detach().item())
            meters["loss_det"] += det_parts["loss_det"]
            meters["loss_obj"] += det_parts["loss_obj"]
            meters["loss_reg"] += det_parts["loss_reg"]
            meters["loss_cls"] += det_parts["loss_cls"]
            meters["loss_ei"] += loss_ei_val
            meters["loss_disc"] += loss_disc_val
            meters["loss_adv"] += loss_adv_val
            meters["loss_cons"] += loss_cons_val
            meters["loss_pc"] += loss_pc_val
            meters["loss_anc"] += loss_anc_val
            meters["loss_sdgod"] += loss_sdgod_val
            steps += 1

        # Step cosine schedule after epoch 1 warmup
        if epoch == 1:
            for pg in self.opt_main.param_groups:
                pg["lr"] = self.cfg.lr
        else:
            self.sched_main.step()

        for k in meters:
            meters[k] = round(meters[k] / max(steps, 1), 4)
        usage = (usage_sum / max(steps, 1)).tolist()
        active_experts = int(sum(u > 0.02 for u in usage))
        return {
            **meters,
            "grl_alpha": round(grl_alpha, 4),
            "keep_k": keep_k_last,
            "active_experts": active_experts,
            "expert_usage": [round(u, 4) for u in usage],
            "lr": round(float(self.opt_main.param_groups[0]["lr"]), 6),
        }

    @torch.no_grad()
    def evaluate(
        self,
        loader: DataLoader,
        breakdown_conditions: bool = False,
        use_deploy_model: bool = False,
    ) -> dict[str, Any]:
        eval_net = self.model.export_deploy_model().to(self.device) if use_deploy_model else self.model.core
        eval_net.eval()

        acc_all = DetectionMetricAccumulator(num_classes=self.model.core.num_classes)
        cond_names = ["rainy", "overcast", "snowy", "dim_night", "on_bridge", "river"]
        acc_cond = {c: DetectionMetricAccumulator(num_classes=self.model.core.num_classes) for c in cond_names}

        for batch in loader:
            img, rmap, pc_gpu, pc_val, _ = prepare_batch_on_device(
                batch, self.device, img_h=self.cfg.img_h, img_w=self.cfg.img_w, augment=False
            )
            with self._amp_ctx():
                out = eval_net(img, rmap, return_features=False)

            preds = decode_detections(
                out["det_outs"],
                conf_thresh=self.cfg.conf_thresh,
                nms_iou=self.cfg.nms_iou,
                topk=100,
                img_h=self.cfg.img_h,
                img_w=self.cfg.img_w,
            )
            pc_np = pc_gpu.cpu().numpy()
            pcv_np = pc_val.cpu().numpy()
            acc_all.update(preds, batch["boxes_sync"], pc_np=pc_np, pc_valid_np=pcv_np)

            if breakdown_conditions:
                B = len(preds)
                for bi in range(B):
                    w = batch["weather"][bi].lower()
                    lg = batch["lighting"][bi].lower()
                    tm = batch["time"][bi].lower()
                    pos = batch["Position"][bi].lower()
                    ww = batch["waterway"][bi].lower()
                    tags = []
                    if w == "rainy":
                        tags.append("rainy")
                    if w == "overcast":
                        tags.append("overcast")
                    if w == "snowy":
                        tags.append("snowy")
                    if lg == "dim" or tm in ("night", "nightfall"):
                        tags.append("dim_night")
                    if pos == "on-bridge":
                        tags.append("on_bridge")
                    if ww == "river":
                        tags.append("river")
                    for tg in tags:
                        acc_cond[tg].update(
                            [preds[bi]],
                            [batch["boxes_sync"][bi]],
                            pc_np=pc_np[bi : bi + 1],
                            pc_valid_np=pcv_np[bi : bi + 1],
                        )

        res = acc_all.compute()
        if breakdown_conditions:
            res["conditions"] = {}
            for c in cond_names:
                if acc_cond[c].cls_gt_total.sum() > 0:
                    cm = acc_cond[c].compute()
                    res["conditions"][c] = {
                        "mAP50_95": cm["mAP50_95"],
                        "mAP50": cm["mAP50"],
                        "BSR50": cm["BSR50"],
                        "num_gt": cm["num_gt_total"],
                    }
        return res
