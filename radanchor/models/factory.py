"""Unified Model & Experiment Factory for RadAnchor V2.

Strictly separates:
  1. External Published/Classic Literature Baselines (`ALL_EXTERNAL_BASELINES`):
       - yolox_rgb         (Ge et al., CVPR 2021 — Pure RGB anchor-free detector)
       - crfnet_6ch        (Nobis et al., IEEE SDF 2019 — Camera-Radar fusion + BlackIn dropout)
       - saf_fcos_6ch      (Chang et al., IEEE T-MM 2020 — Radar-guided Spatial Attention Fusion)
       - achelous_3ch      (Guan et al., IEEE ITSC 2023 — Official 3-ch radar + fair PAFPN/head)
       - cross_attn_6ch    (CRN / TransCAR paradigm — Multi-head cross-attention fusion)
       - mixstyle_6ch      (Zhou et al., ICLR 2021 — Zero-overhead shallow style mixing DG)
       - swda_det_6ch      (Saito et al., CVPR 2019 — Global+Local adversarial alignment w/ static clustering)
       - eiil_6ch          (Creager et al., ICML 2021 — 2-stage loss-based env inference + worst-env reweight)
       - single_dgod_6ch   (Wu & Deng, CVPR 2022 — Style-perturbed feature/prediction cyclic self-distillation)
       - radanchor_ours    (Ours — Full RadAnchor with zero deployment overhead!)

  2. Internal Mechanism Ablations (`ALL_INTERNAL_ABLATIONS`):
       - base_early_concat_6ch    (A0: Zero-overhead deployment twin without Modules 1–3)
       - wo_radar_anchor          (A1: Modules 1 & 2 only, without 4D radar physical anchoring)
       - wo_grl                   (A2: Module 3 radar anchoring only, without GRL purification)
       - wo_online_routing_kmeans (A3: Offline epoch K-Means instead of online spherical prototype router)
       - wo_proto_div             (A4: Online router without orthogonal diversity & KL-balance regularization)
       - wo_conf_weight           (A5: Uniform w_i = 1 instead of cosine-margin confidence weighting)
       - wo_local_disc            (A6: Global discriminator only, without 1x1 local spatial discriminator)
       - wo_deconfound            (A7: Raw z_comp without Calib #2 bridge-height deconfounding)
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
import torch.nn as nn

from .detector_base import DeploymentDetectorCore
from .radanchor_modules import (
    OnlineEnvRouter,
    ProtoStyleExtrapolator,
    GlobalLocalDomainDiscriminator,
    RadarTeacher3D,
    AnchorInfoNCELoss,
)


ALL_EXTERNAL_BASELINES = [
    "yolox_rgb",
    "crfnet_6ch",
    "saf_fcos_6ch",
    "achelous_3ch",
    "cross_attn_6ch",
    "mixstyle_6ch",
    "swda_det_6ch",
    "eiil_6ch",
    "single_dgod_6ch",
    "divalign_6ch",
    "physaug_6ch",
    "radanchor_box_only",
    "radanchor_ours",
]

ALL_INTERNAL_ABLATIONS = [
    "base_early_concat_6ch",
    "wo_blackout",
    "wo_radar_anchor",
    "wo_protostyle",
    "wo_cons",
    "with_grl_replace",
    "wo_online_routing_kmeans",
    "wo_proto_div",
    "wo_conf_weight",
    "wo_deconfound",
    "wo_blackout_distill",
    "radanchor_ours",
]


@dataclass
class MethodSpec:
    name: str
    category: str                  # external_baseline | internal_ablation | ours
    fusion_type: str = "residual"  # residual | saf | cross_attn | vision_only
    radar_in_ch: int = 6
    deconfound_height: bool = True
    use_mixstyle: bool = False
    blackin_prob: float = 0.0
    # Training-only auxiliary algorithms
    dg_mode: str = "none"          # none | radanchor | swda | eiil | single_dgod | divalign | physaug
    use_env_router: bool = False
    use_proto_div: bool = True
    use_protostyle: bool = False
    use_cons: bool = True
    use_blackout: bool = False
    anchor_on_blackout: bool = True
    use_grl: bool = False
    use_local_disc: bool = True
    use_bg_decouple: bool = True
    use_conf_weight: bool = True
    use_radar_anchor: bool = False
    use_box_pseudo_pc: bool = False
    use_static_kmeans: bool = False
    num_domains: int = 5


class RadAnchorDetector(nn.Module):
    """Full Training Wrapper containing Module 0 (`core`) + optional training-only Modules 1/2/3.

    Calling `export_deploy_model()` physically strips Modules 1, 2, 3 and returns a standalone
    `DeploymentDetectorCore` with 0 extra parameters, 0 extra FLOPs, and 0 extra latency!
    """

    def __init__(
        self,
        spec: MethodSpec,
        backbone_name: str = "MNv3",
        pretrained: bool = True,
        num_classes: int = 7,
    ):
        super().__init__()
        self.spec = spec
        self.core = DeploymentDetectorCore(
            backbone_name=backbone_name,
            pretrained=pretrained,
            num_classes=num_classes,
            fusion_type=spec.fusion_type,
            radar_in_ch=spec.radar_in_ch,
            use_mixstyle=spec.use_mixstyle,
            blackin_prob=spec.blackin_prob,
        )
        w = self.core.vision_widths  # [c2, c3, c4, c5]

        # Module 1: Fixed-K Online Spherical Prototype Environment Router (Training-Only)
        if spec.use_env_router:
            style_dim = 2 * (w[0] + w[1])
            self.env_router: OnlineEnvRouter | None = OnlineEnvRouter(
                style_dim=style_dim,
                env_dim=64,
                num_domains=spec.num_domains,
                enable_proto_div=spec.use_proto_div,
            )
        else:
            self.env_router = None

        # Module 2 (v2): Latent-Environment-Guided Cross-Domain Style Extrapolation (zero params, training-only)
        if spec.use_protostyle and spec.num_domains >= 2:
            self.proto_style: ProtoStyleExtrapolator | None = ProtoStyleExtrapolator(
                apply_prob=0.60, alpha_min=-0.25, alpha_max=1.35
            )
        else:
            self.proto_style = None

        # Legacy/Baseline Module 2 (GRL Discriminator for SWDA-Det & GRL ablations; disabled when K=1)
        if spec.use_grl and spec.num_domains >= 2:
            self.domain_disc: GlobalLocalDomainDiscriminator | None = GlobalLocalDomainDiscriminator(
                vision_widths=w,
                num_domains=spec.num_domains,
                use_local=spec.use_local_disc,
                bg_only=spec.use_bg_decouple,
            )
        else:
            self.domain_disc = None

        # Module 3: 3D kNN-EdgeConv Radar Teacher + Anchor-InfoNCE (Training-Only)
        if spec.use_radar_anchor:
            self.radar_teacher: RadarTeacher3D | None = RadarTeacher3D(
                in_dim=6, num_pc_classes=8, k_nn=8, anchor_dim=64
            )
            self.anchor_loss_fn: AnchorInfoNCELoss | None = AnchorInfoNCELoss(
                p3_ch=w[1], anchor_dim=64, temperature=0.10
            )
        else:
            self.radar_teacher = None
            self.anchor_loss_fn = None

    def forward(
        self,
        img: torch.Tensor,
        rmap: torch.Tensor | None = None,
        return_features: bool = False,
        perturb_style: bool = False,
    ) -> dict[str, torch.Tensor | list[torch.Tensor]]:
        return self.core(img, rmap, return_features=return_features, perturb_style=perturb_style)

    def export_deploy_model(self) -> DeploymentDetectorCore:
        """Physically strip ALL training-only modules (1, 2, 3) and return pure inference detector."""
        deploy = copy.deepcopy(self.core)
        deploy.eval()
        return deploy

    def main_parameters(self):
        """Parameters updated in Step 3 (core detector + training-only 3D teacher & anchor projections)."""
        params = list(self.core.parameters())
        if self.radar_teacher is not None:
            params += list(self.radar_teacher.parameters())
        if self.anchor_loss_fn is not None:
            params += list(self.anchor_loss_fn.parameters())
        return params


def get_method_spec(model_name: str, num_domains: int = 5) -> MethodSpec:
    name = model_name.lower()
    K = max(1, int(num_domains))
    # --- External Literature Baselines ---
    if name == "yolox_rgb":
        return MethodSpec(name=name, category="external_baseline", fusion_type="vision_only", radar_in_ch=0)
    if name == "crfnet_6ch":
        return MethodSpec(name=name, category="external_baseline", fusion_type="residual", radar_in_ch=6, blackin_prob=0.20)
    if name == "saf_fcos_6ch":
        return MethodSpec(name=name, category="external_baseline", fusion_type="saf", radar_in_ch=6)
    if name == "achelous_3ch":
        return MethodSpec(name=name, category="external_baseline", fusion_type="residual", radar_in_ch=3)
    if name == "cross_attn_6ch":
        return MethodSpec(name=name, category="external_baseline", fusion_type="cross_attn", radar_in_ch=6)
    if name == "mixstyle_6ch":
        return MethodSpec(name=name, category="external_baseline", fusion_type="residual", radar_in_ch=6, use_mixstyle=True)
    if name == "swda_det_6ch":
        return MethodSpec(
            name=name,
            category="external_baseline",
            fusion_type="residual",
            radar_in_ch=6,
            dg_mode="swda",
            use_grl=(K >= 2),
            use_local_disc=True,
            use_bg_decouple=False,
            use_conf_weight=False,
            use_static_kmeans=True,
            num_domains=K,
        )
    if name == "eiil_6ch":
        return MethodSpec(
            name=name,
            category="external_baseline",
            fusion_type="residual",
            radar_in_ch=6,
            dg_mode="eiil",
            num_domains=2,
        )
    if name == "single_dgod_6ch":
        return MethodSpec(
            name=name,
            category="external_baseline",
            fusion_type="residual",
            radar_in_ch=6,
            dg_mode="single_dgod",
        )
    if name == "divalign_6ch":
        return MethodSpec(
            name=name,
            category="external_baseline",
            fusion_type="residual",
            radar_in_ch=6,
            dg_mode="divalign",
        )
    if name == "physaug_6ch":
        return MethodSpec(
            name=name,
            category="external_baseline",
            fusion_type="residual",
            radar_in_ch=6,
            dg_mode="physaug",
        )

    # --- Internal Ablations (anchored around final RadAnchor: K=5 + Tri-Regime ProtoStyle/Cons/Blackout + GN Anchor) ---
    if name == "base_early_concat_6ch":
        return MethodSpec(name=name, category="internal_ablation", fusion_type="residual", radar_in_ch=6)
    if name == "wo_blackout":
        return MethodSpec(
            name=name,
            category="internal_ablation",
            fusion_type="residual",
            radar_in_ch=6,
            dg_mode="radanchor",
            use_env_router=True,
            use_proto_div=True,
            use_protostyle=(K >= 2),
            use_cons=True,
            use_blackout=False,
            use_grl=False,
            use_conf_weight=True,
            use_radar_anchor=True,
            num_domains=K,
        )
    if name == "wo_radar_anchor":
        return MethodSpec(
            name=name,
            category="internal_ablation",
            fusion_type="residual",
            radar_in_ch=6,
            dg_mode="radanchor",
            use_env_router=True,
            use_proto_div=True,
            use_protostyle=(K >= 2),
            use_cons=True,
            use_blackout=True,
            use_grl=False,
            use_conf_weight=True,
            use_radar_anchor=False,
            num_domains=K,
        )
    if name in ("wo_grl", "wo_protostyle"):
        return MethodSpec(
            name=name,
            category="internal_ablation",
            fusion_type="residual",
            radar_in_ch=6,
            dg_mode="radanchor",
            use_env_router=False,
            use_protostyle=False,
            use_cons=False,
            use_blackout=True,
            use_grl=False,
            use_radar_anchor=True,
            num_domains=1,
        )
    if name == "wo_cons":
        return MethodSpec(
            name=name,
            category="internal_ablation",
            fusion_type="residual",
            radar_in_ch=6,
            dg_mode="radanchor",
            use_env_router=True,
            use_proto_div=True,
            use_protostyle=(K >= 2),
            use_cons=False,
            use_blackout=True,
            use_grl=False,
            use_conf_weight=True,
            use_radar_anchor=True,
            num_domains=K,
        )
    if name in ("wo_bg_decouple", "with_grl_replace"):
        return MethodSpec(
            name=name,
            category="internal_ablation",
            fusion_type="residual",
            radar_in_ch=6,
            dg_mode="radanchor",
            use_env_router=True,
            use_proto_div=True,
            use_protostyle=False,
            use_cons=False,
            use_blackout=True,
            use_grl=(K >= 2),
            use_local_disc=True,
            use_bg_decouple=(name == "with_grl_replace"),
            use_conf_weight=True,
            use_radar_anchor=True,
            num_domains=K,
        )
    if name == "wo_online_routing_kmeans":
        return MethodSpec(
            name=name,
            category="internal_ablation",
            fusion_type="residual",
            radar_in_ch=6,
            dg_mode="radanchor",
            use_env_router=False,
            use_protostyle=(K >= 2),
            use_cons=True,
            use_blackout=True,
            use_grl=False,
            use_conf_weight=False,
            use_radar_anchor=True,
            use_static_kmeans=True,
            num_domains=K,
        )
    if name == "wo_proto_div":
        return MethodSpec(
            name=name,
            category="internal_ablation",
            fusion_type="residual",
            radar_in_ch=6,
            dg_mode="radanchor",
            use_env_router=True,
            use_proto_div=False,
            use_protostyle=(K >= 2),
            use_cons=True,
            use_blackout=True,
            use_grl=False,
            use_conf_weight=True,
            use_radar_anchor=True,
            num_domains=K,
        )
    if name == "wo_conf_weight":
        return MethodSpec(
            name=name,
            category="internal_ablation",
            fusion_type="residual",
            radar_in_ch=6,
            dg_mode="radanchor",
            use_env_router=True,
            use_proto_div=True,
            use_protostyle=(K >= 2),
            use_cons=True,
            use_blackout=True,
            use_grl=False,
            use_conf_weight=False,
            use_radar_anchor=True,
            num_domains=K,
        )
    if name == "wo_local_disc":
        return MethodSpec(
            name=name,
            category="internal_ablation",
            fusion_type="residual",
            radar_in_ch=6,
            dg_mode="radanchor",
            use_env_router=True,
            use_proto_div=True,
            use_protostyle=False,
            use_grl=(K >= 2),
            use_local_disc=False,
            use_conf_weight=True,
            use_radar_anchor=True,
            num_domains=K,
        )
    if name == "wo_deconfound":
        return MethodSpec(
            name=name,
            category="internal_ablation",
            fusion_type="residual",
            radar_in_ch=6,
            deconfound_height=False,
            dg_mode="radanchor",
            use_env_router=True,
            use_proto_div=True,
            use_protostyle=(K >= 2),
            use_cons=True,
            use_blackout=True,
            use_grl=False,
            use_conf_weight=True,
            use_radar_anchor=True,
            num_domains=K,
        )
    if name == "wo_blackout_distill":
        return MethodSpec(
            name=name,
            category="internal_ablation",
            fusion_type="residual",
            radar_in_ch=6,
            deconfound_height=True,
            dg_mode="radanchor",
            use_env_router=True,
            use_proto_div=True,
            use_protostyle=(K >= 2),
            use_cons=True,
            use_blackout=True,
            anchor_on_blackout=False,
            use_grl=False,
            use_conf_weight=True,
            use_radar_anchor=True,
            num_domains=K,
        )

    # --- Box-Only RadAnchor (Zero Manual 3D Point Labels y_pc: Pseudo Labels from 2D GT Boxes + Height) ---
    if name == "radanchor_box_only":
        return MethodSpec(
            name=name,
            category="ours",
            fusion_type="residual",
            radar_in_ch=6,
            deconfound_height=True,
            dg_mode="radanchor",
            use_env_router=True,
            use_proto_div=True,
            use_protostyle=(K >= 2),
            use_cons=True,
            use_blackout=True,
            anchor_on_blackout=True,
            use_grl=False,
            use_conf_weight=True,
            use_radar_anchor=True,
            use_box_pseudo_pc=True,
            num_domains=K,
        )

    if name == "radanchor_box_divalign":
        return MethodSpec(
            name=name,
            category="ours",
            fusion_type="residual",
            radar_in_ch=6,
            deconfound_height=True,
            dg_mode="radanchor_divalign",
            use_env_router=True,
            use_proto_div=True,
            use_protostyle=(K >= 2),
            use_cons=True,
            use_blackout=True,
            anchor_on_blackout=True,
            use_grl=False,
            use_conf_weight=True,
            use_radar_anchor=True,
            use_box_pseudo_pc=True,
            num_domains=K,
        )

    # --- Full RadAnchor (Ours): K=5 Online Spherical Prototypes + Tri-Regime ProtoStyle/Cons/Blackout + GN 4D Radar Anchor ---
    if name == "radanchor_ours":
        return MethodSpec(
            name=name,
            category="ours",
            fusion_type="residual",
            radar_in_ch=6,
            deconfound_height=True,
            dg_mode="radanchor",
            use_env_router=True,
            use_proto_div=True,
            use_protostyle=(K >= 2),
            use_cons=True,
            use_blackout=True,
            anchor_on_blackout=True,
            use_grl=False,
            use_conf_weight=True,
            use_radar_anchor=True,
            num_domains=K,
        )

    raise ValueError(f"Unknown model name: {model_name}")


def build_model_by_name(
    model_name: str,
    backbone_name: str = "MNv3",
    pretrained: bool = True,
    num_classes: int = 7,
    num_domains: int = 5,
) -> RadAnchorDetector:
    spec = get_method_spec(model_name, num_domains=num_domains)
    return RadAnchorDetector(spec=spec, backbone_name=backbone_name, pretrained=pretrained, num_classes=num_classes)
