"""Native Off-the-Shelf SOTA Detector Benchmark on WaterScenes Protocol P2 (Fair-to-Adverse OOD).

Evaluates genuine official native architectures on the EXACT SAME P2 split (26,958 sunny train,
7,686 sunny val, 3,820 sunny test_id, 15,656 unseen adverse test_ood) and EXACT SAME COCO 101-pt
mAP + BSR50/NonBSR50/AP_S50/per-weather evaluator (`DetectionMetricAccumulator`):
  1. native_achelous_s2  : Official Achelous3T-S2 (Guan et al., IEEE ITSC 2023; MobileViT + GDF + RCNet + DecoupleHead, 3-ch radar)
  2. native_yolo11s_rgb  : Official Ultralytics YOLOv11-s (2024/2025, COCO pretrained, RGB-only)
  3. native_yolo11s_6ch  : Official Ultralytics YOLOv11-s + 6-Ch Deconfounded Radar (9-ch early stem, COCO pretrained)
  4. native_fcos_r50     : Official torchvision FCOS-ResNet50-FPN (Tian et al., ICCV 2019, COCO pretrained, RGB-only)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torchvision
from torchvision.ops import batched_nms

from .data_pipeline import build_dataloaders, prepare_batch_on_device
from .losses_and_metrics import (
    DetectionMetricAccumulator,
    compute_yolox_simota_loss,
    decode_detections,
)
from .models.radanchor_modules import (
    AnchorInfoNCELoss,
    OnlineEnvRouter,
    ProtoStyleExtrapolator,
    RadarTeacher3D,
)
from .models.sdgod_2024_baselines import build_box_pseudo_pc_labels


def _yolo11_forward_p2(model: nn.Module, x_in: torch.Tensor) -> torch.Tensor:
    """Run official YOLOv11-s layers 0..2 -> stride-4 P2 [B, 128, 96, 160]."""
    x = model.model[0](x_in)
    x = model.model[1](x)
    return model.model[2](x)


def _yolo11_forward_stage3(model: nn.Module, p2: torch.Tensor) -> torch.Tensor:
    """Run official YOLOv11-s layers 3..4 -> stride-8 P3 [B, 256, 48, 80]."""
    x = model.model[3](p2)
    return model.model[4](x)


def _yolo11_forward_late_from_p3(model: nn.Module, p3: torch.Tensor):
    """Run official YOLOv11-s layers 5..23 from stride-8 P3 (layer 4 is earliest saved skip)."""
    y: list[torch.Tensor | None] = [None, None, None, None, p3]
    x = p3
    for m in model.model[5:]:
        if m.f != -1:
            x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
        x = m(x)
        y.append(x if m.i in model.save else None)
    return x


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_params_m(m: nn.Module) -> float:
    return round(sum(p.numel() for p in m.parameters()) / 1e6, 3)


def _decode_yolo11_outputs(
    pred_tensor: torch.Tensor,
    img_h: int = 384,
    img_w: int = 640,
    conf_thresh: float = 0.05,
    nms_iou: float = 0.50,
    max_det: int = 100,
) -> list[np.ndarray]:
    """Decode Ultralytics YOLOv11 eval output [B, 4+C, A] into list of [N, 6] (x1,y1,x2,y2,score,cls) normalized."""
    # pred_tensor: [B, 4+C, A], coords in pixel cx, cy, w, h
    B = pred_tensor.shape[0]
    preds = pred_tensor.float().permute(0, 2, 1)  # [B, A, 4+C]
    results: list[np.ndarray] = []
    for b in range(B):
        p = preds[b]
        cls_scores = p[:, 4:]
        scores, cls_ids = cls_scores.max(dim=-1)
        keep = scores >= conf_thresh
        if not bool(keep.any().item()):
            results.append(np.zeros((0, 6), dtype=np.float32))
            continue
        p_k = p[keep]
        s_k = scores[keep]
        c_k = cls_ids[keep]
        cx, cy, bw, bh = p_k[:, 0], p_k[:, 1], p_k[:, 2], p_k[:, 3]
        x1 = ((cx - 0.5 * bw) / img_w).clamp(0.0, 1.0)
        y1 = ((cy - 0.5 * bh) / img_h).clamp(0.0, 1.0)
        x2 = ((cx + 0.5 * bw) / img_w).clamp(0.0, 1.0)
        y2 = ((cy + 0.5 * bh) / img_h).clamp(0.0, 1.0)
        boxes_xyxy = torch.stack([x1, y1, x2, y2], dim=-1)
        keep_idx = batched_nms(boxes_xyxy, s_k, c_k, nms_iou)[:max_det]
        out = torch.cat(
            [boxes_xyxy[keep_idx], s_k[keep_idx].unsqueeze(1), c_k[keep_idx].float().unsqueeze(1)],
            dim=1,
        )
        results.append(out.detach().cpu().numpy().astype(np.float32))
    return results


def _build_native_achelous_s2(achelous_repo: Path, num_classes: int = 7) -> nn.Module:
    import timm.layers

    sys.modules["timm.models.layers.helpers"] = timm.layers.helpers
    for modname in ("thop", "torchinfo"):
        if modname not in sys.modules:
            stub = types.ModuleType(modname)
            stub.profile = lambda *a, **k: (0, 0)
            stub.clever_format = lambda *a, **k: ("0", "0")
            stub.summary = lambda *a, **k: ""
            sys.modules[modname] = stub
    if str(achelous_repo) not in sys.path:
        sys.path.insert(0, str(achelous_repo))
    from nets.Achelous import Achelous3T

    net = Achelous3T(
        num_det=num_classes,
        num_seg=9,
        phi="S2",
        image_channels=3,
        radar_channels=3,
        resolution=384,
        backbone="mv",
        neck="gdf",
        nano_head=True,
        spp=True,
    )
    # Initialize YOLOX/Achelous detection head priors (p0 = 0.01) for stable SimOTA convergence
    prior_b = -math.log((1.0 - 0.01) / 0.01)
    for conv in list(net.det_head.obj_preds) + list(net.det_head.cls_preds):
        if conv.bias is not None:
            nn.init.constant_(conv.bias, prior_b)
    return net


def _build_native_yolo11s(pretrained_pt: Path, in_ch: int = 3, num_classes: int = 7) -> nn.Module:
    from ultralytics import YOLO
    from ultralytics.nn.tasks import DetectionModel

    y_pre = YOLO(str(pretrained_pt))
    sd_pre = y_pre.model.state_dict()
    dm = DetectionModel("yolo11s.yaml", ch=in_ch, nc=num_classes, verbose=False)
    sd_cur = dm.state_dict()
    loaded = {k: v for k, v in sd_pre.items() if k in sd_cur and v.shape == sd_cur[k].shape}
    dm.load_state_dict(loaded, strict=False)
    if in_ch > 3 and "model.0.conv.weight" in sd_pre:
        with torch.no_grad():
            w0 = dm.model[0].conv.weight
            w0.zero_()
            w0[:, :3] = sd_pre["model.0.conv.weight"]
    dm.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
    return dm


def _build_native_fcos_r50(num_classes: int = 7) -> nn.Module:
    # torchvision FCOS reserves class 0 for background -> num_classes + 1 = 8
    from torchvision.models.detection import fcos_resnet50_fpn, FCOS_ResNet50_FPN_Weights
    from torchvision.models.detection.fcos import FCOSHead

    model = fcos_resnet50_fpn(
        weights=FCOS_ResNet50_FPN_Weights.DEFAULT,
        min_size=384,
        max_size=640,
        box_score_thresh=0.05,
        box_nms_thresh=0.50,
        box_detections_per_img=100,
    )
    in_ch = model.backbone.out_channels
    num_anchors = model.head.classification_head.num_anchors
    model.head = FCOSHead(in_ch, num_anchors, num_classes + 1)
    return model


@torch.no_grad()
def evaluate_native(
    model_name: str,
    model: nn.Module,
    loader,
    device: torch.device,
    img_h: int = 384,
    img_w: int = 640,
    breakdown_conditions: bool = False,
) -> dict:
    model.eval()
    acc_all = DetectionMetricAccumulator(num_classes=7)
    cond_accs = (
        {
            "rainy": DetectionMetricAccumulator(num_classes=7),
            "overcast": DetectionMetricAccumulator(num_classes=7),
            "snowy": DetectionMetricAccumulator(num_classes=7),
            "dim_night": DetectionMetricAccumulator(num_classes=7),
        }
        if breakdown_conditions
        else {}
    )

    amp_dtype = (
        torch.bfloat16
        if (device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported())
        else torch.float16
    )

    for batch in loader:
        img, rmap, pc_gpu, pc_val, _ = prepare_batch_on_device(
            batch, device, img_h=img_h, img_w=img_w, augment=False
        )
        gt_boxes = batch["boxes_sync"]
        pc_np = pc_gpu.detach().cpu().numpy()
        pc_val_np = pc_val.detach().cpu().numpy()

        if model_name == "native_achelous_s2":
            # Official Achelous 3-ch radar: [range, velocity, power] -> rmap[:, :3]
            r3 = rmap[:, :3]
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                det_outs, _, _ = model(img, r3)
            preds_list = decode_detections(det_outs, img_h=img_h, img_w=img_w, conf_thresh=0.05, nms_iou=0.50)
        elif model_name in ("native_yolo11s_rgb", "native_yolo11s_6ch", "native_yolo11s_6ch_radanchor_box"):
            x_in = img if model_name == "native_yolo11s_rgb" else torch.cat([img, rmap], dim=1)
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                ev_out = model(x_in)
            pred_t = ev_out[0] if isinstance(ev_out, (tuple, list)) else ev_out
            preds_list = _decode_yolo11_outputs(pred_t, img_h=img_h, img_w=img_w, conf_thresh=0.05, nms_iou=0.50)
        elif model_name == "native_fcos_r50":
            imgs_list = [img[i] for i in range(img.size(0))]
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                outs = model(imgs_list)
            preds_list = []
            for o in outs:
                bxs = o["boxes"].detach().float()
                scs = o["scores"].detach().float()
                lbs = o["labels"].detach().long() - 1  # shift 1..7 -> 0..6
                valid = (lbs >= 0) & (lbs < 7) & (scs >= 0.05)
                if not bool(valid.any().item()):
                    preds_list.append(np.zeros((0, 6), dtype=np.float32))
                else:
                    bx = bxs[valid]
                    arr = torch.stack(
                        [
                            (bx[:, 0] / img_w).clamp(0, 1),
                            (bx[:, 1] / img_h).clamp(0, 1),
                            (bx[:, 2] / img_w).clamp(0, 1),
                            (bx[:, 3] / img_h).clamp(0, 1),
                            scs[valid],
                            lbs[valid].float(),
                        ],
                        dim=1,
                    )
                    preds_list.append(arr.cpu().numpy().astype(np.float32))
        else:
            raise ValueError(model_name)

        acc_all.update(preds_list, gt_boxes, pc_np=pc_np, pc_valid_np=pc_val_np)

        if breakdown_conditions:
            for bi in range(len(preds_list)):
                w_str = str(batch["weather"][bi]).lower()
                l_str = str(batch["lighting"][bi]).lower()
                t_str = str(batch["time"][bi]).lower()
                p_sub = [preds_list[bi]]
                g_sub = [gt_boxes[bi]]
                pc_s = pc_np[bi : bi + 1]
                pv_s = pc_val_np[bi : bi + 1]
                if w_str in cond_accs:
                    cond_accs[w_str].update(p_sub, g_sub, pc_np=pc_s, pc_valid_np=pv_s)
                if l_str == "dim" or t_str in ("nightfall", "night"):
                    cond_accs["dim_night"].update(p_sub, g_sub, pc_np=pc_s, pc_valid_np=pv_s)

    res = acc_all.compute()
    if breakdown_conditions:
        res["conditions"] = {k: v.compute() for k, v in cond_accs.items()}
    return res


@torch.no_grad()
def measure_native_bs1_fps(model_name: str, model: nn.Module, device: torch.device, warmup: int = 30, iters: int = 120) -> tuple[float, float]:
    model.eval()
    img = torch.randn((1, 3, 384, 640), device=device)
    rmap = torch.randn((1, 6, 384, 640), device=device)

    def _step():
        if model_name == "native_achelous_s2":
            model(img, rmap[:, :3])
        elif model_name == "native_yolo11s_rgb":
            model(img)
        elif model_name in ("native_yolo11s_6ch", "native_yolo11s_6ch_radanchor_box"):
            model(torch.cat([img, rmap], dim=1))
        elif model_name == "native_fcos_r50":
            model([img[0]])

    for _ in range(warmup):
        _step()
    torch.cuda.synchronize(device)
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        _step()
    e.record()
    torch.cuda.synchronize(device)
    ms = float(s.elapsed_time(e)) / iters
    return round(ms, 2), round(1000.0 / ms, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Native Official SOTA Benchmark on WaterScenes P2")
    parser.add_argument("--model", type=str, required=True,
                        choices=[
                            "native_achelous_s2",
                            "native_yolo11s_rgb",
                            "native_yolo11s_6ch",
                            "native_yolo11s_6ch_radanchor_box",
                            "native_fcos_r50",
                        ])
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--splits_dir", type=str, default=None)
    parser.add_argument("--achelous_repo", type=str, default="./third_party/Achelous")
    parser.add_argument("--yolo11_pt", type=str, default="./weights/yolo11s.pt")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--num_workers", type=int, default=6)
    parser.add_argument("--eval_every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", type=str, required=True)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_tag = f"P2_sunny_to_adverse_ood__{args.model}__Native__seed{args.seed}"

    bs = args.batch_size
    if args.model == "native_fcos_r50" and bs > 16:
        bs = 16  # ResNet-50 FPN native FCOS fits cleanly at BS=16 on V100

    loaders = build_dataloaders(
        data_root=args.data_root,
        protocol="P2_sunny_to_adverse_ood",
        splits_dir=args.splits_dir,
        img_h=384,
        img_w=640,
        batch_size=bs,
        num_workers=args.num_workers,
        deconfound_height=True,
    )

    if args.model == "native_achelous_s2":
        model = _build_native_achelous_s2(Path(args.achelous_repo), num_classes=7).to(device)
        lr = args.lr if args.lr is not None else 8.0e-4
    elif args.model == "native_yolo11s_rgb":
        model = _build_native_yolo11s(Path(args.yolo11_pt), in_ch=3, num_classes=7).to(device)
        lr = args.lr if args.lr is not None else 1.0e-3
    elif args.model in ("native_yolo11s_6ch", "native_yolo11s_6ch_radanchor_box"):
        model = _build_native_yolo11s(Path(args.yolo11_pt), in_ch=9, num_classes=7).to(device)
        lr = args.lr if args.lr is not None else 1.0e-3
    elif args.model == "native_fcos_r50":
        model = _build_native_fcos_r50(num_classes=7).to(device)
        lr = args.lr if args.lr is not None else 2.0e-4
    else:
        raise ValueError(args.model)

    amp_dtype = (
        torch.bfloat16
        if (device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported())
        else torch.float16
    )
    use_scaler = (device.type == "cuda" and amp_dtype == torch.float16)

    params_m = count_params_m(model)
    is_yolo_ra = (args.model == "native_yolo11s_6ch_radanchor_box")

    env_router: OnlineEnvRouter | None = None
    proto_style: ProtoStyleExtrapolator | None = None
    radar_teacher: RadarTeacher3D | None = None
    anchor_loss: AnchorInfoNCELoss | None = None
    opt_ei: torch.optim.Optimizer | None = None
    train_params_m = params_m

    if is_yolo_ra:
        # Plug-and-play training-only Modules 1-3 attached to YOLOv11-s P2 (128ch) & P3 (256ch)
        env_router = OnlineEnvRouter(style_dim=2 * (128 + 256), env_dim=64, num_domains=5).to(device)
        proto_style = ProtoStyleExtrapolator(apply_prob=0.55, alpha_min=-0.25, alpha_max=1.35).to(device)
        radar_teacher = RadarTeacher3D(in_dim=6, num_pc_classes=8, k_nn=8, anchor_dim=64).to(device)
        anchor_loss = AnchorInfoNCELoss(p3_ch=256, anchor_dim=64, temperature=0.10).to(device)
        opt_ei = torch.optim.AdamW(env_router.parameters(), lr=lr, weight_decay=1e-4)
        main_params = list(model.parameters()) + list(radar_teacher.parameters()) + list(anchor_loss.parameters())
        train_params_m = round(params_m + count_params_m(env_router) + count_params_m(radar_teacher) + count_params_m(anchor_loss), 3)
    else:
        main_params = list(model.parameters())

    opt = torch.optim.AdamW(main_params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1), eta_min=lr * 0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    yolo_loss_fn = None
    if args.model in ("native_yolo11s_rgb", "native_yolo11s_6ch", "native_yolo11s_6ch_radanchor_box"):
        from ultralytics.utils.loss import v8DetectionLoss
        yolo_loss_fn = v8DetectionLoss(model)

    print(
        f"[START NATIVE] {run_tag} | device={device} amp={str(amp_dtype).split('.')[-1]} | "
        f"train={train_params_m:.3f}M deploy={params_m:.3f}M | bs={bs} | lr={lr}",
        flush=True,
    )
    best_val = -1.0
    best_val50 = -1.0
    best_ep = 0
    best_state = None
    traces = []
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.time()
        model.train()
        if is_yolo_ra:
            assert env_router is not None and radar_teacher is not None and anchor_loss is not None
            env_router.train()
            radar_teacher.train()
            anchor_loss.train()
        if epoch == 1:
            for pg in opt.param_groups:
                pg["lr"] = lr * 0.25

        loss_sum = 0.0
        steps = 0
        for batch in loaders["train"]:
            img, rmap, pc_gpu, pc_val, _ = prepare_batch_on_device(batch, device, img_h=384, img_w=640, augment=True)
            boxes_gpu = batch["boxes_gpu"]

            opt.zero_grad(set_to_none=True)
            if args.model == "native_achelous_s2":
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    det_outs, _, _ = model(img, rmap[:, :3])
                    loss, _, _ = compute_yolox_simota_loss(
                        det_outs, boxes_gpu, num_classes=7, img_h=384, img_w=640, return_per_sample=True
                    )
            elif args.model in ("native_yolo11s_rgb", "native_yolo11s_6ch"):
                x_in = img if args.model == "native_yolo11s_rgb" else torch.cat([img, rmap], dim=1)
                b_idx_l, cls_l, box_l = [], [], []
                for bi, bx in enumerate(boxes_gpu):
                    if bx.numel() > 0:
                        b_idx_l.append(torch.full((bx.size(0),), float(bi), device=device))
                        cls_l.append(bx[:, 0:1].float())
                        box_l.append(bx[:, 1:5].float().clamp(0.0, 1.0))
                if b_idx_l:
                    y_batch = {
                        "batch_idx": torch.cat(b_idx_l, dim=0),
                        "cls": torch.cat(cls_l, dim=0),
                        "bboxes": torch.cat(box_l, dim=0),
                        "img": x_in,
                    }
                else:
                    y_batch = {
                        "batch_idx": torch.zeros((0,), device=device),
                        "cls": torch.zeros((0, 1), device=device),
                        "bboxes": torch.zeros((0, 4), device=device),
                        "img": x_in,
                    }
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    preds = model(x_in)
                    loss_vec, _ = yolo_loss_fn(preds, y_batch)
                    loss = loss_vec.sum() / max(img.size(0), 1)
            elif is_yolo_ra:
                assert env_router is not None and proto_style is not None and radar_teacher is not None and anchor_loss is not None and opt_ei is not None
                B_cur = img.size(0)
                p_blk = 0.15
                black_m = torch.rand(B_cur, device=device) < p_blk
                min_clean = max(2, 5)
                if int((~black_m).sum().item()) < min_clean:
                    keep_ids = torch.randperm(B_cur, device=device)[: min(min_clean, B_cur)]
                    black_m[keep_ids] = False
                clean_m = ~black_m
                clean_idx = clean_m.nonzero(as_tuple=False).squeeze(1)

                # Zero ONLY RGB channels on blacked-out frames, keeping 6-ch radar intact
                img_in = torch.where(black_m.view(B_cur, 1, 1, 1), torch.zeros_like(img), img)
                x_in = torch.cat([img_in, rmap], dim=1)

                b_idx_l, cls_l, box_l = [], [], []
                for bi, bx in enumerate(boxes_gpu):
                    if bx.numel() > 0:
                        b_idx_l.append(torch.full((bx.size(0),), float(bi), device=device))
                        cls_l.append(bx[:, 0:1].float())
                        box_l.append(bx[:, 1:5].float().clamp(0.0, 1.0))
                if b_idx_l:
                    y_batch = {
                        "batch_idx": torch.cat(b_idx_l, dim=0),
                        "cls": torch.cat(cls_l, dim=0),
                        "bboxes": torch.cat(box_l, dim=0),
                        "img": x_in,
                    }
                else:
                    y_batch = {
                        "batch_idx": torch.zeros((0,), device=device),
                        "cls": torch.zeros((0, 1), device=device),
                        "bboxes": torch.zeros((0, 4), device=device),
                        "img": x_in,
                    }

                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    p2_clean = _yolo11_forward_p2(model, x_in)
                    p3_clean = _yolo11_forward_stage3(model, p2_clean)

                # [Step 1: Module 1 decoupled update on detached illuminated (P2, P3)]
                ei_out = env_router.forward_and_loss(
                    p2_clean[clean_idx],
                    p3_clean[clean_idx],
                    epoch=epoch,
                    total_epochs=args.epochs,
                    update_ema=True,
                    disable_conf_weight=False,
                )
                opt_ei.zero_grad(set_to_none=True)
                ei_out["loss_ei"].backward()
                torch.nn.utils.clip_grad_norm_(env_router.parameters(), 10.0)
                opt_ei.step()

                pseudo_env = torch.full((B_cur,), -1, device=device, dtype=torch.long)
                conf_w = torch.zeros((B_cur,), device=device, dtype=torch.float32)
                pseudo_env[clean_idx] = ei_out["pseudo_env"]
                conf_w[clean_idx] = ei_out["conf_w"]

                # [Step 2: Module 2 Tri-Regime ProtoStyle + L_cons (active epoch >= 2)]
                loss_cons_t = p3_clean.new_zeros((), dtype=torch.float32)
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    if epoch >= 2:
                        partners_c = proto_style.sample_cross_domain_partners(
                            pseudo_env[clean_idx], conf_w=conf_w[clean_idx]
                        )
                        partners = torch.arange(B_cur, device=device, dtype=torch.long)
                        partners[clean_idx] = clean_idx[partners_c]
                        p_style_eff = min(1.0, 0.55 / max(1.0 - p_blk, 0.25))
                        apply_m = (torch.rand(B_cur, device=device) < p_style_eff) & clean_m
                        if apply_m.any():
                            p2_in = proto_style.apply_style(p2_clean, partners, apply_m)
                            p3_sub = _yolo11_forward_stage3(model, p2_in[apply_m])
                            p3_mid = p3_clean.clone()
                            p3_mid[apply_m] = p3_sub.to(p3_mid.dtype)
                            loss_cons_t = proto_style.compute_consistency_loss(
                                p3_mid, p3_clean, apply_m, conf_w=conf_w
                            )
                            p3_final = proto_style.apply_style(p3_mid, partners, apply_m)
                        else:
                            p3_final = p3_clean
                    else:
                        p3_final = p3_clean

                    preds = _yolo11_forward_late_from_p3(model, p3_final)
                    loss_vec, _ = yolo_loss_fn(preds, y_batch)
                    l_det = loss_vec.sum() / max(B_cur, 1)

                    # [Step 3: Module 3 Box-Only 3D Radar Teacher & GroupNorm Anchor-InfoNCE]
                    pseudo_lbl = build_box_pseudo_pc_labels(pc_gpu, pc_val, boxes_gpu)
                    pc_logits, anc_emb_3d, anc_logits = radar_teacher(pc_gpu, pc_val)
                    l_pc = radar_teacher.compute_teacher_loss(pc_logits, anc_logits, pseudo_lbl, pc_val)
                    if epoch >= 3:
                        l_anc = anchor_loss(
                            p3_clean,
                            p3_final,
                            pc_gpu,
                            pc_val,
                            pseudo_lbl,
                            anc_emb_3d,
                            vis_valid_mask=clean_m,
                            fuse_valid_mask=None,
                        )
                    else:
                        l_anc = l_det.new_zeros(())

                    loss = l_det + 0.20 * loss_cons_t + 0.40 * l_pc + 0.10 * l_anc
            elif args.model == "native_fcos_r50":
                imgs_list = [img[i] for i in range(img.size(0))]
                targets = []
                for bx in boxes_gpu:
                    if bx.numel() > 0:
                        x1 = ((bx[:, 1] - 0.5 * bx[:, 3]) * 640.0).clamp(0.0, 639.0)
                        y1 = ((bx[:, 2] - 0.5 * bx[:, 4]) * 384.0).clamp(0.0, 383.0)
                        x2 = ((bx[:, 1] + 0.5 * bx[:, 3]) * 640.0).clamp(1.0, 640.0)
                        y2 = ((bx[:, 2] + 0.5 * bx[:, 4]) * 384.0).clamp(1.0, 384.0)
                        good = (x2 > x1 + 1.0) & (y2 > y1 + 1.0)
                        targets.append({
                            "boxes": torch.stack([x1[good], y1[good], x2[good], y2[good]], dim=1),
                            "labels": (bx[good, 0].long() + 1).clamp(1, 7),
                        })
                    else:
                        targets.append({
                            "boxes": torch.zeros((0, 4), device=device),
                            "labels": torch.zeros((0,), dtype=torch.long, device=device),
                        })
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    loss_dict = model(imgs_list, targets)
                    loss = sum(loss_dict.values())

            if torch.isfinite(loss):
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(main_params, 10.0)
                scaler.step(opt)
                scaler.update()
                loss_sum += float(loss.detach().item())
            steps += 1

        if epoch == 1:
            for pg in opt.param_groups:
                pg["lr"] = lr
        else:
            sched.step()

        ep_sec = round(time.time() - ep_t0, 1)
        val_m50, val_m = float("nan"), float("nan")
        if epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs:
            vr = evaluate_native(args.model, model, loaders["val"], device, breakdown_conditions=False)
            val_m50, val_m = vr["mAP50"], vr["mAP50_95"]
            if val_m >= best_val:
                best_val = val_m
                best_val50 = val_m50
                best_ep = epoch
                best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

        traces.append({"epoch": epoch, "sec": ep_sec, "loss": round(loss_sum / max(steps, 1), 4), "val_mAP50": val_m50, "val_mAP50_95": val_m})
        print(f"[Ep {epoch:02d}/{args.epochs}] {ep_sec:5.1f}s | loss={loss_sum/max(steps,1):.3f} | val_mAP50={val_m50:.2f} val_mAP={val_m:.2f}", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
        torch.save(best_state, out_dir / f"{run_tag}_deploy_best.pt")

    eval_out = {}
    eval_out["test_id"] = evaluate_native(args.model, model, loaders["test_id"], device, breakdown_conditions=False)
    eval_out["test_ood"] = evaluate_native(args.model, model, loaders["test_ood"], device, breakdown_conditions=True)
    ms_bs1, fps_bs1 = measure_native_bs1_fps(args.model, model, device) if device.type == "cuda" else (-1.0, -1.0)

    summary = {
        "run_tag": run_tag,
        "protocol": "P2_sunny_to_adverse_ood",
        "model": args.model,
        "category": "native_sota",
        "backbone": "Native",
        "seed": args.seed,
        "train_params_M": train_params_m,
        "deploy_params_M": params_m,
        "measured_gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "v100_bs1_fp32_ms": ms_bs1,
        "v100_bs1_fp32_fps": fps_bs1,
        "best_epoch": best_ep,
        "best_val_mAP50": best_val50,
        "best_val_mAP50_95": best_val,
        "total_minutes": round((time.time() - t0) / 60.0, 2),
        "eval": eval_out,
    }
    (out_dir / f"{run_tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (out_dir / f"{run_tag}_traces.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(traces[0].keys()))
        wr.writeheader()
        wr.writerows(traces)
    print(
        f"[DONE NATIVE] {run_tag} | ID={eval_out['test_id']['mAP50_95']:.2f}/{eval_out['test_id']['mAP50']:.2f} | "
        f"OOD={eval_out['test_ood']['mAP50_95']:.2f}/{eval_out['test_ood']['mAP50']:.2f} | "
        f"BSR={eval_out['test_ood']['BSR50']:.2f} NonBSR={eval_out['test_ood']['NonBSR50']:.2f} | "
        f"FPS={fps_bs1:.1f} ({ms_bs1:.2f}ms)",
        flush=True,
    )


if __name__ == "__main__":
    main()
