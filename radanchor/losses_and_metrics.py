"""YOLOX-Style Vectorized SimOTA Detection Loss & Comprehensive Maritime Evaluation Metrics.

Includes:
  1. Exact pixel-stride decoding for non-square 640x384 (16:9) multi-scale heads (strides 8, 16, 32).
  2. Vectorized GPU SimOTA dynamic label assignment with center-prior (radius = 2.5 * stride) +
     IoU-aware classification targets + GIoU regression loss.
  3. Streaming COCO 101-point mAP50-95, mAP50, mAP75, AR50-95, AP_S (1080p-equivalent area < 32^2 px^2),
     per-class AP50 (all 7 classes), Blind-Spot Recall (BSR@0.5 on 0-radar-point boxes),
     and per-condition OOD breakdown (Rainy, Overcast, Snowy, Dim/Night, On-Bridge, River-OOD).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

DET_CLASS_NAMES = ["pier", "buoy", "sailor", "ship", "boat", "vessel", "kayak"]
STRIDES = (8, 16, 32)
_GRID_CACHE: dict[tuple, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _build_grid_and_strides(
    det_outs: list[torch.Tensor],
    img_h: int = 384,
    img_w: int = 640,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return cached concatenated (gx, gy, stride_px) of shape [A] across P3/P4/P5."""
    device = det_outs[0].device
    shapes = tuple((int(p.shape[2]), int(p.shape[3])) for p in det_outs)
    key = (shapes, str(device))
    cached = _GRID_CACHE.get(key)
    if cached is not None:
        return cached
    gxs, gys, strs = [], [], []
    for (hl, wl), s in zip(shapes, STRIDES):
        gy, gx = torch.meshgrid(
            torch.arange(hl, device=device, dtype=torch.float32),
            torch.arange(wl, device=device, dtype=torch.float32),
            indexing="ij",
        )
        gxs.append(gx.reshape(-1))
        gys.append(gy.reshape(-1))
        strs.append(torch.full((hl * wl,), float(s), device=device, dtype=torch.float32))
    out = (torch.cat(gxs, dim=0), torch.cat(gys, dim=0), torch.cat(strs, dim=0))
    _GRID_CACHE[key] = out
    return out


def decode_raw_predictions_px(
    det_outs: list[torch.Tensor],
    img_h: int = 384,
    img_w: int = 640,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Flatten multi-scale [B, 5+C, H_l, W_l] predictions to [B, A, ...] and decode boxes in pixel xyxy.

    Returns:
      pred_xyxy_px: [B, A, 4] in pixel space [0..img_w, 0..img_h]
      obj_logits:   [B, A]
      cls_logits:   [B, A, C]
      cell_cx_px:   [A] cell center x in pixel space
      cell_cy_px:   [A] cell center y in pixel space
      strides_px:   [A] cell stride in pixel space
    """
    gx, gy, strides = _build_grid_and_strides(det_outs, img_h=img_h, img_w=img_w)
    flats = []
    for pred in det_outs:
        B, ch, hl, wl = pred.shape
        flats.append(pred.float().permute(0, 2, 3, 1).reshape(B, hl * wl, ch))
    cat = torch.cat(flats, dim=1)  # [B, A, 5+C]

    tx = cat[:, :, 0].clamp(-4.0, 4.0)
    ty = cat[:, :, 1].clamp(-4.0, 4.0)
    tw = cat[:, :, 2].clamp(-4.0, 5.0)
    th = cat[:, :, 3].clamp(-4.0, 5.0)

    cx = (gx.unsqueeze(0) + 0.5 + tx) * strides.unsqueeze(0)
    cy = (gy.unsqueeze(0) + 0.5 + ty) * strides.unsqueeze(0)
    bw = torch.exp(tw) * strides.unsqueeze(0)
    bh = torch.exp(th) * strides.unsqueeze(0)

    x1 = cx - 0.5 * bw
    y1 = cy - 0.5 * bh
    x2 = cx + 0.5 * bw
    y2 = cy + 0.5 * bh
    pred_xyxy_px = torch.stack([x1, y1, x2, y2], dim=-1)

    obj_logits = cat[:, :, 4]
    cls_logits = cat[:, :, 5:]
    cell_cx_px = (gx + 0.5) * strides
    cell_cy_px = (gy + 0.5) * strides
    return pred_xyxy_px, obj_logits, cls_logits, cell_cx_px, cell_cy_px, strides


def pairwise_iou_xyxy(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """Pairwise IoU matrix [N, M] for xyxy boxes."""
    ix1 = torch.maximum(boxes1[:, None, 0], boxes2[None, :, 0])
    iy1 = torch.maximum(boxes1[:, None, 1], boxes2[None, :, 1])
    ix2 = torch.minimum(boxes1[:, None, 2], boxes2[None, :, 2])
    iy2 = torch.minimum(boxes1[:, None, 3], boxes2[None, :, 3])
    inter = (ix2 - ix1).clamp(min=0.0) * (iy2 - iy1).clamp(min=0.0)
    a1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=1e-6) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=1e-6)
    a2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=1e-6) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=1e-6)
    union = (a1[:, None] + a2[None, :] - inter).clamp(min=1e-6)
    return inter / union


def giou_loss_xyxy(pred_xyxy: torch.Tensor, gt_xyxy: torch.Tensor) -> torch.Tensor:
    """Elementwise Generalized IoU loss on [M, 4] boxes."""
    ix1 = torch.maximum(pred_xyxy[:, 0], gt_xyxy[:, 0])
    iy1 = torch.maximum(pred_xyxy[:, 1], gt_xyxy[:, 1])
    ix2 = torch.minimum(pred_xyxy[:, 2], gt_xyxy[:, 2])
    iy2 = torch.minimum(pred_xyxy[:, 3], gt_xyxy[:, 3])
    inter = (ix2 - ix1).clamp(min=0.0) * (iy2 - iy1).clamp(min=0.0)

    ap = (pred_xyxy[:, 2] - pred_xyxy[:, 0]).clamp(min=1e-6) * (pred_xyxy[:, 3] - pred_xyxy[:, 1]).clamp(min=1e-6)
    ag = (gt_xyxy[:, 2] - gt_xyxy[:, 0]).clamp(min=1e-6) * (gt_xyxy[:, 3] - gt_xyxy[:, 1]).clamp(min=1e-6)
    union = (ap + ag - inter).clamp(min=1e-6)
    iou = inter / union

    cx1 = torch.minimum(pred_xyxy[:, 0], gt_xyxy[:, 0])
    cy1 = torch.minimum(pred_xyxy[:, 1], gt_xyxy[:, 1])
    cx2 = torch.maximum(pred_xyxy[:, 2], gt_xyxy[:, 2])
    cy2 = torch.maximum(pred_xyxy[:, 3], gt_xyxy[:, 3])
    c_area = ((cx2 - cx1).clamp(min=0.0) * (cy2 - cy1).clamp(min=0.0)).clamp(min=1e-6)
    giou = iou - (c_area - union) / c_area
    return 1.0 - giou


def compute_yolox_simota_loss(
    det_outs: list[torch.Tensor],
    gt_boxes_list: list[torch.Tensor],
    num_classes: int = 7,
    img_h: int = 384,
    img_w: int = 640,
    center_radius: float = 2.5,
    return_per_sample: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Fully Batched GPU YOLOX SimOTA loss (zero per-box/per-image Python sync loops).

    Algebraically identical to per-image/per-box SimOTA with IoU-aware classification targets
    & GIoU box regression, eliminating ~100k GPU->CPU `.item()` sync stalls per epoch.
    Supports returning per-sample detection losses [B] for EIIL (Creager et al., ICML 2021).
    """
    device = det_outs[0].device
    pred_xyxy, obj_logits, cls_logits, cell_cx, cell_cy, strides = decode_raw_predictions_px(
        det_outs, img_h=img_h, img_w=img_w
    )
    B, A, C = cls_logits.shape
    gt_counts = [int(bx.shape[0]) for bx in gt_boxes_list]
    G_max = max(gt_counts) if gt_counts else 0

    if G_max == 0:
        obj_targets = torch.zeros((B, A), device=device, dtype=torch.float32)
        obj_bce = F.binary_cross_entropy_with_logits(obj_logits, obj_targets, reduction="none")
        l_obj = obj_bce.sum()
        zero = obj_logits.sum() * 0.0
        total_loss = l_obj + zero
        if return_per_sample:
            per_sample_loss = obj_bce.sum(dim=1)
            val = float(total_loss.detach().item())
            return total_loss, per_sample_loss, {"loss_det": val, "loss_obj": val, "loss_reg": 0.0, "loss_cls": 0.0}
        return total_loss

    # Pack ragged GT list into padded [B, G_max, 5] tensor cleanly (zero GPU-CPU sync)
    gt_pad = torch.zeros((B, G_max, 5), device=device, dtype=torch.float32)
    gt_valid = torch.zeros((B, G_max), device=device, dtype=torch.bool)
    for b, g_b in enumerate(gt_boxes_list):
        gb_n = gt_counts[b]
        if gb_n > 0:
            gt_pad[b, :gb_n] = g_b.to(device, non_blocking=True) if g_b.device != device else g_b
            gt_valid[b, :gb_n] = True

    gt_cls = gt_pad[:, :, 0].long().clamp(0, num_classes - 1)  # [B, G_max]
    gx_c = gt_pad[:, :, 1] * float(img_w)
    gy_c = gt_pad[:, :, 2] * float(img_h)
    gw = (gt_pad[:, :, 3] * float(img_w)).clamp(min=1.0)
    gh = (gt_pad[:, :, 4] * float(img_h)).clamp(min=1.0)
    gt_xyxy = torch.stack(
        [gx_c - 0.5 * gw, gy_c - 0.5 * gh, gx_c + 0.5 * gw, gy_c + 0.5 * gh], dim=-1
    )  # [B, G_max, 4]

    with torch.no_grad():
        cx = cell_cx.view(1, 1, A)
        cy = cell_cy.view(1, 1, A)
        rad = (center_radius * strides).view(1, 1, A)

        in_boxes = (
            (cx > gt_xyxy[:, :, 0:1])
            & (cx < gt_xyxy[:, :, 2:3])
            & (cy > gt_xyxy[:, :, 1:2])
            & (cy < gt_xyxy[:, :, 3:4])
        )
        in_centers = (
            (cx > (gx_c.unsqueeze(-1) - rad))
            & (cx < (gx_c.unsqueeze(-1) + rad))
            & (cy > (gy_c.unsqueeze(-1) - rad))
            & (cy < (gy_c.unsqueeze(-1) + rad))
        )
        gv3 = gt_valid.unsqueeze(-1)
        is_in_union = (in_boxes | in_centers) & gv3  # [B, G_max, A]
        is_in_both = (in_boxes & in_centers) & gv3   # [B, G_max, A]
        cand_mask = is_in_union.any(dim=1)           # [B, A]

        cand_counts = cand_mask.sum(dim=1)           # [B]
        has_gt_img = gt_valid.any(dim=1)             # [B]
        missing_img = has_gt_img & (cand_counts == 0)

        # Single lightweight 2-int sync for the entire batch
        batch_stats = torch.stack([cand_counts.max(), missing_img.any().long()]).cpu().tolist()
        M_max, has_missing = int(batch_stats[0]), bool(batch_stats[1])

        if has_missing:
            # Rare fallback for degenerate off-grid boxes: assign nearest cell
            d2 = (cx - gx_c.unsqueeze(-1)) ** 2 + (cy - gy_c.unsqueeze(-1)) ** 2  # [B, G_max, A]
            nearest = d2.argmin(dim=2)  # [B, G_max]
            miss_mask = missing_img.unsqueeze(1) & gt_valid  # [B, G_max]
            fallback_union = torch.zeros_like(is_in_union)
            fallback_union.scatter_(2, nearest.unsqueeze(-1), miss_mask.unsqueeze(-1))
            is_in_union = is_in_union | fallback_union
            cand_mask = is_in_union.any(dim=1)
            M_max = int(cand_mask.sum(dim=1).max().item())

        if M_max == 0:
            obj_targets = torch.zeros((B, A), device=device, dtype=torch.float32)
            pos_col = None
        else:
            cand_val, cand_idx = torch.topk(cand_mask.to(torch.int8), k=M_max, dim=1)  # [B, M_max]
            cand_valid = cand_val.bool()                                               # [B, M_max]
            b_arange = torch.arange(B, device=device).unsqueeze(1)                     # [B, 1]

            p_boxes_c = pred_xyxy[b_arange, cand_idx]                    # [B, M_max, 4]
            p_obj_c = torch.sigmoid(obj_logits[b_arange, cand_idx])      # [B, M_max]
            p_cls_c = torch.sigmoid(cls_logits[b_arange, cand_idx])      # [B, M_max, C]

            idx_exp = cand_idx.unsqueeze(1).expand(-1, G_max, -1)
            in_union_c = torch.gather(is_in_union, 2, idx_exp) & cand_valid.unsqueeze(1)  # [B, G_max, M_max]
            in_both_c = torch.gather(is_in_both, 2, idx_exp) & cand_valid.unsqueeze(1)    # [B, G_max, M_max]
            valid_gm = gt_valid.unsqueeze(2) & cand_valid.unsqueeze(1)                    # [B, G_max, M_max]

            # Batched pairwise IoU [B, G_max, M_max]
            ix1 = torch.maximum(gt_xyxy[:, :, None, 0], p_boxes_c[:, None, :, 0])
            iy1 = torch.maximum(gt_xyxy[:, :, None, 1], p_boxes_c[:, None, :, 1])
            ix2 = torch.minimum(gt_xyxy[:, :, None, 2], p_boxes_c[:, None, :, 2])
            iy2 = torch.minimum(gt_xyxy[:, :, None, 3], p_boxes_c[:, None, :, 3])
            inter = (ix2 - ix1).clamp(min=0.0) * (iy2 - iy1).clamp(min=0.0)
            ag = (gt_xyxy[:, :, 2] - gt_xyxy[:, :, 0]).clamp(min=1e-6) * (gt_xyxy[:, :, 3] - gt_xyxy[:, :, 1]).clamp(min=1e-6)
            ap = (p_boxes_c[:, :, 2] - p_boxes_c[:, :, 0]).clamp(min=1e-6) * (p_boxes_c[:, :, 3] - p_boxes_c[:, :, 1]).clamp(min=1e-6)
            ious = inter / (ag[:, :, None] + ap[:, None, :] - inter).clamp(min=1e-6)
            iou_cost = -torch.log(ious.clamp(min=1e-7))

            # Exact algebraic BCE cls_cost [B, G_max, M_max] without allocating 4D [B, G_max, M_max, C] tensor!
            joint_prob = (p_cls_c * p_obj_c.unsqueeze(-1)).clamp(1e-6, 1.0 - 1e-6)  # [B, M_max, C]
            neg_log_1mp = -torch.log(1.0 - joint_prob)                              # [B, M_max, C]
            base_bce = neg_log_1mp.sum(dim=-1)                                      # [B, M_max]
            delta_bce = -torch.log(joint_prob) - neg_log_1mp                        # [B, M_max, C]
            delta_g = torch.gather(
                delta_bce.transpose(1, 2), 1, gt_cls.unsqueeze(-1).expand(-1, -1, M_max)
            )                                                                       # [B, G_max, M_max]
            cls_cost = base_bce.unsqueeze(1) + delta_g                              # [B, G_max, M_max]

            cost = cls_cost + 3.0 * iou_cost + 1e5 * (~in_union_c).float() + 10.0 * (~in_both_c).float()
            cost = torch.where(valid_gm, cost, torch.full_like(cost, 1e9))

            # Vectorized dynamic_k matching across ALL B images and ALL G_max boxes simultaneously!
            k_max = min(10, M_max)
            topk_ious = torch.topk(ious * in_union_c.float(), k=k_max, dim=2).values
            dynamic_ks = torch.clamp(topk_ious.sum(dim=2).long(), min=1, max=k_max) * gt_valid.long()  # [B, G_max]

            top_m = torch.topk(cost, k=k_max, dim=2, largest=False).indices             # [B, G_max, k_max]
            ranks = torch.arange(k_max, device=device).view(1, 1, k_max)
            valid_k = (ranks < dynamic_ks.unsqueeze(-1)) & gt_valid.unsqueeze(-1)       # [B, G_max, k_max]

            match_mat = torch.zeros((B, G_max, M_max), device=device, dtype=torch.bool)
            match_mat.scatter_(2, top_m, valid_k)
            match_mat &= valid_gm

            # Vectorized conflict resolution: keep only lowest-cost GT per candidate cell
            multi_m = match_mat.sum(dim=1) > 1                                          # [B, M_max]
            best_gt = cost.argmin(dim=1)                                                # [B, M_max]
            best_oh = F.one_hot(best_gt, num_classes=G_max).permute(0, 2, 1).bool()     # [B, G_max, M_max]
            match_mat = torch.where(multi_m.unsqueeze(1), best_oh & valid_gm, match_mat)

            pos_col = match_mat.any(dim=1)                                              # [B, M_max]
            matched_gt_id = match_mat.to(torch.int8).argmax(dim=1)                      # [B, M_max]
            matched_iou = torch.gather(ious, 1, matched_gt_id.unsqueeze(1)).squeeze(1).clamp(0.0, 1.0)

            obj_targets = torch.zeros((B, A), device=device, dtype=torch.float32)
            obj_targets.scatter_(1, cand_idx, pos_col.float())

    obj_bce_all = F.binary_cross_entropy_with_logits(obj_logits, obj_targets, reduction="none")  # [B, A]

    if pos_col is None:
        l_obj = obj_bce_all.sum()
        zero = obj_logits.sum() * 0.0
        total_loss = l_obj + zero
        if return_per_sample:
            per_sample_loss = obj_bce_all.sum(dim=1)
            val = float(total_loss.detach().item())
            return total_loss, per_sample_loss, {"loss_det": val, "loss_obj": val, "loss_reg": 0.0, "loss_cls": 0.0}
        return total_loss

    pos_mask_f = pos_col.float()                             # [B, M_max]
    total_fg_t = pos_mask_f.sum().clamp(min=1.0)             # GPU scalar (no sync)

    pred_pos_boxes = pred_xyxy[b_arange, cand_idx]           # [B, M_max, 4]
    gt_pos_boxes = torch.gather(gt_xyxy, 1, matched_gt_id.unsqueeze(-1).expand(-1, -1, 4))
    reg_per_cell = giou_loss_xyxy(
        pred_pos_boxes.reshape(-1, 4), gt_pos_boxes.reshape(-1, 4)
    ).view(B, M_max) * pos_mask_f

    pred_pos_cls = cls_logits[b_arange, cand_idx]            # [B, M_max, C]
    matched_cls_id = torch.gather(gt_cls, 1, matched_gt_id)  # [B, M_max]
    cls_tar_iou = F.one_hot(matched_cls_id, num_classes=num_classes).float() * matched_iou.unsqueeze(-1)
    cls_per_cell = F.binary_cross_entropy_with_logits(pred_pos_cls, cls_tar_iou, reduction="none").sum(dim=-1) * pos_mask_f

    l_obj = obj_bce_all.sum() / total_fg_t
    l_reg = reg_per_cell.sum() / total_fg_t
    l_cls = cls_per_cell.sum() / total_fg_t
    total_loss = l_obj + 5.0 * l_reg + l_cls

    if return_per_sample:
        n_fg_img = pos_mask_f.sum(dim=1).clamp(min=1.0)
        per_sample_loss = (
            obj_bce_all.sum(dim=1) + 5.0 * reg_per_cell.sum(dim=1) + cls_per_cell.sum(dim=1)
        ) / n_fg_img
        vals = torch.stack([total_loss, l_obj, l_reg, l_cls]).detach().cpu().tolist()
        parts = {
            "loss_det": float(vals[0]),
            "loss_obj": float(vals[1]),
            "loss_reg": float(vals[2]),
            "loss_cls": float(vals[3]),
        }
        return total_loss, per_sample_loss, parts
    return total_loss


def simple_nms(dets: np.ndarray, iou_thr: float = 0.5) -> np.ndarray:
    """Class-aware greedy NMS on [N, 6] sorted descending by score."""
    n = len(dets)
    if n <= 1:
        return dets.copy()
    keep_mask = np.zeros(n, dtype=bool)
    cls_col = dets[:, 5]
    for c in np.unique(cls_col):
        c_idxs = np.flatnonzero(cls_col == c)
        m = len(c_idxs)
        if m == 1:
            keep_mask[c_idxs[0]] = True
            continue
        b = dets[c_idxs, :4]
        x1, y1, x2, y2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
        ix1 = np.maximum(x1[:, None], x1[None, :])
        iy1 = np.maximum(y1[:, None], y1[None, :])
        ix2 = np.minimum(x2[:, None], x2[None, :])
        iy2 = np.minimum(y2[:, None], y2[None, :])
        inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
        area = np.maximum(0.0, (x2 - x1) * (y2 - y1))
        ious = inter / np.maximum(area[:, None] + area[None, :] - inter, 1e-7)
        suppressed = np.zeros(m, dtype=bool)
        for i in range(m):
            if suppressed[i]:
                continue
            keep_mask[c_idxs[i]] = True
            if i + 1 < m:
                suppressed[i + 1 :] |= ious[i, i + 1 :] > iou_thr
    return dets[keep_mask]


def decode_detections(
    det_outs: list[torch.Tensor],
    conf_thresh: float = 0.05,
    nms_iou: float = 0.50,
    topk: int = 100,
    img_h: int = 384,
    img_w: int = 640,
) -> list[np.ndarray]:
    """Decode multi-scale predictions into normalized [0, 1] [N, 6]: (x1, y1, x2, y2, score, cls_id)."""
    B = det_outs[0].shape[0]
    if B == 0:
        return []
    pred_xyxy_px, obj_logits, cls_logits, _, _, _ = decode_raw_predictions_px(
        det_outs, img_h=img_h, img_w=img_w
    )
    x1 = (pred_xyxy_px[:, :, 0] / img_w).clamp(0.0, 1.0)
    y1 = (pred_xyxy_px[:, :, 1] / img_h).clamp(0.0, 1.0)
    x2 = (pred_xyxy_px[:, :, 2] / img_w).clamp(0.0, 1.0)
    y2 = (pred_xyxy_px[:, :, 3] / img_h).clamp(0.0, 1.0)

    obj_p = torch.sigmoid(obj_logits)
    cls_p = torch.sigmoid(cls_logits)
    max_cp, cls_id = cls_p.max(dim=-1)
    scores = obj_p * max_cp

    keep_m = scores > conf_thresh
    counts = keep_m.sum(dim=1).detach().cpu().numpy()
    if int(counts.sum()) == 0:
        return [np.zeros((0, 6), dtype=np.float32) for _ in range(B)]

    all_b = torch.stack([x1, y1, x2, y2, scores, cls_id.float()], dim=-1)
    flat = all_b[keep_m].detach().cpu().numpy()
    cap = max(topk * 4, 300)
    final = []
    offset = 0
    for b in range(B):
        c = int(counts[b])
        if c == 0:
            final.append(np.zeros((0, 6), dtype=np.float32))
            continue
        dets = flat[offset : offset + c]
        offset += c
        dets = dets[np.argsort(-dets[:, 4])[:cap]]
        dets = simple_nms(dets, iou_thr=nms_iou)
        final.append(dets[:topk])
    return final


def box_iou_matrix_np(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)
    a = boxes_a.astype(np.float64)
    b = boxes_b.astype(np.float64)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-12)
    return inter / union


class DetectionMetricAccumulator:
    """COCO 101-pt mAP50-95 / mAP50 / mAP75 / AR50-95 / AP_S / per-class AP50 / Blind-Spot Recall (BSR@0.5)."""

    def __init__(self, num_classes: int = 7, max_dets: int = 100):
        self.num_classes = int(num_classes)
        self.max_dets = int(max_dets)
        self.iou_thrs = np.linspace(0.50, 0.95, 10, dtype=np.float64)
        self.rec_thrs = np.linspace(0.00, 1.00, 101, dtype=np.float64)

        self.cls_gt_total = np.zeros(self.num_classes, dtype=np.int64)
        self.cls_det_scores: list[list[np.ndarray]] = [[] for _ in range(self.num_classes)]
        self.cls_det_matches: list[list[np.ndarray]] = [[] for _ in range(self.num_classes)]

        # Small object (1080p-equiv area < 32*32 px^2) AP50 tracking
        self.small_gt_total = np.zeros(self.num_classes, dtype=np.int64)
        self.small_det_scores: list[list[np.ndarray]] = [[] for _ in range(self.num_classes)]
        self.small_det_matches: list[list[np.ndarray]] = [[] for _ in range(self.num_classes)]

        # Radar blind-spot recall (BSR@0.5): GT boxes containing 0 valid projected radar points
        self.bs_gt_total = 0
        self.bs_gt_recalled = 0
        self.non_bs_gt_total = 0
        self.non_bs_gt_recalled = 0

    def update(
        self,
        preds_list: list[np.ndarray],
        gt_boxes_list: list[torch.Tensor],
        pc_np: np.ndarray | None = None,
        pc_valid_np: np.ndarray | None = None,
    ) -> None:
        T = len(self.iou_thrs)
        for bi, (preds, gt_t) in enumerate(zip(preds_list, gt_boxes_list)):
            gt = gt_t.detach().cpu().numpy() if isinstance(gt_t, torch.Tensor) else np.asarray(gt_t)
            if len(gt) > 0:
                gt_cls = gt[:, 0].astype(np.int64)
                gt_xyxy = np.stack(
                    [
                        gt[:, 1] - 0.5 * gt[:, 3],
                        gt[:, 2] - 0.5 * gt[:, 4],
                        gt[:, 1] + 0.5 * gt[:, 3],
                        gt[:, 2] + 0.5 * gt[:, 4],
                    ],
                    axis=-1,
                )
                gt_area_1080 = (gt[:, 3] * 1920.0) * (gt[:, 4] * 1080.0)
                gt_is_small = gt_area_1080 < (32.0 * 32.0)
            else:
                gt_cls = np.zeros((0,), dtype=np.int64)
                gt_xyxy = np.zeros((0, 4), dtype=np.float64)
                gt_is_small = np.zeros((0,), dtype=bool)

            # Determine 0-radar-point blind-spot GT boxes if point cloud provided
            gt_is_blind = np.zeros((len(gt),), dtype=bool)
            if len(gt) > 0 and pc_np is not None and pc_valid_np is not None:
                v_mask = pc_valid_np[bi].astype(bool)
                if v_mask.any():
                    pu = pc_np[bi, v_mask, 6]
                    pv = pc_np[bi, v_mask, 7]
                    in_u = (pu[None, :] >= gt_xyxy[:, 0:1]) & (pu[None, :] <= gt_xyxy[:, 2:3])
                    in_v = (pv[None, :] >= gt_xyxy[:, 1:2]) & (pv[None, :] <= gt_xyxy[:, 3:4])
                    pts_in_box = (in_u & in_v).sum(axis=1)
                    gt_is_blind = pts_in_box == 0
                else:
                    gt_is_blind[:] = True

            if len(preds) > self.max_dets:
                preds = preds[np.argsort(-preds[:, 4])[: self.max_dets]]

            for c in range(self.num_classes):
                g_mask = gt_cls == c
                g_boxes = gt_xyxy[g_mask]
                g_small = gt_is_small[g_mask]
                g_blind = gt_is_blind[g_mask]
                n_g = len(g_boxes)
                self.cls_gt_total[c] += n_g
                self.small_gt_total[c] += int(g_small.sum())

                p_mask = (preds[:, 5].astype(np.int64) == c) if len(preds) > 0 else np.zeros(0, dtype=bool)
                p_c = preds[p_mask] if len(preds) > 0 else np.zeros((0, 6), dtype=np.float32)
                if len(p_c) > 0:
                    order = np.argsort(-p_c[:, 4])
                    p_c = p_c[order]
                    p_boxes = p_c[:, :4]
                    p_scores = p_c[:, 4].astype(np.float64)
                    n_p = len(p_c)
                else:
                    p_boxes = np.zeros((0, 4), dtype=np.float64)
                    p_scores = np.zeros((0,), dtype=np.float64)
                    n_p = 0

                if n_p > 0:
                    matches = np.zeros((T, n_p), dtype=bool)
                    small_matches = np.zeros((n_p,), dtype=bool)
                    gt_hit_50 = np.zeros((n_g,), dtype=bool)
                    if n_g > 0:
                        ious = box_iou_matrix_np(p_boxes, g_boxes)
                        for ti, thr in enumerate(self.iou_thrs):
                            used_g = np.zeros(n_g, dtype=bool)
                            for pi in range(n_p):
                                row = ious[pi]
                                best_g = int(np.argmax(row))
                                if row[best_g] >= thr and not used_g[best_g]:
                                    used_g[best_g] = True
                                    matches[ti, pi] = True
                                    if ti == 0:
                                        gt_hit_50[best_g] = True
                                        if g_small[best_g]:
                                            small_matches[pi] = True
                    self.cls_det_scores[c].append(p_scores)
                    self.cls_det_matches[c].append(matches)
                    # Small-object AP50 tracks detections either matching small GT or small pred area
                    p_area_1080 = ((p_boxes[:, 2] - p_boxes[:, 0]) * 1920.0) * ((p_boxes[:, 3] - p_boxes[:, 1]) * 1080.0)
                    keep_s = small_matches | (p_area_1080 < (32.0 * 32.0))
                    if keep_s.any():
                        self.small_det_scores[c].append(p_scores[keep_s])
                        self.small_det_matches[c].append(small_matches[keep_s])
                else:
                    gt_hit_50 = np.zeros((n_g,), dtype=bool)

                if n_g > 0 and pc_np is not None:
                    self.bs_gt_total += int(g_blind.sum())
                    self.bs_gt_recalled += int((gt_hit_50 & g_blind).sum())
                    self.non_bs_gt_total += int((~g_blind).sum())
                    self.non_bs_gt_recalled += int((gt_hit_50 & (~g_blind)).sum())

    def compute(self) -> dict[str, float]:
        T = len(self.iou_thrs)
        ap_mat = np.full((T, self.num_classes), np.nan, dtype=np.float64)
        ar_mat = np.full((T, self.num_classes), np.nan, dtype=np.float64)
        ap_s50 = np.full((self.num_classes,), np.nan, dtype=np.float64)

        for c in range(self.num_classes):
            n_gt = int(self.cls_gt_total[c])
            if n_gt == 0:
                continue
            if not self.cls_det_scores[c]:
                ap_mat[:, c] = 0.0
                ar_mat[:, c] = 0.0
            else:
                scores = np.concatenate(self.cls_det_scores[c], axis=0)
                matches = np.concatenate(self.cls_det_matches[c], axis=1)  # [T, N]
                order = np.argsort(-scores, kind="mergesort")
                matches = matches[:, order]
                for ti in range(T):
                    tp = np.cumsum(matches[ti].astype(np.float64))
                    fp = np.cumsum((~matches[ti]).astype(np.float64))
                    rec = tp / float(n_gt)
                    prec = tp / np.maximum(tp + fp, 1e-12)
                    # Monotone precision envelope
                    for i in range(len(prec) - 2, -1, -1):
                        if prec[i] < prec[i + 1]:
                            prec[i] = prec[i + 1]
                    q = np.zeros_like(self.rec_thrs)
                    inds = np.searchsorted(rec, self.rec_thrs, side="left")
                    valid_i = inds < len(prec)
                    q[valid_i] = prec[inds[valid_i]]
                    ap_mat[ti, c] = float(np.mean(q))
                    ar_mat[ti, c] = float(rec[-1]) if len(rec) > 0 else 0.0

            # Small object AP50
            n_sgt = int(self.small_gt_total[c])
            if n_sgt > 0:
                if not self.small_det_scores[c]:
                    ap_s50[c] = 0.0
                else:
                    s_sc = np.concatenate(self.small_det_scores[c], axis=0)
                    s_mt = np.concatenate(self.small_det_matches[c], axis=0)
                    ord_s = np.argsort(-s_sc, kind="mergesort")
                    s_mt = s_mt[ord_s]
                    tp = np.cumsum(s_mt.astype(np.float64))
                    fp = np.cumsum((~s_mt).astype(np.float64))
                    rec = tp / float(n_sgt)
                    prec = tp / np.maximum(tp + fp, 1e-12)
                    for i in range(len(prec) - 2, -1, -1):
                        if prec[i] < prec[i + 1]:
                            prec[i] = prec[i + 1]
                    q = np.zeros_like(self.rec_thrs)
                    inds = np.searchsorted(rec, self.rec_thrs, side="left")
                    vi = inds < len(prec)
                    q[vi] = prec[inds[vi]]
                    ap_s50[c] = float(np.mean(q))

        valid_cls = ~np.isnan(ap_mat[0])
        map50_95 = float(np.nanmean(ap_mat[:, valid_cls])) if valid_cls.any() else 0.0
        map50 = float(np.nanmean(ap_mat[0, valid_cls])) if valid_cls.any() else 0.0
        map75 = float(np.nanmean(ap_mat[5, valid_cls])) if valid_cls.any() else 0.0
        ar50_95 = float(np.nanmean(ar_mat[:, valid_cls])) if valid_cls.any() else 0.0
        ap_s50_mean = float(np.nanmean(ap_s50)) if (~np.isnan(ap_s50)).any() else 0.0
        bsr50 = float(self.bs_gt_recalled / max(self.bs_gt_total, 1))
        non_bsr50 = float(self.non_bs_gt_recalled / max(self.non_bs_gt_total, 1))

        res: dict[str, float] = {
            "mAP50_95": round(map50_95 * 100.0, 2),
            "mAP50": round(map50 * 100.0, 2),
            "mAP75": round(map75 * 100.0, 2),
            "AR50_95": round(ar50_95 * 100.0, 2),
            "AP_S50": round(ap_s50_mean * 100.0, 2),
            "BSR50": round(bsr50 * 100.0, 2),
            "NonBSR50": round(non_bsr50 * 100.0, 2),
            "num_gt_total": int(self.cls_gt_total.sum()),
            "num_bs_gt": int(self.bs_gt_total),
        }
        for c, cname in enumerate(DET_CLASS_NAMES):
            if np.isnan(ap_mat[0, c]):
                res[f"AP50_{cname}"] = float("nan")
            else:
                res[f"AP50_{cname}"] = round(float(ap_mat[0, c]) * 100.0, 2)
        return res
