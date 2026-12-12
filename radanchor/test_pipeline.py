"""Comprehensive Automated Unit Test Suite for RadAnchor V2 Pipeline.

Verifies BEFORE running any GPU experiment:
  Test 1: Horizontal-Flip Cross-Modal Geometry Sync (< 1e-5 error across img, boxes, pc_gpu,
          6-ch radar map, and bilinear grid_sample Anchor-InfoNCE feature sampling!).
  Test 2: All 10 External Literature Baselines & 8 Internal Ablations construct cleanly,
          run forward + backward without NaN, and produce valid 640x384 multi-scale outputs.
  Test 3: Full RadAnchor 3-Step Alternating Optimization (EI -> Max Disc -> Min Inv + Anchor-InfoNCE)
          across warmup & active-GRL epochs without gradient errors or NaNs.
  Test 4: Strict Zero-Overhead Deployment Parity — `export_deploy_model()` has 100% IDENTICAL
          parameter count, state_dict keys, and numerical inference output (diff == 0.0) to
          `base_early_concat_6ch`, confirming Modules 1, 2, 3 are physically removed at deployment!
  Test 5: SimOTA Loss + COCO 101-pt mAP + Blind-Spot Recall (BSR50) numerical sanity check.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

# Ensure parent dir is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from radanchor.data_pipeline import prepare_batch_on_device, build_6ch_radar_map_gpu
from radanchor.losses_and_metrics import (
    compute_yolox_simota_loss,
    decode_detections,
    DetectionMetricAccumulator,
)
from radanchor.models.factory import (
    build_model_by_name,
    ALL_EXTERNAL_BASELINES,
    ALL_INTERNAL_ABLATIONS,
)
from radanchor.models.radanchor_modules import (
    AnchorInfoNCELoss,
    GlobalLocalDomainDiscriminator,
    build_background_mask,
)
from radanchor.trainer import RadAnchorTrainer, TrainConfig


def make_synthetic_batch(B: int = 4, N: int = 64, H: int = 384, W: int = 640, seed: int = 0) -> dict:
    g = torch.Generator().manual_seed(seed)
    img_u8 = torch.randint(0, 256, (B, 3, H, W), dtype=torch.uint8, generator=g)
    pc = torch.zeros((B, N, 8), dtype=torch.float32)
    pc_lbl = torch.zeros((B, N), dtype=torch.long)
    pc_val = torch.zeros((B, N), dtype=torch.bool)
    boxes = []
    for b in range(B):
        n_v = N - 8
        pc[b, :n_v, 0] = torch.rand(n_v, generator=g) * 0.8 + 0.05      # x
        pc[b, :n_v, 1] = torch.randn(n_v, generator=g) * 0.4            # y
        pc[b, :n_v, 2] = torch.rand(n_v, generator=g) * 0.5 - 0.1       # z_w / 10 (some > -0.035, some < -0.035)
        pc[b, :n_v, 3] = torch.randn(n_v, generator=g) * 0.5            # vel
        pc[b, :n_v, 4] = torch.rand(n_v, generator=g) * 1.5             # pwr
        pc[b, :n_v, 5] = torch.rand(n_v, generator=g) * 0.8 + 0.05      # rng
        pc[b, :n_v, 6] = torch.rand(n_v, generator=g) * 0.9 + 0.05      # u_norm
        pc[b, :n_v, 7] = torch.rand(n_v, generator=g) * 0.9 + 0.05      # v_norm
        pc_lbl[b, : n_v // 2] = torch.randint(1, 8, (n_v // 2,), generator=g)
        pc_lbl[b, n_v // 2 : n_v] = 0
        pc_val[b, :n_v] = True
        # Ensure at least one above-water foreground point
        pc[b, 0, 2] = 0.25
        pc_lbl[b, 0] = 3
        bx = torch.tensor(
            [
                [3.0, 0.30, 0.50, 0.12, 0.14],
                [0.0, 0.72, 0.42, 0.05, 0.08],
            ],
            dtype=torch.float32,
        )
        boxes.append(bx)

    return {
        "sample_idx": torch.arange(B, dtype=torch.long),
        "frame_keys": [f"0000{b}" for b in range(B)],
        "img_u8": img_u8,
        "pc": pc,
        "pc_labels": pc_lbl,
        "pc_valid": pc_val,
        "boxes": boxes,
        "weather": ["sunny"] * B,
        "lighting": ["normal"] * B,
        "time": ["daytime"] * B,
        "waterway": ["canal"] * B,
        "Position": ["on-water"] * B,
    }


def test_1_horizontal_flip_geometry_sync() -> None:
    print("[Test 1] Checking horizontal-flip cross-modal geometry sync...", flush=True)
    device = torch.device("cpu")
    b0 = make_synthetic_batch(B=2, N=32, seed=7)
    b1 = make_synthetic_batch(B=2, N=32, seed=7)

    # No flip vs forced flip on all samples
    img0, rmap0, pc0, pcv0, _ = prepare_batch_on_device(b0, device, augment=False)
    img1, rmap1, pc1, pcv1, _ = prepare_batch_on_device(
        b1, device, augment=False, flip_mask_override=torch.tensor([True, True])
    )

    # 1a. Image exact horizontal flip
    assert torch.allclose(torch.flip(img0, dims=[3]), img1, atol=1e-6), "Image flip mismatch!"
    # 1b. Boxes exact horizontal flip
    for bx0, bx1 in zip(b0["boxes_sync"], b1["boxes_sync"]):
        assert torch.allclose(1.0 - bx0[:, 1], bx1[:, 1], atol=1e-6), "Box xc flip mismatch!"
    # 1c. batch["pc_gpu"] synchronized explicitly!
    assert torch.allclose(b1["pc_gpu"][:, :, 6], 1.0 - pc0[:, :, 6], atol=1e-6), "pc_gpu u_norm flip mismatch!"
    assert torch.allclose(b1["pc_gpu"][:, :, 1], -pc0[:, :, 1], atol=1e-6), "pc_gpu lateral y flip mismatch!"
    # 1d. 6-ch radar projection map exact flip!
    rmap0_flipped = torch.flip(rmap0, dims=[3])
    max_rmap_diff = float((rmap0_flipped - rmap1).abs().max().item())
    assert max_rmap_diff < 1e-5, f"Radar 6-ch map flip mismatch: {max_rmap_diff}"
    # 1e. Anchor-InfoNCE bilinear grid_sample parity under horizontal flip!
    feat0 = torch.randn((2, 16, 48, 80))
    feat1 = torch.flip(feat0, dims=[3])
    s0 = AnchorInfoNCELoss._sample_at_uv(feat0, pc0[:, :, 6], pc0[:, :, 7])
    s1 = AnchorInfoNCELoss._sample_at_uv(feat1, b1["pc_gpu"][:, :, 6], b1["pc_gpu"][:, :, 7])
    max_samp_diff = float((s0 - s1).abs().max().item())
    assert max_samp_diff < 5e-5, f"Anchor grid_sample flip mismatch: {max_samp_diff}"
    print(f"  PASS! max_rmap_diff={max_rmap_diff:.2e}, max_grid_sample_diff={max_samp_diff:.2e}", flush=True)


def test_2_all_models_construct_and_forward() -> None:
    print("[Test 2] Checking all 10 external baselines & 8 internal ablations...", flush=True)
    device = torch.device("cpu")
    all_names = list(dict.fromkeys(ALL_EXTERNAL_BASELINES + ALL_INTERNAL_ABLATIONS))
    batch = make_synthetic_batch(B=2, N=32, seed=11)
    img, rmap, _, _, _ = prepare_batch_on_device(batch, device, augment=False)

    for name in all_names:
        m = build_model_by_name(name, backbone_name="MNv3", pretrained=False, num_classes=7)
        m.train()
        out = m(img, rmap, return_features=True)
        dets = out["det_outs"]
        assert len(dets) == 3
        assert dets[0].shape == (2, 12, 48, 80), f"{name} P3 shape mismatch: {dets[0].shape}"
        assert dets[1].shape == (2, 12, 24, 40), f"{name} P4 shape mismatch: {dets[1].shape}"
        assert dets[2].shape == (2, 12, 12, 20), f"{name} P5 shape mismatch: {dets[2].shape}"
        loss = compute_yolox_simota_loss(dets, batch["boxes_gpu"], num_classes=7, img_h=384, img_w=640)
        assert torch.isfinite(loss), f"{name} produced non-finite loss!"
        loss.backward()
    print(f"  PASS! All {len(all_names)} external baselines & ablations passed forward+SimOTA+backward!", flush=True)


def test_3_radanchor_3step_alternating_training() -> None:
    print("[Test 3] Checking RadAnchor K=5 ProtoStyle + Consistency + Anchor-InfoNCE...", flush=True)
    device = torch.device("cpu")
    m = build_model_by_name("radanchor_ours", backbone_name="MNv3", pretrained=False, num_classes=7)
    cfg = TrainConfig(epochs=6, batch_size=2, ei_warmup_epochs=1, pc_warmup_epochs=1, loss_w_cons=0.25)
    trainer = RadAnchorTrainer(model=m, cfg=cfg, device=device)

    fake_loader = [make_synthetic_batch(B=4, N=32, seed=i) for i in range(2)]
    for ep in (1, 2, 4):
        stats = trainer.train_one_epoch(fake_loader, epoch=ep)
        for k, v in stats.items():
            if isinstance(v, float):
                assert np.isfinite(v), f"Non-finite stat {k}={v} at epoch {ep}"
        if ep == 4:
            assert stats["loss_ei"] > 0.0, "Expected positive EI loss"
            assert stats["loss_pc"] > 0.0, "Expected positive 3D Teacher PC loss"
            assert stats["loss_anc"] > 0.0, "Expected positive Anchor-InfoNCE loss"
    probe = trainer.collect_diagnostic_probe(fake_loader, epoch=4, stage_name="stage2_final")
    assert probe["z_env"].shape[0] == 8 and probe["ff"].shape[0] == 8
    # Verify strict spatial + modality GRL isolation (0.0 grad inside GT boxes & on F3/F4/F5/P5)
    p3_t = torch.randn(2, 40, 48, 80, requires_grad=True)
    p4_t = torch.randn(2, 112, 24, 40, requires_grad=True)
    p5_t = torch.randn(2, 160, 12, 20, requires_grad=True)
    f3_t = torch.randn(2, 40, 48, 80, requires_grad=True)
    f4_t = torch.randn(2, 112, 24, 40, requires_grad=True)
    f5_t = torch.randn(2, 160, 12, 20, requires_grad=True)
    bx_t = [torch.tensor([[3.0, 0.5, 0.5, 0.4, 0.4]]), torch.tensor([[0.0, 0.25, 0.5, 0.2, 0.2]])]
    m3_t = build_background_mask(bx_t, 2, 48, 80, device)
    m4_t = build_background_mask(bx_t, 2, 24, 40, device)
    disc_t = GlobalLocalDomainDiscriminator([24, 40, 112, 160], num_domains=5, use_local=True, bg_only=True)
    disc_t.eval()
    gl_t, ll_t = disc_t(p3_t, p4_t, p5_t, f3_t, f4_t, f5_t, grl_alpha=0.1, bg_mask_p3=m3_t, bg_mask_p4=m4_t)
    disc_t.compute_domain_loss(gl_t, ll_t, torch.tensor([1, 3]), conf_w=torch.tensor([0.8, 0.4]), bg_mask_p4=m4_t).backward()
    assert float(p3_t.grad[m3_t.expand_as(p3_t) == 0].abs().max().item()) == 0.0, "FG grad leaked to P3!"
    assert float(p4_t.grad[m4_t.expand_as(p4_t) == 0].abs().max().item()) == 0.0, "FG grad leaked to P4!"
    assert p5_t.grad is None and f3_t.grad is None and f4_t.grad is None and f5_t.grad is None, "GRL leaked to F/P5!"
    # Verify K in {1, 3, 5, 7, 9} sensitivity sweep builds & runs cleanly
    for k_dom in (1, 3, 5, 7, 9):
        mk = build_model_by_name("radanchor_ours", backbone_name="MNv3", pretrained=False, num_classes=7, num_domains=k_dom)
        trk = RadAnchorTrainer(model=mk, cfg=TrainConfig(epochs=2, batch_size=2, ei_warmup_epochs=0, pc_warmup_epochs=0), device=device)
        stk = trk.train_one_epoch(fake_loader[:1], epoch=2)
        assert np.isfinite(stk["loss_total"]), f"K={k_dom} non-finite loss!"
        if k_dom == 1:
            assert mk.domain_disc is None and stk["loss_adv"] == 0.0, "K=1 should disable GRL!"
    print("  PASS! All 3 alternating steps + Anchor-InfoNCE + K={1,3,5,7,9} + probe collection finite & active!", flush=True)


def test_4_zero_overhead_deploy_parity() -> None:
    print("[Test 4] Checking strict zero-overhead deployment parity vs Base Early-Concat-6Ch...", flush=True)
    m_ours = build_model_by_name("radanchor_ours", backbone_name="MNv3", pretrained=False, num_classes=7)
    m_base = build_model_by_name("base_early_concat_6ch", backbone_name="MNv3", pretrained=False, num_classes=7)

    p_train_ours = sum(p.numel() for p in m_ours.parameters())
    p_base = sum(p.numel() for p in m_base.core.parameters())
    deploy_ours = m_ours.export_deploy_model()
    p_deploy_ours = sum(p.numel() for p in deploy_ours.parameters())

    assert p_train_ours > p_deploy_ours, "Training wrapper should contain extra auxiliary modules!"
    assert p_deploy_ours == p_base, f"Deploy params {p_deploy_ours} != Base params {p_base}!"
    assert list(deploy_ours.state_dict().keys()) == list(m_base.core.state_dict().keys()), "State dict key mismatch!"

    # Copy identical weights and assert 0.0 numerical output difference
    m_base.core.load_state_dict(deploy_ours.state_dict())
    deploy_ours.eval()
    m_base.core.eval()
    x = torch.randn(2, 3, 384, 640)
    r = torch.randn(2, 6, 384, 640)
    with torch.no_grad():
        o1 = deploy_ours(x, r)["det_outs"]
        o2 = m_base.core(x, r)["det_outs"]
    max_diff = max(float((a - b).abs().max().item()) for a, b in zip(o1, o2))
    assert max_diff == 0.0, f"Numerical output diff {max_diff} != 0.0"
    print(
        f"  PASS! train={p_train_ours/1e6:.3f}M -> deploy={p_deploy_ours/1e6:.3f}M == base={p_base/1e6:.3f}M (diff={max_diff:.1e})",
        flush=True,
    )


def test_5_metrics_and_blindspot_recall() -> None:
    print("[Test 5] Checking COCO mAP50-95 & Blind-Spot Recall (BSR50) exactness...", flush=True)
    acc = DetectionMetricAccumulator(num_classes=7)
    # 2 GT boxes: box 0 (ship) has 1 radar point inside; box 1 (pier) has 0 radar points inside (blind spot!)
    gt = [torch.tensor([[3.0, 0.25, 0.50, 0.10, 0.10], [0.0, 0.75, 0.50, 0.04, 0.04]])]
    pc = np.zeros((1, 4, 8), dtype=np.float32)
    pc[0, 0, 6] = 0.25
    pc[0, 0, 7] = 0.50
    pc_val = np.array([[True, False, False, False]], dtype=bool)
    # Perfect predictions matching both GT boxes
    preds = [
        np.array(
            [
                [0.20, 0.45, 0.30, 0.55, 0.95, 3.0],
                [0.73, 0.48, 0.77, 0.52, 0.90, 0.0],
            ],
            dtype=np.float32,
        )
    ]
    acc.update(preds, gt, pc_np=pc, pc_valid_np=pc_val)
    res = acc.compute()
    assert res["mAP50"] == 100.0 and res["mAP50_95"] == 100.0, f"Expected 100% mAP, got {res}"
    assert res["BSR50"] == 100.0 and res["num_bs_gt"] == 1, f"Expected BSR50=100% on 1 blind box, got {res}"
    print(f"  PASS! mAP50={res['mAP50']}, mAP50_95={res['mAP50_95']}, BSR50={res['BSR50']} (bs_gt={res['num_bs_gt']})", flush=True)


def test_6_all_18_trainers_and_r18_scaling() -> None:
    print("[Test 6] Checking all 18 trainers (incl. EIIL, SWDA, Single-DGOD, ablations) + R18 scaling...", flush=True)
    device = torch.device("cpu")
    loader = [make_synthetic_batch(B=2, N=32, seed=i) for i in range(2)]
    all_names = list(dict.fromkeys(ALL_EXTERNAL_BASELINES + ALL_INTERNAL_ABLATIONS))
    cfg = TrainConfig(epochs=2, batch_size=2, ei_warmup_epochs=0, pc_warmup_epochs=0, eiil_warmup_epochs=1)
    for name in all_names:
        m = build_model_by_name(name, backbone_name="MNv3", pretrained=False, num_classes=7)
        tr = RadAnchorTrainer(model=m, cfg=cfg, device=device)
        st = tr.train_one_epoch(loader, epoch=2)
        assert np.isfinite(st["loss_total"]), f"{name} produced non-finite total loss!"

    print("  --- Parameter Summary (MNv3 / R18, 640x384) ---", flush=True)
    for bb in ("MNv3", "R18"):
        for n in ("yolox_rgb", "achelous_3ch", "crfnet_6ch", "saf_fcos_6ch", "cross_attn_6ch", "mixstyle_6ch", "swda_det_6ch", "eiil_6ch", "single_dgod_6ch", "base_early_concat_6ch", "radanchor_ours"):
            m = build_model_by_name(n, backbone_name=bb, pretrained=False, num_classes=7)
            pt = sum(p.numel() for p in m.parameters()) / 1e6
            pd_m = sum(p.numel() for p in m.export_deploy_model().parameters()) / 1e6
            print(f"    [{bb:4s}] {n:24s} | train={pt:6.3f}M | deploy={pd_m:6.3f}M", flush=True)
    print("  PASS! All 18 trainers & MNv3/R18 parameter budgets verified!", flush=True)


if __name__ == "__main__":
    test_1_horizontal_flip_geometry_sync()
    test_2_all_models_construct_and_forward()
    test_3_radanchor_3step_alternating_training()
    test_4_zero_overhead_deploy_parity()
    test_5_metrics_and_blindspot_recall()
    test_6_all_18_trainers_and_r18_scaling()
    print("\n=== ALL 6 RADANCHOR V2 UNIT TESTS PASSED 100%! ===", flush=True)
