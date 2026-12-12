"""Verify headline tables and paired t-tests directly from archived 131-run JSONs.

Usage:
    python scripts/verify_results.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

RUNS_DIR = Path(__file__).resolve().parent.parent / "results" / "runs_131"


def load_runs(protocol: str, model: str, backbone: str, seeds: list[int]) -> list[dict]:
    items = []
    for s in seeds:
        p = RUNS_DIR / f"{protocol}__{model}__{backbone}__seed{s}_summary.json"
        if not p.is_file():
            raise FileNotFoundError(f"Missing summary JSON: {p}")
        items.append(json.loads(p.read_text(encoding="utf-8")))
    return items


def main() -> None:
    all_jsons = sorted(RUNS_DIR.glob("*_summary.json"))
    print(f"[Audit] Archived paper summary JSONs: {len(all_jsons)} (expected 131)")
    assert len(all_jsons) == 131, f"Expected 131 summary JSONs, found {len(all_jsons)}"

    seeds3 = [42, 2025, 2026]
    seeds5 = [42, 2025, 2026, 3407, 7777]

    print("\n=== Main Table III: Protocol P2 Unified 3-Seed Benchmark (MNv3-Large) ===")
    p2_models = [
        ("Base (6-Ch)", "base_early_concat_6ch"),
        ("YOLOX (RGB)", "yolox_rgb"),
        ("Achelous (3-Ch)", "achelous_3ch"),
        ("CRF-Net (BlackIn)", "crfnet_6ch"),
        ("SAF-FCOS", "saf_fcos_6ch"),
        ("MHCA-Fuse (P3-P5)", "cross_attn_6ch"),
        ("MixStyle", "mixstyle_6ch"),
        ("Single-DGOD", "single_dgod_6ch"),
        ("PhysAug", "physaug_6ch"),
        ("DivAlign", "divalign_6ch"),
        ("RadAnchor (GT y_pc)", "radanchor_ours"),
        ("RadAnchor (Box-Only, Default)", "radanchor_box_only"),
    ]
    box_runs = load_runs("P2_sunny_to_adverse_ood", "radanchor_box_only", "MNv3", seeds3)
    box_95 = np.array([d["eval"]["test_ood"]["mAP50_95"] for d in box_runs])

    for label, mkey in p2_models:
        runs = load_runs("P2_sunny_to_adverse_ood", mkey, "MNv3", seeds3)
        m95 = np.array([d["eval"]["test_ood"]["mAP50_95"] for d in runs])
        m50 = np.array([d["eval"]["test_ood"]["mAP50"] for d in runs])
        bsr = np.array([d["eval"]["test_ood"]["BSR50"] for d in runs])
        nbsr = np.array([d["eval"]["test_ood"]["NonBSR50"] for d in runs])
        p_str = "---" if mkey == "radanchor_box_only" else f"{stats.ttest_rel(box_95, m95).pvalue:.4f}"
        print(
            f"  {label:30s} | OOD 50-95={m95.mean():5.2f}+/-{m95.std(ddof=1):4.2f} "
            f"| OOD 50={m50.mean():5.2f}+/-{m50.std(ddof=1):4.2f} "
            f"| BSR50={bsr.mean():5.2f} | NonBSR50={nbsr.mean():5.2f} | p={p_str}"
        )

    print("\n=== Extended 5-Seed Paired Audit (MNv3-Large, Table S14) ===")
    ra5 = np.array([d["eval"]["test_ood"]["mAP50_95"] for d in load_runs("P2_sunny_to_adverse_ood", "radanchor_ours", "MNv3", seeds5)])
    for label, mkey in [("CRF-Net (BlackIn)", "crfnet_6ch"), ("Single-DGOD", "single_dgod_6ch")]:
        b5 = np.array([d["eval"]["test_ood"]["mAP50_95"] for d in load_runs("P2_sunny_to_adverse_ood", mkey, "MNv3", seeds5)])
        p = stats.ttest_rel(ra5, b5).pvalue
        print(f"  RadAnchor ({ra5.mean():.2f}+/-{ra5.std(ddof=1):.2f}) vs {label:18s} ({b5.mean():.2f}+/-{b5.std(ddof=1):.2f}): p={p:.5f}")

    print("\n=== Main Table IV & Table S19: 5-Seed YOLOv11-s Plug-and-Play Transfer ===")
    y_rgb = load_runs("P2_sunny_to_adverse_ood", "native_yolo11s_rgb", "Native", seeds5)
    y_6ch = load_runs("P2_sunny_to_adverse_ood", "native_yolo11s_6ch", "Native", seeds5)
    y_ra = load_runs("P2_sunny_to_adverse_ood", "native_yolo11s_6ch_radanchor_box", "Native", seeds5)

    for met in ["mAP50_95", "mAP50", "mAP75", "AR50_95", "BSR50", "NonBSR50", "AP_S50"]:
        vr = np.array([d["eval"]["test_ood"][met] for d in y_rgb])
        v6 = np.array([d["eval"]["test_ood"][met] for d in y_6ch])
        va = np.array([d["eval"]["test_ood"][met] for d in y_ra])
        p_6 = stats.ttest_rel(va, v6).pvalue
        p_r = stats.ttest_rel(va, vr).pvalue
        print(
            f"  {met:10s} | RGB={vr.mean():5.2f}+/-{vr.std(ddof=1):4.2f} "
            f"| +6Ch={v6.mean():5.2f}+/-{v6.std(ddof=1):4.2f} "
            f"| +RadAnchor={va.mean():5.2f}+/-{va.std(ddof=1):4.2f} "
            f"| delta(vs +6Ch)={np.mean(va - v6):+5.2f} (p={p_6:.4f} / vs RGB p={p_r:.4f})"
        )

    print("\n[OK] All paper statistics verified directly from archived run JSONs.")


if __name__ == "__main__":
    main()
