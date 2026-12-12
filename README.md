# RadAnchor: Radar-Anchored Domain-Invariant Maritime Object Detection Under Single-Source Adverse Weather

Official implementation, leakage-controlled WaterScenes evaluation protocols, and full reproducible experimental logs for **RadAnchor** (*Bowen Yu, Liuyang Zhang, Asoke K. Nandi, and Ruqiang Yan*).

> **Reviewer Release Notice:** This repository provides the **complete PyTorch training/evaluation/export codebase**, the **leakage-controlled P2 & P3 WaterScenes split definitions**, and **all 131 archived per-run evaluation JSONs, training traces, curated CSV/Markdown tables, and five-platform latency benchmark logs** for full scientific verification. **Model checkpoint weights (`.pt`/`.pth`) and raw WaterScenes sensor data are intentionally omitted**; please download the official WaterScenes dataset from its authors ([WaterScenes](https://waterscenes.github.io/)).

<p align="center">
  <img src="assets/fig_framework.png" width="96%" alt="RadAnchor Framework Architecture"/>
</p>

---

## Highlights

1. **Temporal Leakage Audit & Leakage-Controlled Protocols (`splits/`):** Synchronized IMU timestamp auditing of WaterScenes reveals that **86.97%** of official test frames (P1) lie within 1 s of a training frame. We release two leakage-controlled evaluation splits:
   - **Protocol P2 (`fair-to-adverse OOD`):** 26,958 sunny daytime train / 7,686 sunny val / 3,820 disjoint sunny ID test / **15,656 unseen adverse-weather OOD test** frames (rain, overcast haze, snow, dim/night; median train–test gap `22.3 h`, `<1 s` overlap `0.01%`).
   - **Protocol P3 (`trip-disjoint`):** 164 train / 30 val / 41 test whole USV trips with **0.0% shared trips** and **0.00% `<60 s` overlap** across all 7 obstacle classes.
2. **Zero-Overhead Decoupled Architecture (`radanchor/`):** Three training-only physical regularizers—**OnlineEnvRouter** (unsupervised spherical environment discovery), **Zero-Parameter Tri-Regime Purification** (cross-domain ProtoStyle extrapolation + 15% optical blackout wake-up + 30% clean anchor), and **RadarTeacher3D + GroupNorm Anchor-InfoNCE**—are completely discarded prior to deployment (`export_deploy_model()`), adding **0 parameters and 0 FLOPs** at inference.
3. **Default Box-Only Supervision (Zero Manual 3D Point Labels):** By default, Module 3 projects 2D ground-truth boxes onto above-water radar returns ($z_w > -0.35\text{ m}$) to generate pseudo foreground point labels, maintaining strict 2D-box supervision parity with all external baselines while reducing cross-seed standard deviation by $3.2\times$.
4. **Architecture-Agnostic Plug-and-Play Transfer:** Attaching box-only RadAnchor to COCO-pretrained six-channel **YOLOv11-s** yields unanimous 5/5-seed gains (**`19.45 ± 0.34%` OOD mAP50-95**, $+1.31$, $p = 0.0082$) while exporting the exact unmodified `9.432M` graph (`9.48 ms / 105.5 FPS` on RTX 5090).

---

## Headline Experimental Results

All numbers below can be independently reproduced directly from the archived JSON logs in `results/runs_131/` by running `python scripts/verify_results.py`.

### Main Table III — Protocol P2 Unified 3-Seed Benchmark (MobileNetV3-Large, 640×384)

| Method | ID mAP50-95 | OOD mAP50-95 | OOD mAP50 | BSR50 (0-pt) | NonBSR50 ($\ge$1-pt) | $\mathrm{AP}_{\mathrm{S50}}$ | Paired $p$ (vs. Box) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base (6-Ch) | 55.34 ± 0.55 | 14.55 ± 0.22 | 25.79 ± 0.59 | 20.26 ± 1.48 | 35.22 ± 1.18 | 5.07 ± 0.92 | 0.0029 |
| YOLOX (RGB) | 55.98 ± 0.21 | 14.89 ± 0.23 | 26.83 ± 0.08 | 22.05 ± 0.60 | 36.02 ± 0.80 | 5.26 ± 0.34 | 0.0050 |
| Achelous (3-Ch) | 55.44 ± 0.25 | 15.03 ± 0.19 | 26.81 ± 0.78 | 20.26 ± 1.72 | 35.10 ± 0.71 | 4.97 ± 0.35 | 0.0040 |
| CRF-Net (BlackIn) | 55.11 ± 0.23 | 15.85 ± 0.42 | 28.79 ± 1.49 | 22.39 ± 2.85 | 38.07 ± 2.57 | 5.42 ± 0.45 | 0.0315 |
| SAF-FCOS | 55.51 ± 0.37 | 14.27 ± 0.11 | 25.12 ± 0.37 | 20.12 ± 0.98 | 34.50 ± 1.06 | 5.17 ± 1.63 | 0.0013 |
| MHCA-Fuse (P3–P5) | 56.00 ± 0.43 | 14.83 ± 0.44 | 25.78 ± 0.78 | 21.23 ± 0.86 | 35.60 ± 0.87 | 4.86 ± 0.41 | 0.0085 |
| MixStyle | 55.28 ± 0.36 | 15.51 ± 0.29 | 27.20 ± 0.72 | 22.37 ± 1.29 | 36.45 ± 1.14 | 6.28 ± 0.43 | 0.0043 |
| Single-DGOD | 55.48 ± 0.61 | 15.99 ± 0.26 | 28.24 ± 0.59 | 23.62 ± 1.31 | 37.87 ± 0.77 | 5.47 ± 0.13 | 0.0094 |
| PhysAug | 55.99 ± 0.49 | 15.71 ± 0.28 | 28.17 ± 0.20 | 26.67 ± 1.13 | 40.95 ± 0.61 | 6.25 ± 0.73 | 0.0036 |
| DivAlign | **56.49 ± 0.38** | **17.96 ± 0.53** | 31.35 ± 0.88 | **27.06 ± 1.98** | 40.94 ± 1.77 | **7.42 ± 0.58** | 0.288 (n.s.) |
| **RadAnchor (GT $\mathbf{y}_{\mathrm{pc}}$)** | 55.15 ± 0.33 | 17.21 ± 0.35 | 31.34 ± 0.62 | 25.89 ± 1.81 | 41.31 ± 1.52 | 6.95 ± 0.85 | 0.2240 |
| **RadAnchor (Box-Only, Default)** | 55.14 ± 0.27 | 17.53 ± 0.11 | **32.02 ± 0.68** | 26.01 ± 1.93 | **41.58 ± 2.14** | 7.19 ± 0.48 | — |

*In the extended 5-seed audit (`results/tables/Table_S14_5Seed_Significance_Audit.md`), RadAnchor (GT $\mathbf{y}_{\mathrm{pc}}$, `17.09 ± 0.30%`) significantly outperforms both CRF-Net (`15.94 ± 0.35%`, $p=0.0072$) and Single-DGOD (`15.96 ± 0.28%`, $p=0.00025$).*

### Main Table IV — Off-the-Shelf Reference Detectors & 5-Seed Plug-and-Play YOLOv11-s Transfer (Protocol P2)

| Detector | Params (M) | Pretraining | RTX 5090 (ms / FPS) | ID (50-95 / 50) | OOD mAP50-95 | OOD mAP50 | BSR50 | NonBSR50 | $\mathrm{AP}_{\mathrm{S50}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Achelous3T-S2 (Official, 3-Ch) | **5.297** | ImageNet (MobileViT) | 20.63 / 48.5 | 50.24 / 74.50 | 12.93 | 24.35 | 26.34 | 41.13 | 6.51 |
| FCOS-ResNet50-FPN (RGB) | 32.078 | COCO-80 Det. | 16.09 / 62.2 | 51.43 / 76.00 | 19.26 | 31.65 | 35.72 | **49.29** | 7.52 |
| YOLOv11-s (Official, RGB, 5-Seed) | 9.431 | COCO-80 Det. | 9.73 / 102.8 | 51.24 / 79.86 | 17.92 ± 0.58 | 30.04 ± 1.18 | 35.41 | 47.50 | 10.99 |
| YOLOv11-s + 6-Ch Radar (5-Seed) | 9.432 | COCO-80 Det. | 9.48 / 105.5 | 51.21 / 80.34 | 18.14 ± 0.28 | 30.52 ± 0.71 | 34.80 | 47.53 | 10.90 |
| **YOLOv11-s + 6-Ch + RadAnchor (Box-Only, 5-Seed)** | 9.432 | COCO-80 Det. | 9.48 / 105.5 | 51.58 / 80.17 | **19.45 ± 0.34** | 33.02 ± 0.79 | **36.87** | 48.26 | 11.84 |
| **RadAnchor-MNv3 (Box-Only, 3-Seed)** | 6.285 | ImageNet Cls. | 9.25 / 108.1 | 55.14 / 82.99 | 17.53 ± 0.11 | 32.02 ± 0.68 | 26.01 | 41.58 | 7.19 |
| **RadAnchor-R18 (GT $\mathbf{y}_{\mathrm{pc}}$, Seed 42)** | 16.844 | ImageNet Cls. | **6.94 / 144.1** | **55.71 / 83.90** | 18.58 | **33.09** | 30.63 | 46.24 | **11.94** |

*5-seed paired $t$-tests for `YOLOv11-s + 6-Ch + RadAnchor` vs. plain `YOLOv11-s + 6-Ch` (`results/tables/Table_S19_YOLOv11_5Seed_Audit.md`): OOD mAP50-95 $+1.31$ (5/5 seeds, $p=0.0082$), OOD mAP50 $+2.50$ (5/5, $p=0.0167$), strict mAP75 $+1.14$ (5/5, $p=0.0169$), and AR50-95 $+2.03$ (5/5, $p=0.0037$).*

---

## Repository Structure

```text
RadAnchor/
├── assets/
│   └── fig_framework.png                     # Framework overview diagram
├── radanchor/                                # PyTorch implementation
│   ├── data_pipeline.py                      # Synchronized 6-ch deconfounded radar + RGB pipeline
│   ├── losses_and_metrics.py                 # SimOTA, COCO 101-pt mAP, BSR50/NonBSR50, AP_S50
│   ├── trainer.py                            # Single-forward decoupled training & zero-overhead export
│   ├── run_experiment.py                     # Unified benchmark, ablations, K-sweep, P3/P1 runner
│   ├── run_native_sota_p2.py                 # Off-the-shelf reference & YOLOv11-s plug-and-play runner
│   ├── benchmark_deploy_efficiency.py        # Multi-GPU latency, GFLOPs, & export-parity profiler
│   ├── benchmark_local_low_compute.py        # Compute-constrained CPU / 30W GPU latency profiler
│   ├── build_fast_pc_det_cache.py            # Optional fast point-cloud & box cache builder
│   ├── build_image_640x384_zip.py            # Optional 640x384 image archive builder
│   ├── test_pipeline.py                      # Unit tests (geometry sync, export equivalence, modules)
│   └── models/
│       ├── detector_base.py                  # Module 0 core (MNv3/R18 + MultiScaleRCNet + ResFuse + PAFPN + YOLOX)
│       ├── radanchor_modules.py              # Modules 1-3 (OnlineEnvRouter, ProtoStyle, RadarTeacher3D + GN-InfoNCE)
│       ├── sdgod_2024_baselines.py           # PhysAug, DivAlign, and Box-Only pseudo point labeling
│       └── factory.py                        # Model registry for all 12 unified methods & 11 ablations
├── splits/                                   # Leakage-controlled WaterScenes frame-ID lists (plain text)
│   ├── protocol2_{train,val,test_id,test_ood}_*.txt
│   └── protocol3_{train,val,test}_trip.txt
├── scripts/
│   └── verify_results.py                     # One-command statistical audit of all 131 archived runs
└── results/                                  # Full verifiable outputs (zero weights)
    ├── tables/                               # CSV & Markdown tables (Main Tables III-IV & Supp Tables S10-S19)
    ├── hardware_benchmarks/                  # Raw 5-platform latency benchmark JSONs (CPU/GT1030/3090/5090/V100)
    └── runs_131/                             # All 131 per-run summary JSONs and 30-epoch trace CSVs
```

---

## Quick Start

### 1. Environment Setup
```bash
conda create -n radanchor python=3.10 -y
conda activate radanchor
pip install -r requirements.txt
```

### 2. Verify Code Integrity & Archived Results (No Dataset Required)
```bash
# Run unit tests (6-ch radar projection, synchronized flip, Modules 1-3, zero-overhead export)
python -m radanchor.test_pipeline

# Independently verify Tables III, IV, S14, and S19 directly from all 131 archived JSONs
python scripts/verify_results.py
```

### 3. Training on WaterScenes (Protocol P2 / P3 / P1)
Download the official [WaterScenes](https://waterscenes.github.io/) dataset into `DATA_ROOT`, then run:

```bash
# Default RadAnchor (Box-Only, zero manual 3D point labels, MobileNetV3-Large)
python -m radanchor.run_experiment \
    --protocol P2_sunny_to_adverse_ood \
    --model radanchor_box_only \
    --backbone MNv3 \
    --data_root /path/to/WaterScenes \
    --splits_dir ./splits \
    --epochs 30 --batch_size 64 --lr 1.4e-3 --seed 42 \
    --out_dir ./outputs

# Plug-and-play RadAnchor (Box-Only) on official COCO-pretrained YOLOv11-s + 6-Ch Radar
python -m radanchor.run_native_sota_p2 \
    --model native_yolo11s_6ch_radanchor_box \
    --data_root /path/to/WaterScenes \
    --splits_dir ./splits \
    --yolo11_pt /path/to/yolo11s.pt \
    --epochs 30 --batch_size 32 --lr 1e-3 --seed 42 \
    --out_dir ./outputs
```

### 4. Profile Zero-Overhead Deployment Efficiency
```bash
python -m radanchor.benchmark_deploy_efficiency --out_json ./outputs/deploy_bench.json
```

---

## License

This project is released under the [MIT License](LICENSE).
