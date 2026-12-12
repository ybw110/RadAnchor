"""Local Low-Compute Hardware Deployment Benchmark (Interleaved 5-Round Median Timing).

Measures BS=1 FP32 inference latency and throughput of exported zero-overhead Module 0
detectors on local low-power hardware (NVIDIA GeForce GT 1030 30W GPU and Intel Core
i5-12400F CPU) using interleaved multi-round median timing to eliminate thermal clock drift.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from radanchor.models.factory import build_model_by_name


# Structurally distinct deployed cores + exported RadAnchor (bitwise identical to Base)
MODELS_LOCAL = [
    ("yolox_rgb", "YOLOX (RGB)"),
    ("achelous_3ch", "Achelous (3-Ch)"),
    ("base_early_concat_6ch", "Base (6-Ch)"),
    ("radanchor_ours", "RadAnchor (Ours)"),
    ("saf_fcos_6ch", "SAF-FCOS"),
    ("cross_attn_6ch", "MHCA-Fuse (P3-P5)"),
]


@torch.inference_mode()
def bench_cuda_once(model: torch.nn.Module, use_radar: bool, radar_ch: int, device: torch.device, warmup: int = 12, iters: int = 40) -> float:
    img = torch.randn((1, 3, 384, 640), device=device)
    rmap = torch.randn((1, radar_ch, 384, 640), device=device) if use_radar else None
    for _ in range(warmup):
        model(img, rmap)
    torch.cuda.synchronize(device)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        model(img, rmap)
    end.record()
    torch.cuda.synchronize(device)
    return float(start.elapsed_time(end)) / iters


@torch.inference_mode()
def bench_cpu_once(model: torch.nn.Module, use_radar: bool, radar_ch: int, num_threads: int = 6, warmup: int = 4, iters: int = 12) -> float:
    torch.set_num_threads(num_threads)
    img = torch.randn((1, 3, 384, 640), device="cpu")
    rmap = torch.randn((1, radar_ch, 384, 640), device="cpu") if use_radar else None
    for _ in range(warmup):
        model(img, rmap)
    t0 = time.perf_counter()
    for _ in range(iters):
        model(img, rmap)
    return (time.perf_counter() - t0) * 1000.0 / iters


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_json", type=str, required=True)
    parser.add_argument("--backbones", nargs="+", default=["MNv3", "R18"])
    parser.add_argument("--cpu_threads", type=int, default=6)
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()

    has_cuda = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if has_cuda else "None"
    cpu_name = "Intel Core i5-12400F" if "Family 6 Model 151" in (platform.processor() or "") else (platform.processor() or "x86_64 CPU")

    results = {
        "cpu": cpu_name,
        "cpu_threads": args.cpu_threads,
        "low_power_gpu": gpu_name,
        "low_power_gpu_tdp_w": 30 if "1030" in gpu_name else None,
        "resolution": "640x384",
        "protocol": f"Interleaved {args.rounds}-round median (BS=1 FP32, torch.inference_mode)",
        "entries": [],
    }
    print(f"Interleaved {args.rounds}-round median benchmark | GPU: {gpu_name} | CPU: {cpu_name} ({args.cpu_threads}T)", flush=True)

    for bb in args.backbones:
        # Build all exported deployment models once
        built = []
        for model_key, disp_name in MODELS_LOCAL:
            full_m = build_model_by_name(model_key, backbone_name=bb, pretrained=False, num_classes=7)
            deploy_m = full_m.export_deploy_model().eval()
            deploy_params_m = round(sum(p.numel() for p in deploy_m.parameters()) / 1e6, 3)
            use_radar = full_m.spec.radar_in_ch > 0
            radar_ch = max(1, full_m.spec.radar_in_ch)
            built.append((model_key, disp_name, deploy_m, deploy_params_m, use_radar, radar_ch))

        gpu_samples: dict[str, list[float]] = {k: [] for k, *_ in built}
        cpu_samples: dict[str, list[float]] = {k: [] for k, *_ in built}

        # Interleaved GPU rounds (with short cooldown so boost clocks stay identical across models)
        if has_cuda:
            device = torch.device("cuda:0")
            for r in range(args.rounds):
                order = built if (r % 2 == 0) else list(reversed(built))
                for model_key, _, dm, _, use_radar, radar_ch in order:
                    dm_gpu = dm.to(device)
                    ms = bench_cuda_once(dm_gpu, use_radar, radar_ch, device)
                    gpu_samples[model_key].append(ms)
                    dm_gpu.to("cpu")
                    torch.cuda.empty_cache()
                time.sleep(1.5)

        # Interleaved CPU rounds
        for r in range(args.rounds):
            order = built if (r % 2 == 0) else list(reversed(built))
            for model_key, _, dm, _, use_radar, radar_ch in order:
                ms = bench_cpu_once(dm, use_radar, radar_ch, num_threads=args.cpu_threads)
                cpu_samples[model_key].append(ms)
            time.sleep(0.5)

        for model_key, disp_name, _, deploy_params_m, _, _ in built:
            entry = {
                "backbone": bb,
                "model": model_key,
                "display_name": disp_name,
                "deploy_params_M": deploy_params_m,
            }
            if has_cuda:
                g_med = statistics.median(gpu_samples[model_key])
                g_iqr = max(gpu_samples[model_key]) - min(gpu_samples[model_key])
                entry["gpu_bs1_fp32_ms"] = round(g_med, 2)
                entry["gpu_bs1_fp32_fps"] = round(1000.0 / g_med, 2)
                entry["gpu_ms_range"] = round(g_iqr, 2)
            c_med = statistics.median(cpu_samples[model_key])
            entry["cpu_bs1_fp32_ms"] = round(c_med, 2)
            entry["cpu_bs1_fp32_fps"] = round(1000.0 / c_med, 2)
            results["entries"].append(entry)
            print(
                f"[{bb:4s}] {disp_name:20s} | {deploy_params_m:6.3f}M | "
                f"GT1030(30W): {entry.get('gpu_bs1_fp32_ms', -1):6.2f} ms ({entry.get('gpu_bs1_fp32_fps', -1):5.2f} FPS) | "
                f"CPU({args.cpu_threads}T): {entry['cpu_bs1_fp32_ms']:6.2f} ms ({entry['cpu_bs1_fp32_fps']:5.2f} FPS)",
                flush=True,
            )

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved clean interleaved low-compute benchmark to {out_path}")


if __name__ == "__main__":
    main()
