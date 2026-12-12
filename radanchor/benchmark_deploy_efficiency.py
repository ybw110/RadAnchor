"""Deployment Efficiency Benchmark for RadAnchor V2 (Params, GFLOPs, FP32/FP16 Latency & FPS).

Measures exact zero-overhead deployment parity of `export_deploy_model()` against all external
literature baselines and `base_early_concat_6ch` at 640x384 on GPU using CUDA events.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from radanchor.models.factory import build_model_by_name


MODELS_TO_BENCH = [
    "yolox_rgb",
    "achelous_3ch",
    "crfnet_6ch",
    "saf_fcos_6ch",
    "cross_attn_6ch",
    "mixstyle_6ch",
    "swda_det_6ch",
    "eiil_6ch",
    "single_dgod_6ch",
    "base_early_concat_6ch",
    "radanchor_ours",
]


@torch.no_grad()
def measure_gflops(deploy_model: torch.nn.Module, img: torch.Tensor, rmap: torch.Tensor | None) -> float:
    with FlopCounterMode(display=False) as fc:
        deploy_model(img, rmap)
    return float(fc.get_total_flops()) / 1e9


@torch.no_grad()
def measure_latency_ms(
    deploy_model: torch.nn.Module,
    batch_size: int,
    use_radar: bool,
    radar_ch: int,
    device: torch.device,
    use_fp16: bool = False,
    warmup: int = 30,
    iters: int = 120,
) -> tuple[float, float]:
    img = torch.randn((batch_size, 3, 384, 640), device=device)
    rmap = torch.randn((batch_size, radar_ch, 384, 640), device=device) if use_radar else None

    ctx = torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_fp16)
    for _ in range(warmup):
        with ctx:
            deploy_model(img, rmap)
    torch.cuda.synchronize(device)

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        with ctx:
            deploy_model(img, rmap)
    end.record()
    torch.cuda.synchronize(device)

    total_ms = float(start.elapsed_time(end))
    ms_per_batch = total_ms / iters
    fps = (batch_size * 1000.0) / ms_per_batch
    return ms_per_batch, fps


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_json", type=str, required=True)
    parser.add_argument("--backbones", nargs="+", default=["MNv3", "R18"])
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(device) if torch.cuda.is_available() else "CPU"
    results = {"gpu": gpu_name, "resolution": "640x384", "entries": []}

    for bb in args.backbones:
        for name in MODELS_TO_BENCH:
            full_m = build_model_by_name(name, backbone_name=bb, pretrained=False, num_classes=7)
            train_params_m = sum(p.numel() for p in full_m.parameters()) / 1e6
            deploy_m = full_m.export_deploy_model().to(device).eval()
            deploy_params_m = sum(p.numel() for p in deploy_m.parameters()) / 1e6

            use_radar = full_m.spec.radar_in_ch > 0
            radar_ch = max(1, full_m.spec.radar_in_ch)
            img1 = torch.randn((1, 3, 384, 640), device=device)
            rmap1 = torch.randn((1, radar_ch, 384, 640), device=device) if use_radar else None
            gflops = measure_gflops(deploy_m, img1, rmap1)

            entry = {
                "backbone": bb,
                "model": name,
                "train_params_M": round(train_params_m, 3),
                "deploy_params_M": round(deploy_params_m, 3),
                "gflops_640x384": round(gflops, 3),
            }
            if torch.cuda.is_available():
                ms1_fp32, fps1_fp32 = measure_latency_ms(deploy_m, 1, use_radar, radar_ch, device, use_fp16=False)
                ms1_fp16, fps1_fp16 = measure_latency_ms(deploy_m, 1, use_radar, radar_ch, device, use_fp16=True)
                ms16_fp16, fps16_fp16 = measure_latency_ms(deploy_m, 16, use_radar, radar_ch, device, use_fp16=True)
                entry.update({
                    "bs1_fp32_ms": round(ms1_fp32, 2),
                    "bs1_fp32_fps": round(fps1_fp32, 1),
                    "bs1_fp16_ms": round(ms1_fp16, 2),
                    "bs1_fp16_fps": round(fps1_fp16, 1),
                    "bs16_fp16_ms_per_img": round(ms16_fp16 / 16.0, 2),
                    "bs16_fp16_fps": round(fps16_fp16, 1),
                })
            results["entries"].append(entry)
            print(
                f"[{bb:4s}] {name:24s} | train={entry['train_params_M']:6.3f}M | deploy={entry['deploy_params_M']:6.3f}M "
                f"| GFLOPs={entry['gflops_640x384']:6.3f} | BS1 FP32={entry.get('bs1_fp32_ms', -1):5.2f}ms "
                f"({entry.get('bs1_fp32_fps', -1):5.1f} FPS) | BS1 FP16={entry.get('bs1_fp16_ms', -1):5.2f}ms "
                f"({entry.get('bs1_fp16_fps', -1):5.1f} FPS) | BS16 FP16={entry.get('bs16_fp16_fps', -1):6.1f} FPS",
                flush=True,
            )

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved deployment efficiency benchmark to {out_path}")


if __name__ == "__main__":
    main()
