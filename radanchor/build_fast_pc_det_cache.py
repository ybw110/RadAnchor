"""Build Compact Detection-Only 54,120-Frame Cache (`fast_meta_pc_imu_det.pt`, ~320 MB).

Packs CSR 4D radar point clouds (deconfounded z_w, float16), point labels (uint8),
IMU angular velocities (float32), and 2D YOLO GT boxes (float32) across all 54,120 frames.
Eliminates 108,240 pandas.read_csv calls per epoch and enables ~2.3 GB total upload to remote servers!
"""

from __future__ import annotations

import argparse
import io
import os
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def _worker_chunk(
    args: tuple[str, list[str]]
) -> tuple[list[str], list[np.ndarray], list[np.ndarray], np.ndarray, list[np.ndarray]]:
    data_root_s, keys = args
    root = Path(data_root_s)

    z_rad = zipfile.ZipFile(root / "radar.zip", "r")
    z_imu = zipfile.ZipFile(root / "imu.zip", "r")
    z_det = zipfile.ZipFile(root / "detection.zip", "r")

    def build_idx(zf: zipfile.ZipFile, suf: str, sub: str = "") -> dict[str, str]:
        d = {}
        for n in zf.namelist():
            if n.endswith(suf) and (not sub or sub in n):
                d[os.path.splitext(os.path.basename(n))[0]] = n
        return d

    idx_rad = build_idx(z_rad, ".csv")
    idx_imu = build_idx(z_imu, ".csv")
    idx_det = build_idx(z_det, ".txt", "/yolo/")

    pc_list: list[np.ndarray] = []
    lbl_list: list[np.ndarray] = []
    imu_arr = np.zeros((len(keys), 3), dtype=np.float32)
    box_list: list[np.ndarray] = []

    for i, k in enumerate(keys):
        # 1. Radar PC (keep up to 512 points, deconfounded z_w)
        m_r = idx_rad.get(k)
        pts_f16 = np.zeros((0, 8), dtype=np.float16)
        lbl_u8 = np.zeros((0,), dtype=np.uint8)
        if m_r is not None:
            b_r = z_rad.read(m_r)
            if len(b_r) > 60:
                dfr = pd.read_csv(io.BytesIO(b_r), engine="c")
                if len(dfr) > 0:
                    ch_all = dfr["comp_height"].to_numpy(dtype=np.float32)
                    h_off = float(np.median(ch_all)) if (len(ch_all) > 10 and float(np.median(ch_all)) < -1.5) else 0.0
                    zw = ch_all - h_off
                    pts = np.stack(
                        [
                            dfr["x"].to_numpy(dtype=np.float32) / 100.0,
                            dfr["y"].to_numpy(dtype=np.float32) / 50.0,
                            zw / 10.0,
                            dfr["comp_velocity"].to_numpy(dtype=np.float32) / 5.0,
                            (dfr["power"].to_numpy(dtype=np.float32) - 10.0) / 15.0,
                            dfr["range"].to_numpy(dtype=np.float32) / 200.0,
                            np.clip(dfr["u"].to_numpy(dtype=np.float32) / 1920.0, 0.0, 1.0),
                            np.clip(dfr["v"].to_numpy(dtype=np.float32) / 1080.0, 0.0, 1.0),
                        ],
                        axis=-1,
                    )[:512]
                    raw_y = dfr["label"].to_numpy(dtype=np.int64)[:512]
                    mapped_y = np.where(raw_y < 0, 0, np.clip(raw_y + 1, 1, 7)).astype(np.uint8)
                    pts_f16 = np.clip(pts, -20.0, 20.0).astype(np.float16)
                    lbl_u8 = mapped_y
        pc_list.append(pts_f16)
        lbl_list.append(lbl_u8)

        # 2. IMU
        m_i = idx_imu.get(k)
        if m_i is not None:
            b_i = z_imu.read(m_i)
            if len(b_i) > 20:
                dfi = pd.read_csv(io.BytesIO(b_i), engine="c")
                if len(dfi) > 0 and {"angular_velocity_x", "angular_velocity_y", "angular_velocity_z"}.issubset(dfi.columns):
                    imu_arr[i] = dfi.loc[0, ["angular_velocity_x", "angular_velocity_y", "angular_velocity_z"]].to_numpy(dtype=np.float32)

        # 3. YOLO 2D GT boxes
        m_d = idx_det.get(k)
        bxs = []
        if m_d is not None:
            txt = z_det.read(m_d).decode("utf-8", errors="ignore")
            for line in txt.splitlines():
                ps = line.split()
                if len(ps) >= 5:
                    bxs.append([float(ps[0]), float(ps[1]), float(ps[2]), float(ps[3]), float(ps[4])])
        box_list.append(np.array(bxs, dtype=np.float32) if bxs else np.zeros((0, 5), dtype=np.float32))

    for zf in (z_rad, z_imu, z_det):
        zf.close()
    return keys, pc_list, lbl_list, imu_arr, box_list


def main() -> None:
    parser = argparse.ArgumentParser(description="Build fast_meta_pc_imu_det.pt for 54,120 frames")
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--splits_dir", type=str, required=True)
    parser.add_argument("--out_path", type=str, default=None)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    t0 = time.time()
    root = Path(args.data_root)
    phys_df = pd.read_csv(Path(args.splits_dir) / "waterscenes_54120_frame_physics.csv", dtype={"frame_key": str})
    all_keys = phys_df["frame_key"].tolist()
    print(f"[INFO] Building fast 54k PC+Det cache for {len(all_keys):,} frames ({args.workers} workers)...", flush=True)

    chunk = 900
    tasks = [(str(root), all_keys[i : i + chunk]) for i in range(0, len(all_keys), chunk)]

    ordered_keys: list[str] = []
    all_pcs: list[np.ndarray] = []
    all_lbls: list[np.ndarray] = []
    all_imus: list[np.ndarray] = []
    all_boxes: list[np.ndarray] = []

    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for k_c, pc_c, lbl_c, imu_c, box_c in ex.map(_worker_chunk, tasks):
            ordered_keys.extend(k_c)
            all_pcs.extend(pc_c)
            all_lbls.extend(lbl_c)
            all_imus.append(imu_c)
            all_boxes.extend(box_c)
            done += len(k_c)
            if done % 9000 == 0 or done == len(all_keys):
                print(f"  [{done:5d}/{len(all_keys):5d}] elapsed={time.time() - t0:.1f}s", flush=True)

    pc_lens = np.array([len(x) for x in all_pcs], dtype=np.int32)
    pc_offsets = np.zeros(len(all_pcs) + 1, dtype=np.int64)
    np.cumsum(pc_lens, out=pc_offsets[1:])
    pc_cat = np.concatenate(all_pcs, axis=0) if pc_offsets[-1] > 0 else np.zeros((0, 8), dtype=np.float16)
    lbl_cat = np.concatenate(all_lbls, axis=0) if pc_offsets[-1] > 0 else np.zeros((0,), dtype=np.uint8)

    box_lens = np.array([len(x) for x in all_boxes], dtype=np.int32)
    box_offsets = np.zeros(len(all_boxes) + 1, dtype=np.int64)
    np.cumsum(box_lens, out=box_offsets[1:])
    box_cat = np.concatenate(all_boxes, axis=0) if box_offsets[-1] > 0 else np.zeros((0, 5), dtype=np.float32)

    imu_cat = np.concatenate(all_imus, axis=0)
    key_to_idx = {k: idx for idx, k in enumerate(ordered_keys)}

    pt_path = Path(args.out_path) if args.out_path else (root / "fast_meta_pc_imu_det.pt")
    torch.save(
        {
            "key_to_idx": key_to_idx,
            "pc_data": torch.from_numpy(pc_cat),
            "pc_labels": torch.from_numpy(lbl_cat),
            "pc_offsets": torch.from_numpy(pc_offsets),
            "imu_data": torch.from_numpy(imu_cat),
            "box_data": torch.from_numpy(box_cat),
            "box_offsets": torch.from_numpy(box_offsets),
        },
        pt_path,
    )
    print(f"[DONE] Saved {pt_path} ({pt_path.stat().st_size / 1048576:.1f} MB) in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
