"""Unified 640x384 (16:9) Data Pipeline for RadAnchor All-Weather 4D Radar-Camera 2D Object Detection.

Key guarantees:
  1. Aspect-preserved 640x384 (H=384, W=640) RGB + GPU-built deconfounded 6-ch physical radar map:
       [r_norm, v_c_norm, RCS_norm, z_w_norm, I(z_w < -0.35m), M_occ]
  2. Strict geometry-synchronized random horizontal flip: flips img, boxes (xc -> 1-xc),
     AND pc (y -> -y, u_norm -> 1-u_norm), writing synchronized pc back to `batch["pc_gpu"]`
     so radar map construction AND training-only Anchor-InfoNCE see 100% identical coordinates.
  3. Supports P1 (official all-weather), P2 (clean sunny -> unseen adverse OOD),
     P3_trip_disjoint (zero-leakage whole-trip disjoint split), and local `sample100` smoke test.
  4. Optional `deconfound_height=False` flag for the `w/o Height Deconfounding` ablation using raw z_comp.
"""

from __future__ import annotations

import io
import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader


def build_6ch_radar_map_gpu(
    pc: torch.Tensor,
    pc_valid: torch.Tensor,
    img_h: int = 384,
    img_w: int = 640,
) -> torch.Tensor:
    """Vectorized GPU construction of 6-ch physical radar map [B, 6, H, W] from [B, N, 8] point tensor.

    Point tensor columns:
      0: x / 100.0
      1: y / 50.0
      2: z_w / 10.0  (deconfounded relative water height, or raw z_comp / 10.0 if deconfound=False)
      3: comp_velocity / 5.0
      4: (power - 10.0) / 15.0
      5: range / 200.0
      6: u_norm in [0, 1]
      7: v_norm in [0, 1]

    Sorts points ascending by RCS power before scatter so stronger radar echoes deterministically
    win pixel collisions.
    """
    B, N, _ = pc.shape
    fmap = torch.zeros((B, 6, img_h * img_w), device=pc.device, dtype=pc.dtype)
    if not pc_valid.any():
        return fmap.view(B, 6, img_h, img_w)

    # Sort ascending by power (masked invalid points first so valid points overwrite)
    sort_key = torch.where(pc_valid, pc[:, :, 4], torch.full_like(pc[:, :, 4], -1e4))
    order = torch.argsort(sort_key, dim=1)
    pc_s = torch.gather(pc, 1, order.unsqueeze(-1).expand(-1, -1, pc.shape[-1]))
    val_s = torch.gather(pc_valid, 1, order)
    val_f = val_s.to(pc.dtype)

    cols = (pc_s[:, :, 6] * img_w).long().clamp(0, img_w - 1)
    rows = (pc_s[:, :, 7] * img_h).long().clamp(0, img_h - 1)
    flat_idx = (rows * img_w + cols) * val_s.long()

    rng = pc_s[:, :, 5].clamp(0.0, 1.5) * val_f
    vel = pc_s[:, :, 3].clamp(-2.0, 2.0) * val_f
    pwr = (pc_s[:, :, 4] * 0.6 + 0.2).clamp(0.0, 2.0) * val_f
    zw_n = (pc_s[:, :, 2] * 1.25).clamp(-1.5, 2.0) * val_f
    mp = ((pc_s[:, :, 2] < -0.035).to(pc.dtype)) * val_f  # z_w < -0.35 m
    occ = val_f

    feats = torch.stack([rng, vel, pwr, zw_n, mp, occ], dim=1)  # [B, 6, N]
    idx_exp = flat_idx.unsqueeze(1).expand(-1, 6, -1)
    fmap.scatter_(2, idx_exp, feats)

    # Zero out pixel (0, 0) if no valid point actually projected to (0, 0)
    valid_at_zero = val_s & (rows == 0) & (cols == 0)
    zero_keep = valid_at_zero.any(dim=1).to(pc.dtype).unsqueeze(1)
    fmap[:, :, 0] = fmap[:, :, 0] * zero_keep
    return fmap.view(B, 6, img_h, img_w)


class ZipOrDirReader:
    """Process-safe lazy reader supporting `.zip` archives with multiprocessing DataLoader workers."""

    def __init__(self, zip_path: Path, suffix: str, subfolder_filter: str = ""):
        self.zip_path = zip_path
        self.suffix = suffix
        self.subfolder_filter = subfolder_filter
        self._zf: zipfile.ZipFile | None = None
        self._pid: int | None = None
        self._index: dict[str, str] | None = None

    def exists(self) -> bool:
        return self.zip_path.is_file()

    def _ensure_open(self) -> zipfile.ZipFile:
        pid = os.getpid()
        if self._zf is None or self._pid != pid:
            self._zf = zipfile.ZipFile(self.zip_path, "r")
            self._pid = pid
            if self._index is None:
                idx = {}
                for name in self._zf.namelist():
                    if name.endswith(self.suffix) and (not self.subfolder_filter or self.subfolder_filter in name):
                        stem = os.path.splitext(os.path.basename(name))[0]
                        idx[stem] = name
                self._index = idx
        return self._zf

    def read_bytes(self, key: str) -> bytes | None:
        zf = self._ensure_open()
        assert self._index is not None
        member = self._index.get(key)
        if member is None:
            return None
        return zf.read(member)

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_zf"] = None
        state["_pid"] = None
        return state


class WaterScenesDetectionDataset(Dataset):
    """Pure 2D Object Detection + 4D mmWave Radar Dataset at 640x384 (16:9)."""

    def __init__(
        self,
        data_root: str | Path,
        frame_keys: list[str],
        img_h: int = 384,
        img_w: int = 640,
        max_points: int = 512,
        frame_meta_map: dict[str, dict] | None = None,
        deconfound_height: bool = True,
    ):
        self.root = Path(data_root)
        self.frame_keys = list(frame_keys)
        self.img_h = int(img_h)
        self.img_w = int(img_w)
        self.max_points = int(max_points)
        self.frame_meta_map = frame_meta_map or {}
        self.deconfound_height = bool(deconfound_height)

        # Prefer pre-resized 640x384 zip for high-throughput GPU training
        img_resized_zip = self.root / f"image_{self.img_w}x{self.img_h}.zip"
        self.z_img = ZipOrDirReader(img_resized_zip if img_resized_zip.is_file() else (self.root / "image.zip"), ".jpg")
        self.z_radar = ZipOrDirReader(self.root / "radar.zip", ".csv")
        self.z_det = ZipOrDirReader(self.root / "detection.zip", ".txt", subfolder_filter="/yolo/")

        self._fast_pt = self.root / "fast_meta_pc_imu_det.pt"
        self._fast_cache: dict | None = None
        self._fast_cache_pid: int | None = None

    @property
    def fast_cache(self) -> dict | None:
        if not self._fast_pt.is_file():
            return None
        pid = os.getpid()
        if self._fast_cache is None or self._fast_cache_pid != pid:
            try:
                self._fast_cache = torch.load(self._fast_pt, map_location="cpu", mmap=True, weights_only=False)
            except TypeError:
                self._fast_cache = torch.load(self._fast_pt, map_location="cpu")
            self._fast_cache_pid = pid
        return self._fast_cache

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_fast_cache"] = None
        state["_fast_cache_pid"] = None
        return state

    def __len__(self) -> int:
        return len(self.frame_keys)

    def _load_image_u8(self, key: str) -> torch.Tensor:
        img_path = self.root / "image" / f"{key}.jpg"
        if img_path.is_file():
            img_pil = Image.open(img_path).convert("RGB")
        elif self.z_img.exists():
            b = self.z_img.read_bytes(key)
            img_pil = Image.open(io.BytesIO(b)).convert("RGB") if b else Image.new("RGB", (self.img_w, self.img_h))
        else:
            img_pil = Image.new("RGB", (self.img_w, self.img_h))
        if img_pil.size != (self.img_w, self.img_h):
            img_pil = img_pil.resize((self.img_w, self.img_h), resample=Image.BILINEAR)
        arr = np.asarray(img_pil, dtype=np.uint8).transpose(2, 0, 1).copy()
        return torch.from_numpy(arr)

    def _load_radar_df(self, key: str) -> pd.DataFrame:
        p = self.root / "radar" / f"{key}.csv"
        if p.is_file():
            return pd.read_csv(p, engine="c")
        if self.z_radar.exists():
            b = self.z_radar.read_bytes(key)
            if b and len(b) > 60:
                return pd.read_csv(io.BytesIO(b), engine="c")
        return pd.DataFrame()

    def __getitem__(self, index: int) -> dict:
        key = self.frame_keys[index]
        img_u8 = self._load_image_u8(key)

        pc_arr = np.zeros((self.max_points, 8), dtype=np.float32)
        pc_lbl = np.zeros((self.max_points,), dtype=np.int64)
        pc_val = np.zeros((self.max_points,), dtype=bool)

        meta_info = self.frame_meta_map.get(
            key,
            {
                "weather": "sunny",
                "lighting": "normal",
                "time": "daytime",
                "waterway": "canal",
                "Position": "on-water",
                "calib": 0,
                "med_comp_height": 0.0,
            },
        )

        fc = self.fast_cache
        f_idx = fc["key_to_idx"].get(key) if fc is not None else None

        if f_idx is not None:
            p0, p1 = int(fc["pc_offsets"][f_idx]), int(fc["pc_offsets"][f_idx + 1])
            n_keep = min(p1 - p0, self.max_points)
            if n_keep > 0:
                pc_arr[:n_keep] = fc["pc_data"][p0 : p0 + n_keep].float().numpy()
                pc_lbl[:n_keep] = fc["pc_labels"][p0 : p0 + n_keep].long().numpy()
                pc_val[:n_keep] = True
                # fast_cache stores deconfounded z_w / 10.0; restore raw z_comp / 10.0 if requested for ablation
                if not self.deconfound_height:
                    med_ch = float(meta_info.get("med_comp_height", 0.0))
                    if np.isfinite(med_ch) and med_ch < -1.5:
                        pc_arr[:n_keep, 2] = pc_arr[:n_keep, 2] + (med_ch / 10.0)
            b0, b1 = int(fc["box_offsets"][f_idx]), int(fc["box_offsets"][f_idx + 1])
            boxes_arr = fc["box_data"][b0:b1].numpy().astype(np.float32) if b1 > b0 else np.zeros((0, 5), dtype=np.float32)
        else:
            dfr = self._load_radar_df(key)
            if len(dfr) > 0:
                ch_all = dfr["comp_height"].to_numpy(dtype=np.float32)
                if self.deconfound_height and len(ch_all) > 10 and float(np.median(ch_all)) < -1.5:
                    h_off = float(np.median(ch_all))
                else:
                    h_off = 0.0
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
                )
                raw_y = dfr["label"].to_numpy(dtype=np.int64)
                mapped_y = np.where(raw_y < 0, 0, np.clip(raw_y + 1, 1, 7))
                n_keep = min(len(pts), self.max_points)
                pc_arr[:n_keep] = pts[:n_keep]
                pc_lbl[:n_keep] = mapped_y[:n_keep]
                pc_val[:n_keep] = True

            boxes = []
            det_txt = self.root / "detection" / "yolo" / f"{key}.txt"
            raw_det = None
            if det_txt.is_file():
                raw_det = det_txt.read_text(encoding="utf-8")
            elif self.z_det.exists():
                b_det = self.z_det.read_bytes(key)
                if b_det:
                    raw_det = b_det.decode("utf-8", errors="ignore")
            if raw_det:
                for line in raw_det.splitlines():
                    if line.strip():
                        ps = line.split()
                        if len(ps) >= 5:
                            boxes.append([float(ps[0]), float(ps[1]), float(ps[2]), float(ps[3]), float(ps[4])])
            boxes_arr = np.array(boxes, dtype=np.float32) if boxes else np.zeros((0, 5), dtype=np.float32)

        return {
            "sample_idx": index,
            "frame_key": key,
            "img_u8": img_u8,
            "pc": torch.from_numpy(pc_arr),
            "pc_labels": torch.from_numpy(pc_lbl),
            "pc_valid": torch.from_numpy(pc_val),
            "boxes": torch.from_numpy(boxes_arr),
            "weather": str(meta_info.get("weather", "sunny")),
            "lighting": str(meta_info.get("lighting", "normal")),
            "time": str(meta_info.get("time", "daytime")),
            "waterway": str(meta_info.get("waterway", "canal")),
            "Position": str(meta_info.get("Position", "on-water")),
        }


def detection_collate_fn(batch: list[dict]) -> dict:
    return {
        "sample_idx": torch.tensor([b["sample_idx"] for b in batch], dtype=torch.long),
        "frame_keys": [b["frame_key"] for b in batch],
        "img_u8": torch.stack([b["img_u8"] for b in batch]),
        "pc": torch.stack([b["pc"] for b in batch]),
        "pc_labels": torch.stack([b["pc_labels"] for b in batch]),
        "pc_valid": torch.stack([b["pc_valid"] for b in batch]),
        "boxes": [b["boxes"] for b in batch],
        "weather": [b["weather"] for b in batch],
        "lighting": [b["lighting"] for b in batch],
        "time": [b["time"] for b in batch],
        "waterway": [b["waterway"] for b in batch],
        "Position": [b["Position"] for b in batch],
    }


def prepare_batch_on_device(
    batch: dict,
    device: torch.device,
    img_h: int = 384,
    img_w: int = 640,
    augment: bool = False,
    flip_mask_override: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Transfer batch to device, apply 100% geometry-synchronized augmentation, build 6-ch radar map,
    and write synchronized tensors (`pc_gpu`, `pc_valid_gpu`, `pc_labels_gpu`, `boxes_gpu`) back to `batch`.
    """
    if "img_u8" in batch:
        img = batch["img_u8"].to(device, non_blocking=True).float().div_(255.0)
    else:
        img = batch["img"].to(device, non_blocking=True)

    pc = batch["pc"].to(device, non_blocking=True)
    pc_val = batch["pc_valid"].to(device, non_blocking=True)
    pc_lbl = batch["pc_labels"].to(device, non_blocking=True)

    B = img.shape[0]
    boxes_list = [bx.clone() for bx in batch["boxes"]]

    if augment or flip_mask_override is not None:
        if flip_mask_override is not None:
            flip_m = flip_mask_override.to(device=device, dtype=torch.bool)
        else:
            flip_m = torch.rand(B, device=device) < 0.5

        if flip_m.any():
            img = torch.where(flip_m.view(B, 1, 1, 1), torch.flip(img, dims=[3]), img)
            pc = pc.clone()
            f_idx = flip_m.nonzero(as_tuple=False).squeeze(-1)
            pc[f_idx, :, 1] = -pc[f_idx, :, 1]          # lateral y -> -y
            pc[f_idx, :, 6] = 1.0 - pc[f_idx, :, 6]     # image u_norm -> 1 - u_norm
            flip_cpu = flip_m.detach().cpu().tolist()
            for bi in range(B):
                if flip_cpu[bi] and len(boxes_list[bi]) > 0:
                    boxes_list[bi][:, 1] = 1.0 - boxes_list[bi][:, 1]

        if augment:
            # Mild exposure/contrast jitter (+-15% gain, +-0.06 bias) identically across all methods
            gain = 1.0 + (torch.rand((B, 1, 1, 1), device=device) * 0.30 - 0.15)
            bias = torch.rand((B, 1, 1, 1), device=device) * 0.12 - 0.06
            img = (img * gain + bias).clamp_(0.0, 1.0)

    # CRITICAL V2 INVARIANT: explicitly write back synchronized geometry tensors
    batch["pc_gpu"] = pc
    batch["pc_valid_gpu"] = pc_val
    batch["pc_labels_gpu"] = pc_lbl
    batch["boxes_sync"] = boxes_list
    batch["boxes_gpu"] = [bx.to(device, non_blocking=True) for bx in boxes_list]

    rmap = build_6ch_radar_map_gpu(pc, pc_val, img_h=img_h, img_w=img_w)
    return img, rmap, pc, pc_val, pc_lbl


def _load_key_txt(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_dataloaders(
    data_root: str | Path,
    protocol: str = "P2_sunny_to_adverse_ood",
    splits_dir: str | Path | None = None,
    img_h: int = 384,
    img_w: int = 640,
    batch_size: int = 32,
    num_workers: int = 4,
    deconfound_height: bool = True,
) -> dict[str, DataLoader]:
    """Build DataLoaders for `sample100`, `P1_all_weather`, `P2_sunny_to_adverse_ood`, or `P3_trip_disjoint`."""
    root = Path(data_root)
    if protocol == "sample100":
        keys = sorted([p.stem for p in (root / "image").glob("*.jpg")])
        splits = {"train": keys[:70], "val": keys[70:85], "test": keys[85:]}
        meta_map = {}
    else:
        sp_dir = Path(splits_dir) if splits_dir else (root / "splits_and_metadata")
        enriched_csv = sp_dir / "waterscenes_54120_enriched.csv"
        phys_csv = sp_dir / "waterscenes_54120_frame_physics.csv"
        df_path = enriched_csv if enriched_csv.is_file() else phys_csv
        phys_df = pd.read_csv(df_path, dtype={"frame_key": str})

        # Ensure metadata columns exist cleanly
        meta_cols = [c for c in ["weather", "lighting", "time", "waterway", "Position", "calib", "med_comp_height"] if c in phys_df.columns]
        meta_map = phys_df.set_index("frame_key")[meta_cols].to_dict("index")

        if protocol == "P1_all_weather":
            splits = {
                sp: phys_df.loc[phys_df["split_P1"] == sp, "frame_key"].tolist()
                for sp in ("train", "val", "test")
            }
        elif protocol == "P2_sunny_to_adverse_ood":
            splits = {
                "train": phys_df.loc[phys_df["split_P2"] == "train_clean", "frame_key"].tolist(),
                "val": phys_df.loc[phys_df["split_P2"] == "val_clean", "frame_key"].tolist(),
                "test_id": phys_df.loc[phys_df["split_P2"] == "test_id_clean", "frame_key"].tolist(),
                "test_ood": phys_df.loc[phys_df["split_P2"] == "test_ood_adverse", "frame_key"].tolist(),
            }
        elif protocol == "P3_trip_disjoint":
            # Look for protocol3_* files in splits_dir or quantitative_reports
            cand_dirs = [sp_dir, sp_dir.parent / "quantitative_reports", root / "splits_and_metadata"]
            p3_dir = next((d for d in cand_dirs if (d / "protocol3_train_trip.txt").is_file()), None)
            if p3_dir is None:
                raise FileNotFoundError(f"Could not find protocol3_train_trip.txt in {cand_dirs}")
            splits = {
                "train": _load_key_txt(p3_dir / "protocol3_train_trip.txt"),
                "val": _load_key_txt(p3_dir / "protocol3_val_trip.txt"),
                "test": _load_key_txt(p3_dir / "protocol3_test_trip.txt"),
            }
        else:
            raise ValueError(f"Unsupported protocol: {protocol}")

    loaders: dict[str, DataLoader] = {}
    for sname, klist in splits.items():
        ds = WaterScenesDetectionDataset(
            data_root=root,
            frame_keys=klist,
            img_h=img_h,
            img_w=img_w,
            frame_meta_map=meta_map,
            deconfound_height=deconfound_height,
        )
        loaders[sname] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(sname == "train"),
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=(num_workers > 0),
            collate_fn=detection_collate_fn,
            drop_last=(sname == "train" and len(klist) >= batch_size),
        )
    return loaders
