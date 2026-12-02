"""Shared constants and helpers for the pose distillation pipeline.

Unified pseudo-label format (one JSON object per line, ``*.jsonl``)::

    {"id": "00BHo1J7MC", "file": "00BHo1J7MC.jpg", "width": 720, "height": 1280,
     "persons": [{"bbox": [x1, y1, x2, y2], "det_score": 0.97,
                  "kpts": [[x, y, s], ... 17 COCO body keypoints ...]}]}

``s`` is a per-keypoint confidence. For CIGPose it is the raw SimCC score; for
SAM3D (no confidence available) it is 1.0 inside the image and 0.0 outside.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = Path(os.environ.get(
    "POSE_DATA_ROOT",
    r"C:\Users\Benicius\work\data_19k\home\angle\jupyterlab\DEV\POSE3D\data\GT\combined",
))
PSEUDO_DIR = ROOT / "data" / "pseudo"
SPLIT_DIR = ROOT / "data" / "splits"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

COCO17_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]
COCO17_FLIP_IDX = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
COCO17_SKELETON = [  # 1-based, as COCO json expects
    [16, 14], [14, 12], [17, 15], [15, 13], [12, 13], [6, 12], [7, 13], [6, 7],
    [6, 8], [7, 9], [8, 10], [9, 11], [2, 3], [1, 2], [1, 3], [2, 4], [3, 5], [4, 6], [5, 7],
]
COCO17_SIGMAS = np.array([
    .26, .25, .25, .35, .35, .79, .79, .72, .72, .62, .62, 1.07, 1.07, .87, .87, .89, .89,
]) / 10.0

# MHR70 (SAM-3D-Body) index for each COCO-17 keypoint.
# 0-14 are face/shoulder/elbow/hip/knee/ankle in a different order than COCO;
# wrists live in the hand blocks: 62 = left wrist, 41 = right wrist
# (checked on 1,500 samples: they sit next to the matching elbow in ~85-88%).
MHR70_TO_COCO17 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 62, 41, 9, 10, 11, 12, 13, 14]


def list_images(data_root: Path) -> dict[str, Path]:
    """Map image id (file stem) -> path for every image under ``data_root/images``."""
    out = {}
    for p in sorted((data_root / "images").iterdir()):
        if p.suffix.lower() in IMG_EXTS:
            out[p.stem] = p
    return out


def image_size(path: Path) -> tuple[int, int]:
    """(width, height) as OpenCV/Ultralytics will load it (EXIF rotation applied)."""
    from PIL import Image

    with Image.open(path) as im:
        w, h = im.size
        try:
            orient = im.getexif().get(0x0112, 1)
        except Exception:
            orient = 1
    if orient in (5, 6, 7, 8):
        w, h = h, w
    return w, h


def read_jsonl(path: Path) -> dict[str, dict]:
    out = {}
    if not Path(path).exists():
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rec = json.loads(line)
                out[rec["id"]] = rec
    return out


def read_split(name: str, split_dir: Path = SPLIT_DIR) -> list[str]:
    p = split_dir / f"{name}.txt"
    return [l.strip() for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def clip_box(box, w, h):
    x1, y1, x2, y2 = box
    return [max(0.0, min(w, x1)), max(0.0, min(h, y1)), max(0.0, min(w, x2)), max(0.0, min(h, y2))]


def visible_mask(kpts: np.ndarray, w: int, h: int, score_thr: float) -> np.ndarray:
    """Keypoint is labelled visible if confident enough and inside the image."""
    x, y, s = kpts[:, 0], kpts[:, 1], kpts[:, 2]
    return (s >= score_thr) & (x >= 0) & (x < w) & (y >= 0) & (y < h)


def oks(gt_xy: np.ndarray, gt_vis: np.ndarray, pred_xy: np.ndarray, area: float) -> float:
    """COCO object keypoint similarity between one GT and one prediction (17 kpts)."""
    if gt_vis.sum() == 0:
        return float("nan")
    d2 = ((gt_xy - pred_xy) ** 2).sum(-1)
    var = (2 * COCO17_SIGMAS) ** 2
    e = d2 / var / (area + np.spacing(1)) / 2
    return float(np.exp(-e)[gt_vis].mean())


SMALL_PERSON_FRAC = 0.12  # persons shorter than this fraction of image height are "ignore" regions


def to_coco(records: dict[str, dict], ids: list[str], score_thr: float, min_det: float,
            min_kpts: int = 1, area_factor: float = 0.53, small_frac: float = 0.0) -> dict:
    """Build a COCO keypoints ground-truth dict from unified records.

    ``area`` follows Ultralytics' convention (bbox area * 0.53) so OKS matches
    what ``yolo val`` reports. Persons whose box is shorter than ``small_frac`` of
    the image height get num_keypoints=0, which COCOeval treats as an ignore
    region (detections there are neither matched nor penalised), like COCO does
    for people too small to annotate.
    """
    images, anns = [], []
    ann_id = 1
    for img_id, rid in enumerate(ids, start=1):
        rec = records.get(rid)
        if rec is None:
            continue
        w, h = rec["width"], rec["height"]
        images.append({"id": img_id, "file_name": rec["file"], "width": w, "height": h, "stem": rid})
        for p in rec["persons"]:
            if p.get("det_score", 1.0) < min_det:
                continue
            k = np.asarray(p["kpts"], dtype=float)
            vis = visible_mask(k, w, h, score_thr)
            x1, y1, x2, y2 = clip_box(p["bbox"], w, h)
            bw, bh = x2 - x1, y2 - y1
            if bw <= 1 or bh <= 1:
                continue
            if bh < small_frac * h:
                vis[:] = False
            flat = []
            for (x, y, _), v in zip(k, vis):
                flat += [float(x), float(y), 2] if v else [0.0, 0.0, 0]
            nk = int(vis.sum())
            anns.append({
                "id": ann_id, "image_id": img_id, "category_id": 1, "iscrowd": 0,
                "bbox": [x1, y1, bw, bh], "area": bw * bh * area_factor,
                "keypoints": flat, "num_keypoints": nk if nk >= min_kpts else 0,
            })
            ann_id += 1
    return {
        "images": images, "annotations": anns,
        "categories": [{"id": 1, "name": "person", "supercategory": "person",
                        "keypoints": COCO17_NAMES, "skeleton": COCO17_SKELETON}],
    }
