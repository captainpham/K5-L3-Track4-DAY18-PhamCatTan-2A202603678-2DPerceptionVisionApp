"""Build an Ultralytics YOLO-pose dataset (train/val only) from unified pseudo-labels.

    python src/build_yolo.py --labels data/pseudo/cigpose.jsonl --name cigpose --kpt-thr 0.5
    python src/build_yolo.py --labels data/pseudo/sam3d.jsonl   --name sam3d
    python src/build_yolo.py --labels data/pseudo/cigpose.jsonl --name cigpose_agree \
        --agree-with data/pseudo/sam3d.jsonl --agree-oks 0.7

The test split is deliberately NOT written here: the test set is scored with
hand-checked COCO labels by evaluate.py, so it can never leak into training.
Images are hard-linked (copied if linking fails) into datasets/<name>/.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np

from common import (COCO17_FLIP_IDX, COCO17_NAMES, DEFAULT_DATA_ROOT, ROOT, clip_box, oks,
                    read_jsonl, read_split, visible_mask)


def link(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def best_oks(rec_a: dict, rec_b: dict, thr_a: float, thr_b: float) -> float:
    """Best OKS between any person of rec_b (reference) and any person of rec_a."""
    w, h = rec_a["width"], rec_a["height"]
    best = 0.0
    for pb in rec_b["persons"]:
        kb = np.asarray(pb["kpts"], float)
        vb = visible_mask(kb, w, h, thr_b)
        x1, y1, x2, y2 = clip_box(pb["bbox"], w, h)
        area = max((x2 - x1) * (y2 - y1) * 0.53, 1.0)
        for pa in rec_a["persons"]:
            ka = np.asarray(pa["kpts"], float)
            o = oks(kb[:, :2], vb, ka[:, :2], area)
            if not np.isnan(o):
                best = max(best, o)
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--kpt-thr", type=float, default=0.5, help="keypoint score >= thr -> visible (v=2)")
    ap.add_argument("--min-det", type=float, default=0.5, help="drop persons with detector score below")
    ap.add_argument("--min-kpts", type=int, default=0,
                    help="persons with fewer visible kpts are kept as box-only (all v=0)")
    ap.add_argument("--min-box", type=float, default=0.0, help="drop persons with box area < this fraction of image")
    ap.add_argument("--agree-with", type=Path, help="second label source for agreement filtering")
    ap.add_argument("--agree-thr", type=float, default=0.5, help="kpt threshold for the --agree-with source")
    ap.add_argument("--agree-oks", type=float, default=0.7)
    ap.add_argument("--agree-splits", default="train", help="comma list of splits to filter (val stays unfiltered)")
    ap.add_argument("--out-root", type=Path, default=ROOT / "datasets")
    args = ap.parse_args()

    recs = read_jsonl(args.labels)
    other = read_jsonl(args.agree_with) if args.agree_with else None
    agree_splits = set(args.agree_splits.split(","))
    out = args.out_root / args.name
    stats = {}
    for split in ("train", "val"):
        img_dir, lab_dir = out / "images" / split, out / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lab_dir.mkdir(parents=True, exist_ok=True)
        st = dict(images=0, missing_label=0, rejected_by_agreement=0, persons=0, box_only=0,
                  dropped_low_det=0, dropped_small=0, empty_images=0, visible_kpts=0)
        for rid in read_split(split):
            rec = recs.get(rid)
            if rec is None:
                st["missing_label"] += 1
                continue
            if other is not None and split in agree_splits:
                ref = other.get(rid)
                if ref is None or best_oks(rec, ref, args.kpt_thr, args.agree_thr) < args.agree_oks:
                    st["rejected_by_agreement"] += 1
                    continue
            w, h = rec["width"], rec["height"]
            lines = []
            for p in rec["persons"]:
                if p.get("det_score", 1.0) < args.min_det:
                    st["dropped_low_det"] += 1
                    continue
                x1, y1, x2, y2 = clip_box(p["bbox"], w, h)
                bw, bh = x2 - x1, y2 - y1
                if bw <= 1 or bh <= 1 or bw * bh < args.min_box * w * h:
                    st["dropped_small"] += 1
                    continue
                k = np.asarray(p["kpts"], float)
                vis = visible_mask(k, w, h, args.kpt_thr)
                if vis.sum() < args.min_kpts:
                    vis[:] = False
                st["box_only"] += int(not vis.any())
                st["visible_kpts"] += int(vis.sum())
                vals = [(x1 + x2) / 2 / w, (y1 + y2) / 2 / h, bw / w, bh / h]
                for (x, y, _), v in zip(k, vis):
                    vals += [x / w, y / h, 2] if v else [0, 0, 0]
                lines.append("0 " + " ".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in vals))
            src = args.data_root / "images" / rec["file"]
            link(src, img_dir / rec["file"])
            (lab_dir / f"{Path(rec['file']).stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""),
                                                                    encoding="utf-8")
            st["images"] += 1
            st["persons"] += len(lines)
            st["empty_images"] += int(not lines)
        stats[split] = st

    yaml = (f"path: {out.as_posix()}\ntrain: images/train\nval: images/val\n"
            f"kpt_shape: [17, 3]\nflip_idx: {COCO17_FLIP_IDX}\nnames:\n  0: person\n"
            f"kpt_names:\n  0: {json.dumps(COCO17_NAMES)}\n")
    (out / "data.yaml").write_text(yaml, encoding="utf-8")
    meta = {"labels": str(args.labels), "args": {k: str(v) for k, v in vars(args).items()}, "stats": stats}
    (out / "build_info.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    print("data yaml:", out / "data.yaml")


if __name__ == "__main__":
    main()
