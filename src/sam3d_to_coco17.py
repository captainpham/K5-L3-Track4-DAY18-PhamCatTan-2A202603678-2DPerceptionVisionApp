"""Convert SAM-3D-Body labels (MHR70, 70 kpts) to the unified COCO-17 JSONL format.

    python src/sam3d_to_coco17.py [--data-root PATH] [--out data/pseudo/sam3d.jsonl]

SAM3D gives no per-keypoint confidence, so a keypoint gets s=1.0 when it lies
inside the image and s=0.0 otherwise.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from common import DEFAULT_DATA_ROOT, MHR70_TO_COCO17, PSEUDO_DIR, image_size, list_images


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--out", type=Path, default=PSEUDO_DIR / "sam3d.jsonl")
    args = ap.parse_args()

    images = list_images(args.data_root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    n_ok = n_missing = n_bad = n_size_mismatch = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for rid, img_path in images.items():
            lab = args.data_root / "labels" / f"{rid}.json"
            if not lab.exists():
                n_missing += 1
                continue
            j = json.loads(lab.read_text(encoding="utf-8"))
            if j.get("status") != "ok" or len(j.get("pred_keypoints_2d_px") or []) != 70:
                n_bad += 1
                continue
            w, h = image_size(img_path)
            size = (j.get("prediction") or {}).get("image_size") or {}
            if size and (size.get("width"), size.get("height")) != (w, h):
                n_size_mismatch += 1
            k70 = np.asarray(j["pred_keypoints_2d_px"], dtype=float)
            k17 = k70[MHR70_TO_COCO17]
            inside = (k17[:, 0] >= 0) & (k17[:, 0] < w) & (k17[:, 1] >= 0) & (k17[:, 1] < h)
            kpts = [[float(x), float(y), 1.0 if v else 0.0] for (x, y), v in zip(k17, inside)]
            det = float((j.get("pose") or {}).get("bbox_confidence", 1.0))
            rec = {"id": rid, "file": img_path.name, "width": w, "height": h,
                   "persons": [{"bbox": [float(v) for v in j["bbox"]], "det_score": det, "kpts": kpts}]}
            f.write(json.dumps(rec) + "\n")
            n_ok += 1
    print(f"wrote {n_ok} records -> {args.out}")
    print(f"missing label: {n_missing}  bad/failed label: {n_bad}  "
          f"image size differs from label's image_size: {n_size_mismatch}")


if __name__ == "__main__":
    main()
