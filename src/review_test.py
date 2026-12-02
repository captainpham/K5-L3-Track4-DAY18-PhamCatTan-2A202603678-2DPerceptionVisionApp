"""Prepare, visualise and import the hand-checked test labels.

1. Export teacher pre-labels for the test split (COCO Keypoints 1.0, CVAT-importable)
   and draw them for a quick visual pass:

       python src/review_test.py export --labels data/pseudo/cigpose.jsonl

   -> data/review/test_prelabel_coco.json, data/review/vis/*.jpg

2. In CVAT: create a task with the images listed in data/splits/test.txt, define a
   "person" skeleton with the 17 COCO keypoints (same names), upload
   test_prelabel_coco.json via "Upload annotations -> COCO Keypoints 1.0", fix every
   image (move points, mark occluded/absent, add missing people, delete wrong ones),
   then export as COCO Keypoints 1.0.

3. Import the corrected file (re-keys images to our ids, checks keypoint order):

       python src/review_test.py import --coco path/to/person_keypoints_default.json

   -> data/test_gt_coco.json   (the only file evaluate.py treats as test ground truth)

4. Re-draw the final ground truth to double-check:

       python src/review_test.py vis --coco data/test_gt_coco.json --out data/review/vis_gt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from common import (COCO17_NAMES, COCO17_SKELETON, DEFAULT_DATA_ROOT, ROOT, SMALL_PERSON_FRAC, read_jsonl,
                    read_split, to_coco)

REVIEW = ROOT / "data" / "review"
TEST_GT = ROOT / "data" / "test_gt_coco.json"


def draw(coco: dict, data_root: Path, out_dir: Path, max_side: int = 1024) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    by_img = {}
    for a in coco["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    for im in coco["images"]:
        frame = cv2.imdecode(np.fromfile(str(data_root / "images" / im["file_name"]), np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            continue
        for pi, a in enumerate(by_img.get(im["id"], [])):
            x, y, bw, bh = a["bbox"]
            cv2.rectangle(frame, (int(x), int(y)), (int(x + bw), int(y + bh)), (255, 200, 0), 2)
            cv2.putText(frame, f"#{pi}", (int(x), int(y) + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 200, 0), 2)
            k = np.asarray(a["keypoints"], float).reshape(17, 3)
            for i, j in COCO17_SKELETON:
                if k[i - 1, 2] > 0 and k[j - 1, 2] > 0:
                    cv2.line(frame, tuple(k[i - 1, :2].astype(int)), tuple(k[j - 1, :2].astype(int)),
                             (0, 255, 128), 2, cv2.LINE_AA)
            for idx, (px, py, v) in enumerate(k):
                if v > 0:
                    # left side = blue, right side = red, centre = white
                    col = (255, 255, 255) if idx == 0 else ((255, 80, 0) if idx % 2 == 1 else (0, 0, 255))
                    cv2.circle(frame, (int(px), int(py)), 5, col, -1, cv2.LINE_AA)
        s = max_side / max(frame.shape[:2])
        if s < 1:
            frame = cv2.resize(frame, None, fx=s, fy=s)
        cv2.imwrite(str(out_dir / f"{Path(im['file_name']).stem}.jpg"), frame)
    print(f"drew {len(coco['images'])} images -> {out_dir}")


def cmd_export(args) -> None:
    recs = read_jsonl(args.labels)
    ids = read_split("test")
    coco = to_coco(recs, ids, score_thr=args.kpt_thr, min_det=args.min_det, small_frac=SMALL_PERSON_FRAC)
    REVIEW.mkdir(parents=True, exist_ok=True)
    out = REVIEW / "test_prelabel_coco.json"
    out.write_text(json.dumps(coco), encoding="utf-8")
    print(f"{len(coco['images'])} images, {len(coco['annotations'])} persons -> {out}")
    missing = [i for i in ids if i not in recs]
    if missing:
        print(f"WARNING: {len(missing)} test images have no pre-label in {args.labels}")
    draw(coco, args.data_root, REVIEW / "vis")


def cmd_import(args) -> None:
    src = json.loads(Path(args.coco).read_text(encoding="utf-8"))
    names = src["categories"][0]["keypoints"]
    if sorted(names) != sorted(COCO17_NAMES):
        raise SystemExit(f"keypoint names differ from COCO-17: {names}")
    order = [names.index(n) for n in COCO17_NAMES]
    test_ids = read_split("test")
    stem_to_new = {rid: i for i, rid in enumerate(test_ids, start=1)}
    images, anns, old_to_new = [], [], {}
    for im in src["images"]:
        stem = Path(im["file_name"]).stem
        if stem not in stem_to_new:
            raise SystemExit(f"{im['file_name']} is not in data/splits/test.txt")
        old_to_new[im["id"]] = stem_to_new[stem]
        images.append({"id": stem_to_new[stem], "file_name": Path(im["file_name"]).name,
                       "width": im["width"], "height": im["height"], "stem": stem})
    for n, a in enumerate(src["annotations"], start=1):
        k = np.asarray(a["keypoints"], float).reshape(-1, 3)[order]
        k[k[:, 2] > 0, 2] = 2  # occluded-but-annotated (1) and visible (2) are both scored by COCO eval
        x, y, bw, bh = a["bbox"]
        img_h = next(i["height"] for i in src["images"] if i["id"] == a["image_id"])
        if bh < SMALL_PERSON_FRAC * img_h:  # same small-person policy as the pre-labels: ignore region
            k[:] = 0
        anns.append({"id": n, "image_id": old_to_new[a["image_id"]], "category_id": 1,
                     "iscrowd": int(a.get("iscrowd", 0)), "bbox": [x, y, bw, bh],
                     "area": bw * bh * 0.53, "keypoints": k.reshape(-1).tolist(),
                     "num_keypoints": int((k[:, 2] > 0).sum())})
    absent = sorted(set(test_ids) - {im["stem"] for im in images})
    if absent:
        print(f"WARNING: {len(absent)} test images missing from the corrected file, e.g. {absent[:5]}")
    gt = {"images": images, "annotations": anns, "categories": [{
        "id": 1, "name": "person", "supercategory": "person",
        "keypoints": COCO17_NAMES, "skeleton": COCO17_SKELETON}]}
    TEST_GT.write_text(json.dumps(gt), encoding="utf-8")
    print(f"{len(images)} images, {len(anns)} persons -> {TEST_GT}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--labels", type=Path, default=ROOT / "data" / "pseudo" / "cigpose.jsonl")
    e.add_argument("--kpt-thr", type=float, default=0.5)
    e.add_argument("--min-det", type=float, default=0.3, help="low enough that the reviewer deletes, not adds")
    e.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    i = sub.add_parser("import")
    i.add_argument("--coco", type=Path, required=True)
    v = sub.add_parser("vis")
    v.add_argument("--coco", type=Path, default=TEST_GT)
    v.add_argument("--out", type=Path, default=REVIEW / "vis_gt")
    v.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    args = ap.parse_args()
    if args.cmd == "export":
        cmd_export(args)
    elif args.cmd == "import":
        cmd_import(args)
    else:
        draw(json.loads(args.coco.read_text(encoding="utf-8")), args.data_root, args.out)


if __name__ == "__main__":
    main()
