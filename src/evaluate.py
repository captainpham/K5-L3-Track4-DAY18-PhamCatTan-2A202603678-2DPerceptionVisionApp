"""COCO keypoint mAP (OKS, pycocotools) for YOLO students and precomputed label sources.

Every model is scored by the same code, against the same ground truth.

Val (model / threshold selection, pseudo-label GT):
    python src/evaluate.py --split val --gt-from data/pseudo/cigpose.jsonl \
        --yolo yolov8n-pose.pt models/student_cigpose.pt models/student_sam3d.pt

Test (run ONCE per frozen config, hand-checked GT):
    python src/evaluate.py --split test --gt data/test_gt_coco.json \
        --yolo yolov8n-pose.pt models/student_sam3d.pt models/student_cigpose.pt \
        --pred-labels data/pseudo/cigpose.jsonl data/pseudo/sam3d.jsonl \
        --out docs/test-metrics.txt --vis-errors 10
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import time
from pathlib import Path

import cv2
import numpy as np

from common import (COCO17_SKELETON, DEFAULT_DATA_ROOT, ROOT, oks, read_jsonl, read_split, to_coco)

STAT_NAMES = ["AP", "AP50", "AP75", "APm", "APl", "AR", "AR50", "AR75", "ARm", "ARl"]


def yolo_predict(weights: str, gt: dict, data_root: Path, imgsz: int, device) -> tuple[list, float]:
    from ultralytics import YOLO

    model = YOLO(weights)
    dets, times = [], []
    for im in gt["images"]:
        r = model.predict(str(data_root / "images" / im["file_name"]), conf=0.001, iou=0.7, max_det=100,
                          imgsz=imgsz, device=device, verbose=False)[0]
        times.append(sum(r.speed.values()))
        if r.keypoints is None or len(r.boxes) == 0:
            continue
        kp = r.keypoints.data.cpu().numpy()  # (N, 17, 3)
        for box, conf, k in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), kp):
            x1, y1, x2, y2 = box.tolist()
            dets.append({"image_id": im["id"], "category_id": 1, "score": float(conf),
                         "bbox": [x1, y1, x2 - x1, y2 - y1], "keypoints": k.reshape(-1).tolist()})
    return dets, float(np.median(times[1:] if len(times) > 1 else times))


def labels_predict(path: Path, gt: dict, kpt_thr: float = 0.2) -> list:
    """Use a label source (e.g. teacher output) as predictions. Score = det * mean kpt score (MMPose style)."""
    recs = read_jsonl(path)
    dets = []
    for im in gt["images"]:
        rec = recs.get(im["stem"])
        if rec is None:
            continue
        for p in rec["persons"]:
            k = np.asarray(p["kpts"], float)
            s = np.clip(k[:, 2], 0, 1)
            ks = s[s >= kpt_thr].mean() if (s >= kpt_thr).any() else 0.0
            x1, y1, x2, y2 = p["bbox"]
            dets.append({"image_id": im["id"], "category_id": 1, "score": float(p.get("det_score", 1.0) * ks),
                         "bbox": [x1, y1, x2 - x1, y2 - y1], "keypoints": k.reshape(-1).tolist()})
    return dets


def coco_eval(gt: dict, dets: list) -> tuple[list, str]:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        cg = COCO()
        cg.dataset = gt
        cg.createIndex()
        cd = cg.loadRes(dets) if dets else None
        if cd is None:
            return [0.0] * 10, "no detections"
        ev = COCOeval(cg, cd, "keypoints")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return [float(x) for x in ev.stats], buf.getvalue()


def per_person_errors(gt: dict, dets: list, conf: float) -> list[dict]:
    """For each GT person: best OKS among detections with score >= conf (0 = missed)."""
    by_img = {}
    for d in dets:
        if d["score"] >= conf:
            by_img.setdefault(d["image_id"], []).append(d)
    stems = {im["id"]: im for im in gt["images"]}
    rows = []
    for a in gt["annotations"]:
        if a["num_keypoints"] == 0 or a.get("iscrowd"):
            continue
        g = np.asarray(a["keypoints"], float).reshape(17, 3)
        best, best_d = 0.0, None
        for d in by_img.get(a["image_id"], []):
            o = oks(g[:, :2], g[:, 2] > 0, np.asarray(d["keypoints"], float).reshape(17, 3)[:, :2], a["area"])
            if o > best:
                best, best_d = o, d
        rows.append({"file": stems[a["image_id"]]["file_name"], "image_id": a["image_id"], "ann_id": a["id"],
                     "oks": round(best, 4), "pred": best_d["keypoints"] if best_d else None})
    return sorted(rows, key=lambda r: r["oks"])


def draw_error(gt: dict, row: dict, data_root: Path, out: Path) -> None:
    im = next(i for i in gt["images"] if i["id"] == row["image_id"])
    frame = cv2.imdecode(np.fromfile(str(data_root / "images" / im["file_name"]), np.uint8), cv2.IMREAD_COLOR)
    ann = next(a for a in gt["annotations"] if a["id"] == row["ann_id"])
    for kp, col in ((ann["keypoints"], (0, 220, 0)), (row["pred"], (0, 0, 255))):
        if kp is None:
            continue
        k = np.asarray(kp, float).reshape(17, 3)
        is_gt = col == (0, 220, 0)
        ok = (k[:, 2] > 0) if is_gt else np.ones(17, bool)
        for i, j in COCO17_SKELETON:
            if ok[i - 1] and ok[j - 1]:
                cv2.line(frame, tuple(k[i - 1, :2].astype(int)), tuple(k[j - 1, :2].astype(int)), col, 2, cv2.LINE_AA)
    cv2.putText(frame, f"OKS {row['oks']:.2f}  green=GT red=pred", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 255, 255), 2)
    s = 1024 / max(frame.shape[:2])
    if s < 1:
        frame = cv2.resize(frame, None, fx=s, fy=s)
    cv2.imwrite(str(out), frame)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--gt", type=Path, help="COCO keypoints GT json (required for test)")
    ap.add_argument("--gt-from", type=Path, help="build GT from a pseudo-label jsonl (val only)")
    ap.add_argument("--gt-kpt-thr", type=float, default=0.5)
    ap.add_argument("--gt-min-det", type=float, default=0.5)
    ap.add_argument("--yolo", nargs="*", default=[])
    ap.add_argument("--pred-labels", nargs="*", type=Path, default=[])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--conf", type=float, default=0.25, help="operating threshold for error listing")
    ap.add_argument("--vis-errors", type=int, default=0)
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    if args.split == "test":
        if args.gt is None:
            raise SystemExit("test needs --gt data/test_gt_coco.json (hand-checked labels)")
        gt = json.loads(args.gt.read_text(encoding="utf-8"))
        gt_desc = str(args.gt)
    else:
        if args.gt is not None:
            gt = json.loads(args.gt.read_text(encoding="utf-8"))
            gt_desc = str(args.gt)
        elif args.gt_from is not None:
            gt = to_coco(read_jsonl(args.gt_from), read_split("val"), args.gt_kpt_thr, args.gt_min_det)
            gt_desc = f"{args.gt_from} (val split, kpt_thr={args.gt_kpt_thr}, min_det={args.gt_min_det})"
        else:
            raise SystemExit("val needs --gt or --gt-from")
    for im in gt["images"]:
        im.setdefault("stem", Path(im["file_name"]).stem)

    n_persons = sum(1 for a in gt["annotations"] if a["num_keypoints"] > 0)
    header = (f"split={args.split}  GT={gt_desc}\nimages={len(gt['images'])}  persons_with_kpts={n_persons}  "
              f"metric=COCO keypoint mAP (OKS, COCO-17 sigmas, area=bbox*0.53)  imgsz={args.imgsz}\n"
              f"date={time.strftime('%Y-%m-%d %H:%M')}\n")
    lines = [header, f"{'model':40s} " + " ".join(f"{n:>6s}" for n in STAT_NAMES) + "  ms/img"]
    results = {}
    err_dir = ROOT / "docs" / "errors"
    models = [(Path(w).stem, "yolo", w) for w in args.yolo] + [(p.stem, "labels", p) for p in args.pred_labels]
    for name, kind, src in models:
        if kind == "yolo":
            dets, ms = yolo_predict(src, gt, args.data_root, args.imgsz, args.device)
        else:
            dets, ms = labels_predict(src, gt), float("nan")
        stats, _ = coco_eval(gt, dets)
        results[name] = {"stats": dict(zip(STAT_NAMES, stats)), "ms_per_img": ms, "source": str(src)}
        lines.append(f"{name:40s} " + " ".join(f"{s:6.3f}" for s in stats) + f"  {ms:6.1f}")
        print(lines[-1], flush=True)
        if args.vis_errors:
            rows = per_person_errors(gt, dets, args.conf)
            d = err_dir / f"{args.split}-{name}"
            d.mkdir(parents=True, exist_ok=True)
            (d / "worst.json").write_text(json.dumps([{k: v for k, v in r.items() if k != "pred"}
                                                      for r in rows[:50]], indent=1), encoding="utf-8")
            for r in rows[: args.vis_errors]:
                draw_error(gt, r, args.data_root, d / f"{r['oks']:.2f}_{Path(r['file']).stem}.jpg")

    text = "\n".join(lines) + "\n"
    print("\n" + text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        args.out.with_suffix(".json").write_text(json.dumps({"header": header, "results": results}, indent=2),
                                                 encoding="utf-8")
        print("saved", args.out)


if __name__ == "__main__":
    main()
