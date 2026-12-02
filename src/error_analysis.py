"""Break down test errors of the final model vs the base model and draw face-blurred examples.

    python src/error_analysis.py   -> docs/test-error-analysis.json, docs/test-errors/*.jpg

Uses the frozen models and data/test_gt_coco.json only (no tuning). Faces of every detected person
(CIGPose boxes, det >= 0.25) are pixelated before an image is written, so the figures can be shared.
"""
from __future__ import annotations

import json

import cv2
import numpy as np

from common import COCO17_FLIP_IDX, COCO17_NAMES, COCO17_SIGMAS, COCO17_SKELETON, DEFAULT_DATA_ROOT, ROOT, oks, read_jsonl
from evaluate import yolo_predict

GT = ROOT / "data" / "test_gt_coco.json"
OUT = ROOT / "docs" / "test-errors"
MODELS = {"base": "yolov8n-pose.pt", "student": str(ROOT / "models" / "student_sam3d.pt")}
CONF = 0.25


def blur_faces(img, persons):
    h, w = img.shape[:2]
    for p in persons:
        if p["det_score"] < 0.25:
            continue
        x1, y1, x2, y2 = p["bbox"]
        k = np.asarray(p["kpts"], float)[:5]
        good = k[k[:, 2] >= 0.3][:, :2]
        size = max(0.25 * (y2 - y1), 0.45 * (x2 - x1)) if len(good) < 2 else \
            max(3.4 * np.ptp(good, axis=0).max(), 0.16 * (y2 - y1))
        cx, cy = good.mean(0) if len(good) else ((x1 + x2) / 2, y1 + 0.1 * (y2 - y1))
        a, b = int(max(cx - size / 2, 0)), int(max(cy - size / 2, 0))
        c, d = int(min(cx + size / 2, w)), int(min(cy + size / 2, h))
        if c - a < 2 or d - b < 2:
            continue
        roi = img[b:d, a:c]
        small = cv2.resize(roi, (max(1, (c - a) // 12), max(1, (d - b) // 12)), interpolation=cv2.INTER_AREA)
        img[b:d, a:c] = cv2.resize(small, (c - a, d - b), interpolation=cv2.INTER_NEAREST)
    return img


def draw_skel(img, k, ok, col, thick):
    for i, j in COCO17_SKELETON:
        if ok[i - 1] and ok[j - 1]:
            cv2.line(img, tuple(k[i - 1, :2].astype(int)), tuple(k[j - 1, :2].astype(int)), col, thick, cv2.LINE_AA)


def main() -> None:
    gt = json.loads(GT.read_text(encoding="utf-8"))
    cig = read_jsonl(ROOT / "data" / "pseudo" / "cigpose.jsonl")
    ims = {im["id"]: im for im in gt["images"]}
    preds = {}
    for name, w in MODELS.items():
        dets, _ = yolo_predict(w, gt, DEFAULT_DATA_ROOT, 640, 0)
        by = {}
        for d in dets:
            if d["score"] >= CONF:
                by.setdefault(d["image_id"], []).append(d)
        preds[name] = by

    rows = []
    for a in gt["annotations"]:
        if a["num_keypoints"] == 0:
            continue
        g = np.asarray(a["keypoints"], float).reshape(17, 3)
        vis = g[:, 2] > 0
        im = ims[a["image_id"]]
        is_main = a["bbox"][3] == max(b["bbox"][3] for b in gt["annotations"] if b["image_id"] == a["image_id"])
        r = {"ann_id": a["id"], "image_id": a["image_id"], "stem": im["stem"], "main": bool(is_main),
             "height_frac": round(a["bbox"][3] / im["height"], 3)}
        for name, by in preds.items():
            best, bk = 0.0, None
            for d in by.get(a["image_id"], []):
                k = np.asarray(d["keypoints"], float).reshape(17, 3)
                o = oks(g[:, :2], vis, k[:, :2], a["area"])
                if o > best:
                    best, bk = o, k
            r[f"oks_{name}"] = round(best, 3)
            if bk is not None:
                r[f"flip_{name}"] = round(oks(g[:, :2], vis, bk[COCO17_FLIP_IDX, :2], a["area"]), 3)
                # per-keypoint normalised error (in units of the COCO tolerance)
                tol = 2 * COCO17_SIGMAS * np.sqrt(a["area"])
                err = np.linalg.norm(g[:, :2] - bk[:, :2], axis=1) / tol
                r[f"kerr_{name}"] = [round(float(e), 2) if v else None for e, v in zip(err, vis)]
                r[f"pred_{name}"] = bk.tolist()
        rows.append(r)

    def summary(sel):
        out = {"n": len(sel)}
        for name in MODELS:
            o = np.array([r[f"oks_{name}"] for r in sel])
            out[name] = {"missed(oks=0)": int((o == 0).sum()), "oks<0.5": int((o < 0.5).sum()),
                         "mean_oks": round(float(o.mean()), 3) if len(o) else None,
                         "lr_swapped": int(sum(1 for r in sel if r.get(f"flip_{name}", 0) > r[f"oks_{name}"] + 0.1))}
        return out

    main_rows = [r for r in rows if r["main"]]
    sec_rows = [r for r in rows if not r["main"]]
    per_kpt = {}
    for name in MODELS:
        e = np.array([[np.nan if x is None else x for x in r[f"kerr_{name}"]] for r in main_rows if f"kerr_{name}" in r])
        per_kpt[name] = {n: round(float(np.nanmedian(e[:, i])), 2) for i, n in enumerate(COCO17_NAMES)}
    report = {"conf": CONF, "main_person": summary(main_rows), "secondary_persons": summary(sec_rows),
              "median_kpt_error_main_tolerance_units": per_kpt,
              "worst_main_student": [{k: r[k] for k in ("stem", "oks_student", "oks_base")}
                                     for r in sorted(main_rows, key=lambda r: r["oks_student"] - r["oks_base"])[:15]]}
    (ROOT / "docs" / "test-error-analysis.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "worst_main_student"}, indent=1))
    for w in report["worst_main_student"]:
        print(w)
    (ROOT / "data" / "review" / "error_rows.json").write_text(json.dumps(rows), encoding="utf-8")


def draw(stem: str, out_name: str, note: str) -> None:
    """Side by side: base (left) vs student (right); green = test GT. Faces pixelated."""
    gt = json.loads(GT.read_text(encoding="utf-8"))
    rows = json.loads((ROOT / "data" / "review" / "error_rows.json").read_text(encoding="utf-8"))
    cig = read_jsonl(ROOT / "data" / "pseudo" / "cigpose.jsonl")
    im = next(i for i in gt["images"] if i["stem"] == stem)
    img = cv2.imdecode(np.fromfile(str(DEFAULT_DATA_ROOT / "images" / im["file_name"]), np.uint8), cv2.IMREAD_COLOR)
    img = blur_faces(img, cig[stem]["persons"])
    panels = []
    th = max(2, img.shape[0] // 300)
    for name in MODELS:
        p = img.copy()
        for a in gt["annotations"]:
            if a["image_id"] == im["id"] and a["num_keypoints"]:
                g = np.asarray(a["keypoints"], float).reshape(17, 3)
                draw_skel(p, g, g[:, 2] > 0, (0, 220, 0), th + 2)
        for r in rows:
            if r["stem"] == stem and r.get(f"pred_{name}"):
                k = np.asarray(r[f"pred_{name}"], float)
                draw_skel(p, k, k[:, 2] >= 0.5, (0, 0, 255), th)
        cv2.putText(p, name, (10, 40 * th // 2), cv2.FONT_HERSHEY_SIMPLEX, th / 2, (0, 255, 255), th)
        panels.append(p)
    pair = np.hstack(panels)
    pair = cv2.resize(pair, None, fx=1000 / pair.shape[1], fy=1000 / pair.shape[1])
    cv2.putText(pair, note, (8, pair.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
    OUT.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT / out_name), pair, [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "draw":
        draw(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        main()
