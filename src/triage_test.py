"""Flag test images whose CIGPose pre-labels are likely wrong, so the human review starts there.

    python src/triage_test.py   -> data/review/triage.csv, data/review/flagged/*.jpg

Signals per image (two independent label sources: CIGPose-x and SAM3D-2D):
  disagree   : OKS(main CIGPose person vs SAM3D person) < 0.85
  lr_swap    : the left/right-flipped CIGPose person matches SAM3D better than the original
  low_kpts   : main person has >= 3 in-image keypoints with score < 0.5 (hidden or uncertain)
  unsure_det : a detection with score in [0.25, 0.5): maybe a missed or a spurious person
  multi      : >= 2 persons with det >= 0.5 (check that everyone visible is labelled)
Flagged images are drawn side by side: left = CIGPose pre-label, right = SAM3D.
"""
from __future__ import annotations

import csv

import cv2
import numpy as np

from common import (COCO17_FLIP_IDX, COCO17_SKELETON, DEFAULT_DATA_ROOT, ROOT, clip_box, oks, read_jsonl,
                    read_split, visible_mask)

OUT = ROOT / "data" / "review"


def draw_person(img, k, ok, col):
    for i, j in COCO17_SKELETON:
        if ok[i - 1] and ok[j - 1]:
            cv2.line(img, tuple(k[i - 1, :2].astype(int)), tuple(k[j - 1, :2].astype(int)), col, 3, cv2.LINE_AA)
    for idx in range(17):
        if ok[idx]:
            c = (255, 255, 255) if idx == 0 else ((255, 80, 0) if idx % 2 == 1 else (0, 0, 255))
            cv2.circle(img, tuple(k[idx, :2].astype(int)), 6, c, -1, cv2.LINE_AA)


def main() -> None:
    cig = read_jsonl(ROOT / "data" / "pseudo" / "cigpose.jsonl")
    sam = read_jsonl(ROOT / "data" / "pseudo" / "sam3d.jsonl")
    (OUT / "flagged").mkdir(parents=True, exist_ok=True)
    rows = []
    for rid in read_split("test"):
        c, s = cig[rid], sam[rid]
        w, h = c["width"], c["height"]
        persons = [p for p in c["persons"] if p["det_score"] >= 0.5]
        unsure = sum(1 for p in c["persons"] if 0.25 <= p["det_score"] < 0.5)
        sp = s["persons"][0]
        ks = np.asarray(sp["kpts"], float)
        vs = visible_mask(ks, w, h, 0.5)
        x1, y1, x2, y2 = clip_box(sp["bbox"], w, h)
        area = max((x2 - x1) * (y2 - y1) * 0.53, 1.0)
        best, best_flip, main = 0.0, 0.0, None
        for p in persons:
            kc = np.asarray(p["kpts"], float)
            o = oks(ks[:, :2], vs, kc[:, :2], area)
            if o > best:
                best, main = o, kc
                best_flip = oks(ks[:, :2], vs, kc[COCO17_FLIP_IDX, :2], area)
        low = 0
        if main is not None:
            inside = (main[:, 0] >= 0) & (main[:, 0] < w) & (main[:, 1] >= 0) & (main[:, 1] < h)
            low = int(((main[:, 2] < 0.5) & inside).sum())
        flags = []
        if best < 0.85:
            flags.append("disagree")
        if main is not None and best_flip > best + 0.02:
            flags.append("lr_swap")
        if low >= 3:
            flags.append("low_kpts")
        if unsure:
            flags.append("unsure_det")
        if len(persons) >= 2:
            flags.append("multi")
        if not persons:
            flags.append("no_person")
        rows.append({"id": rid, "file": c["file"], "persons": len(persons), "oks_vs_sam3d": round(best, 3),
                     "oks_flipped": round(best_flip, 3), "low_kpts": low, "unsure_det": unsure,
                     "flags": " ".join(flags), "priority": len(flags)})
        if flags:
            img = cv2.imdecode(np.fromfile(str(DEFAULT_DATA_ROOT / "images" / c["file"]), np.uint8),
                               cv2.IMREAD_COLOR)
            left, right = img.copy(), img.copy()
            for p in c["persons"]:
                k = np.asarray(p["kpts"], float)
                col = (0, 255, 128) if p["det_score"] >= 0.5 else (0, 165, 255)
                bx = list(map(int, p["bbox"]))
                cv2.rectangle(left, bx[:2], bx[2:], col, 2)
                draw_person(left, k, visible_mask(k, w, h, 0.5), col)
            draw_person(right, ks, vs, (255, 0, 255))
            pair = np.hstack([left, right])
            sc = 900 / pair.shape[1]
            pair = cv2.resize(pair, None, fx=sc, fy=sc)
            cv2.putText(pair, f"{rid}  {' '.join(flags)}  oks={best:.2f}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 255), 2)
            cv2.imwrite(str(OUT / "flagged" / f"{len(flags)}_{rid}.jpg"), pair)
    rows.sort(key=lambda r: (-r["priority"], r["oks_vs_sam3d"]))
    with open(OUT / "triage.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]) + ["review_note"])
        wr.writeheader()
        wr.writerows(rows)
    n = sum(1 for r in rows if r["flags"])
    from collections import Counter
    cnt = Counter(fl for r in rows for fl in r["flags"].split())
    print(f"{n}/{len(rows)} test images flagged: {dict(cnt)}")


if __name__ == "__main__":
    main()
