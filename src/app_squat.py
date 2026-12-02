"""Squat counter app: YOLO-pose student -> knee angle -> debounced rep counter.

    # video file -> annotated video + per-frame CSV + summary JSON (+ optional GIF)
    python src/app_squat.py --source my_squats.mp4 --expected 10 --gif docs/demo.gif

    # live webcam (press q to quit)
    python src/app_squat.py --source 0 --show

The person followed is the largest detected person in each frame. Thresholds
(--down/--up/--confirm) are the counter's operating point; see REPORT.md section 5.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

from common import COCO17_SKELETON, ROOT
from squat_counter import L_KNEE, R_KNEE, SquatCounter, knee_angle


def draw(frame, kpts, box, counter: SquatCounter, angle_s, side, fps, kpt_conf):
    h, w = frame.shape[:2]
    s = max(1.0, w / 960)
    if box is not None:
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 200, 0), max(1, int(2 * s)))
    if kpts is not None:
        ok = kpts[:, 2] >= kpt_conf
        for i, j in COCO17_SKELETON:
            if ok[i - 1] and ok[j - 1]:
                cv2.line(frame, tuple(kpts[i - 1, :2].astype(int)), tuple(kpts[j - 1, :2].astype(int)),
                         (0, 255, 128), max(1, int(2 * s)), cv2.LINE_AA)
        for k in range(17):
            if ok[k]:
                cv2.circle(frame, tuple(kpts[k, :2].astype(int)), int(4 * s), (0, 200, 255), -1, cv2.LINE_AA)
        if angle_s is not None:
            knee = kpts[L_KNEE if side == "L" else R_KNEE, :2].astype(int)
            cv2.putText(frame, f"{angle_s:.0f}", (knee[0] + int(8 * s), knee[1]), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8 * s, (255, 255, 255), max(1, int(2 * s)), cv2.LINE_AA)

    # panel
    pw, ph = int(300 * s), int(150 * s)
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (pw, ph), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    col = (0, 200, 255) if counter.state == "DOWN" else (0, 255, 0)
    cv2.putText(frame, f"SQUATS: {counter.count}", (int(10 * s), int(45 * s)), cv2.FONT_HERSHEY_SIMPLEX,
                1.3 * s, (255, 255, 255), max(2, int(3 * s)), cv2.LINE_AA)
    cv2.putText(frame, f"state: {counter.state}", (int(10 * s), int(80 * s)), cv2.FONT_HERSHEY_SIMPLEX,
                0.7 * s, col, max(1, int(2 * s)), cv2.LINE_AA)
    txt = f"knee: {angle_s:.0f} deg" if angle_s is not None else "knee: -- (no legs)"
    cv2.putText(frame, txt, (int(10 * s), int(110 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * s,
                (255, 255, 255), max(1, int(2 * s)), cv2.LINE_AA)
    last = f"last depth: {counter.reps[-1].min_angle:.0f} deg" if counter.reps else f"{fps:.0f} FPS"
    cv2.putText(frame, last, (int(10 * s), int(138 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s,
                (200, 200, 200), max(1, int(2 * s)), cv2.LINE_AA)
    # angle bar with thresholds (60..180 deg)
    bx, by, bh = pw + int(10 * s), int(10 * s), ph - int(20 * s)
    cv2.rectangle(frame, (bx, by), (bx + int(14 * s), by + bh), (80, 80, 80), -1)
    to_y = lambda deg: int(by + bh * (180 - np.clip(deg, 60, 180)) / 120)
    for deg, c in ((counter.up_deg, (0, 255, 0)), (counter.down_deg, (0, 200, 255))):
        cv2.line(frame, (bx - 3, to_y(deg)), (bx + int(17 * s), to_y(deg)), c, 2)
    if angle_s is not None:
        cv2.rectangle(frame, (bx, to_y(angle_s)), (bx + int(14 * s), by + bh), col, -1)
    return frame


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="video path, or webcam index like 0")
    ap.add_argument("--model", default=str(ROOT / "models" / "student_sam3d.pt"))
    ap.add_argument("--conf", type=float, default=0.25, help="person detection confidence")
    ap.add_argument("--kpt-conf", type=float, default=0.5, help="hip/knee/ankle confidence to trust an angle")
    ap.add_argument("--down", type=float, default=100.0, help="knee angle below which you are DOWN")
    ap.add_argument("--up", type=float, default=160.0, help="knee angle above which you are UP")
    ap.add_argument("--confirm", type=int, default=3, help="consecutive frames needed to change state")
    ap.add_argument("--smooth", type=int, default=5, help="median window (frames)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--expected", type=int, help="true number of reps (for the evaluation log)")
    ap.add_argument("--out", type=Path, help="annotated video (default docs/demo/<name>_annotated.mp4)")
    ap.add_argument("--gif", type=Path, help="also write a small GIF demo here")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.model)
    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {args.source}")
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    name = "webcam" if isinstance(src, int) else Path(src).stem
    out = args.out or ROOT / "docs" / "demo" / f"{name}_annotated.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)

    counter = SquatCounter(down_deg=args.down, up_deg=args.up, confirm_frames=args.confirm, smooth=args.smooth)
    writer, gif_frames, rows = None, [], []
    i, t0, fps = 0, time.time(), 0.0
    while True:
        ok, frame = cap.read()
        if not ok or (args.max_frames and i >= args.max_frames):
            break
        t = time.time()
        r = model.predict(frame, conf=args.conf, imgsz=args.imgsz, device=args.device, verbose=False)[0]
        kpts = box = None
        n = len(r.boxes)
        if n and r.keypoints is not None:
            xyxy = r.boxes.xyxy.cpu().numpy()
            big = int(np.argmax((xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])))
            kpts, box = r.keypoints.data.cpu().numpy()[big], xyxy[big]
        raw, side = knee_angle(kpts, args.kpt_conf) if kpts is not None else (None, "-")
        smooth = counter.update(i, raw)
        fps = 0.9 * fps + 0.1 / max(time.time() - t, 1e-6) if i else 1 / max(time.time() - t, 1e-6)

        vis = draw(frame, kpts, box, counter, smooth, side, fps, args.kpt_conf)
        if writer is None:
            writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, vis.shape[1::-1])
        writer.write(vis)
        if args.gif and i % max(1, round(fps_in / 10)) == 0:  # ~10 fps GIF
            sc = 360 / vis.shape[1]
            gif_frames.append(cv2.cvtColor(cv2.resize(vis, None, fx=sc, fy=sc), cv2.COLOR_BGR2RGB))
        rows.append([i, round(i / fps_in, 3), n, side, None if raw is None else round(raw, 1),
                     None if smooth is None else round(smooth, 1), counter.state, counter.count])
        if args.show:
            cv2.imshow("squat counter", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        i += 1
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    base = out.with_suffix("")
    with open(f"{base}_frames.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame", "t_s", "n_persons", "side", "knee_raw", "knee_smooth", "state", "count"])
        w.writerows(rows)
    missing = sum(1 for r_ in rows if r_[4] is None)
    summary = {
        "source": (args.source if str(args.source).isdigit() else Path(args.source).name), "model": args.model, "frames": i, "video_fps": fps_in,
        "processing_fps": round(i / max(time.time() - t0, 1e-6), 1),
        "reps_counted": counter.count, "reps_expected": args.expected,
        "error": None if args.expected is None else counter.count - args.expected,
        "frames_without_knee_angle": missing,
        "settings": {"down_deg": args.down, "up_deg": args.up, "confirm_frames": args.confirm,
                     "smooth": args.smooth, "kpt_conf": args.kpt_conf, "det_conf": args.conf},
        "reps": [{"start_s": round(r_.start_frame / fps_in, 2), "bottom_s": round(r_.bottom_frame / fps_in, 2),
                  "end_s": round(r_.end_frame / fps_in, 2), "min_knee_deg": r_.min_angle} for r_ in counter.reps],
    }
    Path(f"{base}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if args.gif and gif_frames:
        from PIL import Image

        args.gif.parent.mkdir(parents=True, exist_ok=True)
        ims = [Image.fromarray(f) for f in gif_frames]
        ims[0].save(args.gif, save_all=True, append_images=ims[1:], duration=100, loop=0, optimize=True)
        print("gif:", args.gif)
    print(json.dumps({k: summary[k] for k in ("frames", "processing_fps", "reps_counted", "reps_expected",
                                              "error", "frames_without_knee_angle")}, indent=2))
    print("video:", out)


if __name__ == "__main__":
    main()
