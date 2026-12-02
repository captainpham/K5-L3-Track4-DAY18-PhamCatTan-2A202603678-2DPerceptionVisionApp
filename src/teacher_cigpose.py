"""Teacher: person detector (Ultralytics YOLO) + CIGPose ONNX -> unified COCO-17 JSONL.

    python src/teacher_cigpose.py --pose weights/teacher/cigpose-x_coco-ubody_384x288.onnx

Resumable: images already present in --out are skipped, so the job can be
stopped and restarted. Every detected person (det_score >= --det-conf) is kept;
filtering by confidence happens later in build_yolo.py / evaluate.py.

Pre/post-processing follows MMPose's top-down pipeline (bbox * 1.25, fixed
aspect ratio, affine warp with padding, SimCC argmax decode), as in the
Apache-2.0 cigpose-onnx wrapper (github.com/namas191297/cigpose-onnx), but uses
a padded affine warp instead of a clipped crop so people at the image border
are not distorted.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from common import DEFAULT_DATA_ROOT, PSEUDO_DIR, ROOT, list_images

MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)


def imread(path: Path) -> np.ndarray | None:
    """Same decoding as Ultralytics' patched cv2.imread (np.fromfile + imdecode)."""
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def make_session(model_path: Path, device: str):
    import onnxruntime as ort

    providers = ["CPUExecutionProvider"]
    if device == "cuda":
        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()  # use CUDA/cuDNN DLLs shipped with torch / nvidia-* wheels
            except Exception as e:  # pragma: no cover
                print("preload_dlls failed:", e)
        if "CUDAExecutionProvider" in ort.get_available_providers():
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            print("WARNING: CUDAExecutionProvider unavailable, CIGPose runs on CPU")
    sess = ort.InferenceSession(str(model_path), providers=providers)
    meta = json.loads(sess.get_modelmeta().custom_metadata_map.get("cigpose_meta", "{}") or "{}")
    in_w, in_h = int(meta.get("input_w", 192)), int(meta.get("input_h", 256))
    split = float(meta.get("split_ratio", 2.0))
    inp = sess.get_inputs()[0]
    dynamic_batch = not isinstance(inp.shape[0], int)
    print(f"pose model {model_path.name}: input {in_w}x{in_h}, split_ratio {split}, "
          f"dynamic batch {dynamic_batch}, providers {sess.get_providers()}")
    return sess, inp.name, in_w, in_h, split, dynamic_batch


def box_to_center_scale(box, in_w, in_h, padding=1.25):
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    w, h = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    aspect = in_w / in_h
    if w > h * aspect:
        h = w / aspect
    else:
        w = h * aspect
    return np.array([cx, cy]), np.array([w * padding, h * padding])


def warp(frame, center, scale, in_w, in_h):
    sx, sy = in_w / scale[0], in_h / scale[1]  # equal by construction
    m = np.array([[sx, 0, in_w / 2 - center[0] * sx],
                  [0, sy, in_h / 2 - center[1] * sy]], dtype=np.float32)
    crop = cv2.warpAffine(frame, m, (in_w, in_h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)
    return ((rgb - MEAN) / STD).transpose(2, 0, 1)


def decode(simcc_x, simcc_y, split, centers, scales, in_w, in_h):
    """SimCC argmax -> frame coordinates. Returns (N, K, 3) [x, y, score]."""
    xs = simcc_x.argmax(-1).astype(np.float32) / split
    ys = simcc_y.argmax(-1).astype(np.float32) / split
    scores = np.minimum(simcc_x.max(-1), simcc_y.max(-1))
    fx = centers[:, None, 0] + (xs / in_w - 0.5) * scales[:, None, 0]
    fy = centers[:, None, 1] + (ys / in_h - 0.5) * scales[:, None, 1]
    return np.stack([fx, fy, scores], -1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--pose", type=Path,
                    default=ROOT / "weights" / "teacher" / "cigpose-x_coco-ubody_384x288.onnx")
    ap.add_argument("--det", default="yolo11x.pt", help="Ultralytics detection weights (COCO, class 0 = person)")
    ap.add_argument("--det-conf", type=float, default=0.25)
    ap.add_argument("--det-imgsz", type=int, default=640)
    ap.add_argument("--max-persons", type=int, default=20)
    ap.add_argument("--batch", type=int, default=16, help="person crops per pose forward pass")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--ids", type=Path, help="optional txt file of image ids to process (e.g. a split)")
    ap.add_argument("--limit", type=int, default=0, help="process at most N new images (0 = all)")
    ap.add_argument("--out", type=Path, default=PSEUDO_DIR / "cigpose.jsonl")
    args = ap.parse_args()

    import torch  # noqa: F401  (loads CUDA DLLs before onnxruntime)
    from ultralytics import YOLO

    images = list_images(args.data_root)
    if args.ids:
        wanted = [l.strip() for l in args.ids.read_text(encoding="utf-8").splitlines() if l.strip()]
        images = {k: images[k] for k in wanted if k in images}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.out.exists():
        with open(args.out, encoding="utf-8") as f:
            done = {json.loads(l)["id"] for l in f if l.strip()}
    todo = [(k, p) for k, p in images.items() if k not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(images)} images, {len(done)} already labelled, {len(todo)} to do")
    if not todo:
        return

    detector = YOLO(args.det)
    dev = 0 if args.device == "cuda" and torch.cuda.is_available() else "cpu"
    sess, in_name, in_w, in_h, split, dyn = make_session(args.pose, args.device)
    batch = args.batch if dyn else 1

    t_det = t_pose = 0.0
    n_persons = 0
    t0 = time.time()
    with open(args.out, "a", encoding="utf-8") as f:
        for i, (rid, path) in enumerate(todo, 1):
            frame = imread(path)
            if frame is None:
                print("cannot read", path)
                continue
            h, w = frame.shape[:2]

            t = time.time()
            res = detector.predict(frame, classes=[0], conf=args.det_conf, imgsz=args.det_imgsz,
                                   device=dev, verbose=False)[0]
            t_det += time.time() - t
            boxes = res.boxes.xyxy.cpu().numpy() if len(res.boxes) else np.zeros((0, 4))
            confs = res.boxes.conf.cpu().numpy() if len(res.boxes) else np.zeros((0,))
            order = np.argsort(-confs)[: args.max_persons]
            boxes, confs = boxes[order], confs[order]

            persons = []
            t = time.time()
            for s in range(0, len(boxes), batch):
                bb = boxes[s:s + batch]
                cs = [box_to_center_scale(b, in_w, in_h) for b in bb]
                centers = np.stack([c for c, _ in cs])
                scales = np.stack([sc for _, sc in cs])
                x = np.stack([warp(frame, c, sc, in_w, in_h) for c, sc in cs]).astype(np.float32)
                sx, sy = sess.run(None, {in_name: x})
                kp = decode(sx, sy, split, centers, scales, in_w, in_h)[:, :17]
                for b, c, k in zip(bb, confs[s:s + batch], kp):
                    persons.append({"bbox": [float(v) for v in b], "det_score": float(c),
                                    "kpts": [[round(float(a), 2), round(float(b_), 2), round(float(sc), 4)]
                                             for a, b_, sc in k]})
            t_pose += time.time() - t
            n_persons += len(persons)

            f.write(json.dumps({"id": rid, "file": path.name, "width": w, "height": h,
                                "persons": persons}) + "\n")
            if i % 100 == 0 or i == len(todo):
                f.flush()
                el = time.time() - t0
                print(f"[{i}/{len(todo)}] {i / el:.1f} img/s  eta {(len(todo) - i) / (i / el) / 60:.1f} min  "
                      f"det {1000 * t_det / i:.0f} ms/img  pose {1000 * t_pose / max(n_persons, 1):.1f} ms/person",
                      flush=True)

    stats = {"pose_model": args.pose.name, "detector": args.det, "images": len(todo), "persons": n_persons,
             "det_ms_per_img": 1000 * t_det / len(todo), "pose_ms_per_person": 1000 * t_pose / max(n_persons, 1),
             "device": args.device, "batch": batch}
    stats_path = args.out.with_suffix(".stats.json")
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
