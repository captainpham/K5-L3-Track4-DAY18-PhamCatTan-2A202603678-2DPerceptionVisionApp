"""Fine-tune yolov8n-pose on a dataset built by build_yolo.py and keep the evidence.

    python src/train.py --data datasets/cigpose/data.yaml --name student_cigpose
    python src/train.py --data datasets/sam3d/data.yaml   --name student_sam3d

Checkpoint selection uses val only (Ultralytics keeps best.pt by val fitness).
After training: results.csv -> docs/train-log-<name>.csv, args -> docs/train-args-<name>.yaml,
best.pt -> models/<name>.pt.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from common import ROOT


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="yolov8n-pose.pt")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16, help="RTX 3050 4GB: 16 at 640 fits with AMP")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--fraction", type=float, default=1.0, help="use a fraction of train (quick runs)")
    ap.add_argument("--device", default="0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--retries", type=int, default=5, help="NaN-guard restarts (resume from last.pt)")
    ap.add_argument("--resume", action="store_true", help="continue runs/pose/<name>/weights/last.pt if present")
    ap.add_argument("--amp", default="bf16", choices=["bf16", "fp16", "off"],
                    help="mixed precision. fp16 hit NaN in random batches on our RTX 3050 (BatchNorm stats got "
                         "poisoned -> val mAP 0); fp32 was stable but ~5x slower; bf16 has fp32's range at fp16 speed")
    args = ap.parse_args()

    import sys

    import torch
    from ultralytics import YOLO

    if sys.platform == "win32":  # keep Windows from idle-sleeping while this process runs
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # ES_CONTINUOUS | SYSTEM_REQUIRED

    def nan_guard(trainer):
        # Runs before validation/checkpointing, so a NaN epoch never overwrites last.pt.
        losses = list(trainer.tloss.values()) if isinstance(trainer.tloss, dict) else [trainer.tloss]
        bad = any(v is not None and not torch.isfinite(torch.as_tensor(v)).all() for v in losses)
        bad = bad or any(not torch.isfinite(t).all() for t in trainer.model.state_dict().values()
                         if t.is_floating_point())
        if bad:
            raise RuntimeError(f"NaN/inf loss or weights at epoch {trainer.epoch + 1}; "
                               "aborting so last.pt stays clean")

    run = ROOT / "runs" / "pose" / args.name
    last = run / "weights" / "last.pt"
    for attempt in range(1, args.retries + 1):
        resume = (attempt > 1 or args.resume) and last.exists()
        print(f"=== attempt {attempt}/{args.retries} ({'resume from ' + str(last) if resume else 'fresh start'})",
              flush=True)
        try:
            if resume:
                model = YOLO(str(last))
                model.add_callback("on_train_epoch_end", nan_guard)
                model.train(resume=True)
            else:
                model = YOLO(args.model)
                model.add_callback("on_train_epoch_end", nan_guard)
                model.train(data=str(args.data), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                            workers=args.workers, patience=args.patience, fraction=args.fraction,
                            device=args.device, seed=args.seed, deterministic=True,
                            amp={"bf16": "bf16", "fp16": True, "off": False}[args.amp],
                            project=str(ROOT / "runs" / "pose"), name=args.name, exist_ok=True,
                            fliplr=0.5, mosaic=1.0, close_mosaic=10, plots=True)
            break
        except RuntimeError as e:
            print(f"!!! attempt {attempt} failed: {e}", flush=True)
            if "CUDA" in str(e):
                # a CUDA fault poisons this process' context: let the caller restart the process
                raise SystemExit(3)
    else:
        raise SystemExit(f"training failed after {args.retries} attempts")

    docs, models = ROOT / "docs", ROOT / "models"
    docs.mkdir(exist_ok=True)
    models.mkdir(exist_ok=True)
    shutil.copy2(run / "results.csv", docs / f"train-log-{args.name}.csv")
    shutil.copy2(run / "args.yaml", docs / f"train-args-{args.name}.yaml")
    shutil.copy2(run / "weights" / "best.pt", models / f"{args.name}.pt")
    print(f"saved docs/train-log-{args.name}.csv, models/{args.name}.pt")


if __name__ == "__main__":
    main()
