"""Full-length training for YOLO26-P2 + DySnakeRes + DCNv3Fast + SimAM (thesis run).

Run this from PyCharm (right-click -> Run 'train_simam') or from a terminal:

    python train_simam.py                  # 250 epochs, seed 0, exact recipe
    python train_simam.py --resume         # continue an interrupted run
    python train_simam.py --smoke          # 2 epochs on 10% of the data, imgsz 320

Why this file exists: it keeps every knob identical to the stock baseline
(detect/train-3) so the comparison is fair, prints a clean one-line progress
report per epoch (plus an ETA) so the PyCharm Run console shows where the run
is, and resumes from last.pt instead of restarting when a run is interrupted.

Recipe (do not change between baseline and variants):
    epochs 250, imgsz 640, batch 8, seed 0, optimizer auto, lr0 0.01,
    patience 100, close_mosaic 10, degrees 0, translate 0.1, scale 0.5,
    fliplr 0.5, flipud 0, mosaic 1.0, amp True, workers 0 (Windows).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

# Two OpenMP runtimes (MKL + torch/matplotlib) collide at plotting time on this
# box; without this the trainer dies right after the first labels.jpg (OMP #15).
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))  # always import the vendored ultralytics, never a pip-installed one

from ultralytics import YOLO  # noqa: E402

DATA = r"G:\jingyuan\data.yaml"
# default init: stock 6-class P2 baseline (runs\detect\train-3\weights\best.pt) transferred
# into the SimAM graph by transfer_pretrained.py -- carries backbone + neck + 6-class head.
INIT_WEIGHTS = ROOT / "runs" / "init" / "snake-dcn-simam-base250.pt"
PROJECT = ROOT / "runs" / "train"
NAME = "sdcn-simam-250"

T0 = time.time()


def parse_args() -> argparse.Namespace:
    """Parse command-line overrides (all defaults reproduce the thesis recipe)."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--epochs", type=int, default=250)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", default="0")
    p.add_argument("--name", default=NAME)
    p.add_argument("--resume", action="store_true", help="continue PROJECT/NAME/weights/last.pt")
    p.add_argument("--smoke", action="store_true", help="2 epochs, 10%% of data, imgsz 320 — plumbing check only")
    p.add_argument("--init", default=str(INIT_WEIGHTS), help="initial weights (.pt) to start from")
    p.add_argument("--fraction", type=float, default=1.0, help="train on a fraction of the training set")
    return p.parse_args()


def fmt_hms(seconds: float) -> str:
    """Format a duration in hours as a compact string."""
    return f"{seconds / 3600:.2f}h"


def on_fit_epoch_end(trainer) -> None:
    """Print one clean progress line per epoch (PyCharm Run console friendly)."""
    epoch = trainer.epoch + 1
    metrics = trainer.metrics or {}
    elapsed = time.time() - T0
    per_epoch = elapsed / max(epoch, 1)
    remaining = per_epoch * (trainer.epochs - epoch)
    map50 = metrics.get("metrics/mAP50(B)", float("nan"))
    map5095 = metrics.get("metrics/mAP50-95(B)", float("nan"))
    print(
        f"[{epoch:3d}/{trainer.epochs}] mAP50 {map50:.4f} | mAP50-95 {map5095:.4f} "
        f"| elapsed {fmt_hms(elapsed)} | ETA {fmt_hms(remaining)} | {per_epoch / 60:.1f} min/epoch",
        flush=True,
    )


def main() -> int:
    """Train (or resume) and report the final validation metrics."""
    args = parse_args()
    if args.smoke:
        args.epochs, args.fraction, args.imgsz = 2, 0.1, 320

    run_dir = PROJECT / args.name
    last = run_dir / "weights" / "last.pt"

    if args.resume or (last.is_file() and not args.smoke):
        if not last.is_file():
            print(f"[train] --resume given but {last} does not exist", flush=True)
            return 1
        print(f"[train] resuming {last}", flush=True)
        model = YOLO(str(last))
        model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
        model.train(resume=True)
    else:
        init_path = Path(args.init)
        assert init_path.is_file(), f"missing init weights: {init_path}"
        print(f"[train] init      : {init_path}", flush=True)
        print(f"[train] data      : {DATA}", flush=True)
        print(f"[train] run dir   : {run_dir}", flush=True)
        print(f"[train] schedule  : {args.epochs} epochs, imgsz {args.imgsz}, batch {args.batch}, seed 0", flush=True)
        model = YOLO(str(init_path))
        model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
        model.train(
            data=DATA,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            workers=0,
            seed=0,
            deterministic=True,
            optimizer="auto",
            lr0=0.01,
            patience=100,
            close_mosaic=10,
            degrees=0.0,
            translate=0.1,
            scale=0.5,
            fliplr=0.5,
            flipud=0.0,
            mosaic=1.0,
            amp=True,
            plots=True,
            val=True,
            save_period=-1,
            fraction=args.fraction,
            project=str(PROJECT),
            name=args.name,
            exist_ok=True,
        )

    best = run_dir / "weights" / "best.pt"
    summary = []
    if best.is_file():
        metrics = YOLO(str(best)).val(
            data=DATA, imgsz=args.imgsz, batch=args.batch, device=args.device, workers=0, plots=False
        )
        summary = [
            f"best      : {best}",
            f"P         : {metrics.box.mp:.4f}",
            f"R         : {metrics.box.mr:.4f}",
            f"mAP50     : {metrics.box.map50:.4f}",
            f"mAP50-95  : {metrics.box.map:.4f}",
        ]
    else:
        summary = [f"best      : {best} (missing)"]

    summary += [f"wall time : {fmt_hms(time.time() - T0)}", f"csv       : {run_dir / 'results.csv'}"]
    print("\n[train] ===== final =====", flush=True)
    for line in summary:
        print(f"[train] {line}", flush=True)
    (run_dir / "final_summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n[train] interrupted — rerun with --resume to continue from last.pt", flush=True)
        raise SystemExit(130)
