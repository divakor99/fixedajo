"""Two-arm pilot: snake-dcn vs snake-dcn+SimAM, 30 epochs, seed 0, identical recipe.

Arm 1 resumes runs/pilot/pilot30-sdcn (already at epoch 21) from last.pt, same schedule/seed.
Arm 2 trains the SimAM variant from runs/init/snake-dcn-simam-n.pt.
Both are then compared, epoch-for-epoch, against the stock baseline CSV
(F:\projects-20260803T230408Z-1-001 - Copy - Copy\detect\train-3\results.csv) -- not retrained.
"""

import os
import sys
import time
from pathlib import Path

# Two OpenMP runtimes (MKL + torch/matplotlib) collide at plotting time on this box;
# without this the trainer aborts right after the first labels.jpg with OMP: Error #15.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from ultralytics import YOLO  # noqa: E402

COMMON = dict(
    data=r"G:\jingyuan\data.yaml",
    epochs=30,
    imgsz=640,
    batch=8,
    device=0,
    workers=0,
    seed=0,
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
    project=str(ROOT / "runs" / "pilot"),
    exist_ok=True,
)

ARM1_LAST = ROOT / "runs" / "pilot" / "pilot30-sdcn" / "weights" / "last.pt"

JOBS = [
    ("pilot30-sdcn-simam", ROOT / "runs" / "init" / "snake-dcn-simam-n.pt", False),
]

for name, obj, do_resume in JOBS:
    assert obj.is_file(), f"missing weights: {obj}"
    t0 = time.time()
    print(f"\n[pilot] ===== {name} start =====", flush=True)
    if do_resume:
        YOLO(str(obj)).train(resume=True)
    else:
        YOLO(str(obj)).train(name=name, **COMMON)
    print(f"[pilot] ===== {name} done in {(time.time() - t0) / 60:.1f} min =====", flush=True)

print("\n[pilot] all arms finished", flush=True)
