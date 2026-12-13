"""Epoch-for-epoch comparison: snake-dcn vs snake-dcn+SimAM vs stock baseline CSV.

Stock baseline is NOT retrained -- its results.csv is read directly:
  F:\\projects-20260803T230408Z-1-001 - Copy - Copy\\detect\\train-3\\results.csv
"""

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

RUNS = {
    "snake-dcn": ROOT / "runs" / "pilot" / "pilot30-sdcn" / "results.csv",
    "snake-dcn+simam": ROOT / "runs" / "pilot" / "pilot30-sdcn-simam" / "results.csv",
    "stock-p2 (train-3)": Path(r"F:\projects-20260803T230408Z-1-001 - Copy - Copy\detect\train-3\results.csv"),
}

KEYS = [
    ("precision", "metrics/precision(B)"),
    ("recall", "metrics/recall(B)"),
    ("mAP50", "metrics/mAP50(B)"),
    ("mAP50-95", "metrics/mAP50-95(B)"),
]


def load(path):
    if not path.is_file():
        return []
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    return [{k: float(r[v]) for k, v in KEYS} for r in rows]


data = {name: load(path) for name, path in RUNS.items()}
n = max((len(v) for v in data.values()), default=0)

print(f"{'ep':>3} | " + " | ".join(f"{name:>19}" for name in data))
print(f"{'':>3} | " + " | ".join(f"{'mAP50  mAP50-95':>19}" for _ in data))
print("-" * (6 + 22 * len(data)))
for i in range(n):
    cells = []
    for name in data:
        rows = data[name]
        cells.append(f"{rows[i]['mAP50']:.4f}  {rows[i]['mAP50-95']:.4f}" if i < len(rows) else f"{'--':>14}")
    print(f"{i + 1:>3} | " + " | ".join(cells))

print()
for name, rows in data.items():
    if not rows:
        continue
    best = max(rows, key=lambda r: r["mAP50-95"])
    ep = rows.index(best) + 1
    print(
        f"{name:<20} best mAP50-95 {best['mAP50-95']:.4f} @ep{ep}  "
        f"mAP50 {best['mAP50']:.4f}  P {best['precision']:.4f}  R {best['recall']:.4f}  (epochs logged {len(rows)})"
    )

if len(data.get("snake-dcn", [])) and len(data.get("snake-dcn+simam", [])):
    a, b = data["snake-dcn"], data["snake-dcn+simam"]
    common = min(len(a), len(b))
    print(f"\nSimAM delta over last {common} epochs (simam - snake-dcn):")
    for i in range(common):
        d = b[i]["mAP50-95"] - a[i]["mAP50-95"]
        print(f"  ep{i + 1:>2}  {d:+.4f}")
