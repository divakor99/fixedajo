"""Transfer pretrained YOLO weights into an architecture that has extra modules.

Ultralytics' ``model.load()`` matches state-dict keys by exact index, so inserting
a module (e.g. DySnakeRes in the backbone) shifts every later ``model.<i>.*`` key
and silently drops most of the pretrained weights. This script aligns the two
module lists by type with difflib and remaps the keys before loading, so only the
genuinely new modules stay randomly initialised.

Usage:
    python transfer_pretrained.py --yaml ultralytics/cfg/models/26/yolo26-p2-snake-dcn.yaml \
                                  --weights yolo26n.pt --out runs/init-snake-dcn.pt
"""
from __future__ import annotations

import argparse
import difflib
import sys
from pathlib import Path

import torch

# Make the local package importable when running from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ultralytics import YOLO  # noqa: E402


def _signature(module) -> tuple:
    """Type + parameter layout, so two blocks of the same class but different width differ."""
    params = tuple(sorted((k, tuple(v.shape)) for k, v in module.named_parameters()))
    return (type(module).__name__, params)


def build_index_map(old_model, new_model) -> dict[int, int]:
    """Map old Sequential indices to new ones by aligning module signatures."""
    old_sigs = [_signature(m) for m in old_model.model]
    new_sigs = [_signature(m) for m in new_model.model]
    sm = difflib.SequenceMatcher(a=old_sigs, b=new_sigs, autojunk=False)
    mapping: dict[int, int] = {}
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                mapping[i1 + k] = j1 + k
    return mapping


def transfer(yaml_path: str, weights: str, out: str | None = None) -> tuple[int, int]:
    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    old = ckpt["model"]
    new = YOLO(yaml_path).model

    mapping = build_index_map(old, new)
    old_sd = old.state_dict()
    new_sd = new.state_dict()
    loaded = 0
    for old_key, tensor in old_sd.items():
        parts = old_key.split(".")
        if len(parts) < 3 or parts[0] != "model" or not parts[1].isdigit():
            continue
        old_idx = int(parts[1])
        if old_idx not in mapping:
            continue
        new_key = ".".join(["model", str(mapping[old_idx]), *parts[2:]])
        if new_key in new_sd and new_sd[new_key].shape == tensor.shape:
            new_sd[new_key] = tensor
            loaded += 1

    missing, unexpected = new.load_state_dict(new_sd, strict=False)
    total = len(new_sd)
    print(f"{Path(yaml_path).name}: mapped {len(mapping)} modules, "
          f"loaded {loaded}/{total} tensors, "
          f"missing={len(missing)}, unexpected={len(unexpected)}")

    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        ckpt["model"] = new
        torch.save(ckpt, out)
        print(f"saved initialised model to {out}")
    return loaded, total


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--yaml", required=True)
    ap.add_argument("--weights", default="yolo26n.pt")
    ap.add_argument("--out", default=None, help="optional .pt to save the initialised model")
    a = ap.parse_args()
    transfer(a.yaml, a.weights, a.out)
