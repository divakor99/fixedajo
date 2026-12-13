"""Kaggle launcher - YOLO26-l P2 + DySnakeRes + DCNv3Fast + SimAM (6-class wafer).

Copy this file into /kaggle/working and run it as a script/notebook cell.

Notes
-----
* Uses the repo's own ultralytics (the folder you uploaded), so the custom
  modules (DySnakeRes, DCNv3Fast, SimAM) come from that package - no patching.
* CFG is the **l** variant with SimAM inserted at layers 21 / 26 / 31.
  SimAM has zero parameters, so the count must equal the plain l snake-dcn
  build: 32,833,647 params at nc=6, 36 layers, end2end=True, reg_max=1.
  The script asserts this before training so a wrong YAML fails loudly.
* WEIGHTS is the previously trained l snake-dcn baseline. Because SimAM adds
  three layers, a plain `YOLO(CFG).load(WEIGHTS)` transfers only the layers
  *before* the first SimAM (layer 21) - everything after is index-shifted and
  silently dropped. If `transfer_pretrained.py` ships next to the ultralytics
  folder, we use it to align by module type + shapes instead. Watch the log
  line "Transferred N/M items": aligned transfer should be well above half.
"""

import sys
from pathlib import Path

import torch
from ultralytics import YOLO
from ultralytics.nn.modules.block import (  # noqa: F401
    DySnakeRes, DCNv3Fast, DCNv3, DySnakeConv, _SnakeBranch,
)
try:  # SimAM lives in modules/conv.py; imported here so the name is visible too
    from ultralytics.nn.modules.block import SimAM  # noqa: F401
except ImportError:  # pragma: no cover
    from ultralytics.nn.modules.conv import SimAM  # noqa: F401
from ultralytics.nn.tasks import guess_model_scale


DATA     = "/kaggle/working/jingyuan/data.yaml"
WEIGHTS  = "/kaggle/working/best.pt"
CFG      = "/kaggle/working/ultralytics-main/ultralytics/cfg/models/26/yolo26l-p2-snake-dcn-simam.yaml"
PROJ     = "/kaggle/working/runs/detect"
RUN_NAME = "train-512-ft-simam"

# aligned init (type + shape matching) if the helper is available next to the repo
TRANSFER_SCRIPT = Path("/kaggle/working/ultralytics-main/transfer_pretrained.py")
ALIGNED_PT      = Path("/kaggle/working/best-simam-init.pt")
USE_ALIGNED_TRANSFER = True

DEVICE = [0, 1]
NGPU   = len(DEVICE)
BATCH  = 8          # per-GPU; effective 16 across 2 GPUs, nbs=64 -> 4 accum steps
IMGSZ  = 640

# expected build for this YAML at scale l
EXP_PARAMS = 32_833_647
EXP_LAYERS = 36


def build_init():
    """Return the path of the checkpoint to start from."""
    if USE_ALIGNED_TRANSFER and TRANSFER_SCRIPT.is_file():
        if not ALIGNED_PT.is_file():
            print(f"[init] aligned transfer -> {ALIGNED_PT}", flush=True)
            sys.path.insert(0, str(TRANSFER_SCRIPT.parent))
            from transfer_pretrained import transfer  # local helper, not part of the package
            loaded, total = transfer(str(CFG), str(WEIGHTS), str(ALIGNED_PT))
            print(f"[init] mapped {loaded}/{total} tensors", flush=True)
        else:
            print(f"[init] reusing existing aligned checkpoint {ALIGNED_PT}", flush=True)
        return ALIGNED_PT
    print("[init] transfer_pretrained.py not found -> plain index-based .load()", flush=True)
    print("[init] NOTE: layers after the first SimAM will not transfer.", flush=True)
    return Path(WEIGHTS)


def main():
    print(f"Ultralytics | device={DEVICE} | batch={BATCH}/gpu | imgsz={IMGSZ}", flush=True)
    print("python:", sys.executable, flush=True)
    print("ultralytics from:", __import__("ultralytics").__file__, flush=True)
    print("cuda devices:", torch.cuda.device_count(), flush=True)

    assert torch.cuda.is_available(), "CUDA not available"
    assert Path(DATA).exists(),    f"missing {DATA}"
    assert Path(WEIGHTS).exists(), f"missing {WEIGHTS}"
    assert Path(CFG).exists(),     f"missing {CFG}"
    print("model scale:", guess_model_scale(CFG), flush=True)

    init_path = build_init()
    model = YOLO(str(CFG)).load(str(init_path))   # check log: "Transferred N/M items"

    head = model.model.model[-1]
    n_params = sum(p.numel() for p in model.model.parameters())
    print("names:", model.names, flush=True)
    print("head:", type(head).__name__,
          "reg_max=", getattr(head, "reg_max", None),
          "end2end=", getattr(head, "end2end", None), flush=True)
    print(f"params: {n_params:,}  layers: {len(model.model.model)}", flush=True)
    assert n_params == EXP_PARAMS, f"unexpected param count {n_params:,} (want {EXP_PARAMS:,})"
    assert len(model.model.model) == EXP_LAYERS, f"unexpected layer count {len(model.model.model)}"

    model.train(
        data=DATA,
        project=PROJ,
        name=RUN_NAME,
        exist_ok=False,
        epochs=250,
        device=DEVICE,
        patience=100,
        imgsz=IMGSZ,
        batch=BATCH,
        nbs=64,
        # optimizer="auto",
        # lr0=0.01,
        # lrf=0.01,
        # momentum=0.937,
        # weight_decay=0.0005,
        # warmup_epochs=3,
        # cos_lr=False,
        # close_mosaic=10,
        # amp=True,    # set False only if the loss goes NaN
        # seed=0,
        # deterministic=True,
        # workers=0,
        # plots=True,
    )


if __name__ == "__main__":
    main()
