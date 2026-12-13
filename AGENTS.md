# AGENTS.md

Guidance for agents working in this folder (`F:\projects-20260803T230408Z-1-001 - Copy - Copy\new`).

## What this is

A vendored copy of the working Ultralytics tree used for the wafer-defect thesis: **stock YOLO26-P2 plus two custom modules**, `DySnakeRes` (backbone) and `DCNv3Fast` (P3/P4 head outputs). It was copied here so the configs could be fixed without touching the historical runs. `new\ultralytics` is the authoritative package — import this one, not any pip-installed `ultralytics`.

Task: 6-class detection, dataset `G:\jingyuan\data.yaml`. Goal is a fair comparison against the stock YOLO26-P2 baseline (same data, recipe, epochs, seed).

## Environment

- Windows, PowerShell. `torch` + CUDA already installed; use `python` from PATH.
- Run Python **from `new\`** so `''`/`new` resolves to the local package:
  ```powershell
  cd "F:\projects-20260803T230408Z-1-001 - Copy - Copy\new"
  python -c "import ultralytics; print(ultralytics.__file__)"
  ```
- `workers=0` on Windows to avoid DataLoader spawn issues.

## Configs (`ultralytics\cfg\models\26\`)

| File | Contents | Params (nc=6) |
|---|---|---:|
| `yolo26-p2.yaml` | stock P2 baseline (do not edit) | 2,662,400 |
| `yolo26-p2-snake-dcn.yaml` | full: P2 + DySnakeRes (layer 7) + DCNv3Fast (24, 28) | 3,032,975 |
| `yolo26-p2-snake-dcn-simam.yaml` | full + SimAM (layers 21, 26, 31; parameter-free) | 3,032,975 |
| `yolo26-p2-dcn-only.yaml` | ablation: DCN, no snake | 2,730,120 |
| `yolo26-p2-snake-only.yaml` | ablation: snake, no DCN (Identity at 24/28) | 2,820,151 |
| `yolo26m-p2-snake-dcn.yaml` | full, scale **m** (`[0.50, 1.00, 512]`) | 26,976,111 |
| `yolo26l-p2-snake-dcn.yaml` | full, scale **l** (`[1.00, 1.00, 512]`) | 32,833,647 |

The full variant graph: Detect `[[20,24,28,31]]` (P2–P5), `nc: 6`.

## Non-negotiable invariants

These are why earlier modified runs underperformed the stock baseline. Keep them for any parity comparison:

1. `end2end: True` and `reg_max: 1` in every P2/26 config. Ultralytics defaults here are `end2end=None` (one-to-many + NMS) and `reg_max=16` (DFL) — see `ultralytics/nn/tasks.py:1796-1797`.
2. Neck `C3k2` blocks use `c3k=True` (the second YAML arg), matching stock; do not set `c3k=False`.
3. P5 block 31 stays `[1024, True, 0.5, True]` (attn on), matching stock.

## Pretrained weight transfer — the big trap

`model.load()` matches state-dict keys by exact index. Inserting `DySnakeRes` at layer 7 shifts every later `model.<i>.*`, silently dropping the P5 backbone, neck and head (only ~138 of 582 tensors load). Always go through `transfer_pretrained.py`, which aligns modules by type + parameter shapes:

```powershell
python transfer_pretrained.py `
  --yaml ultralytics/cfg/models/26/yolo26-p2-snake-dcn.yaml `
  --weights yolo26n.pt `
  --out runs\init\snake-dcn-n.pt
```

Then train `runs\init\snake-dcn-n.pt` with the normal recipe.

- Use scale-matched weights: `yolo26n.pt` for n configs; `yolo26m.pt` for m (present at the workspace root); l needs `yolo26l.pt` or a trained l baseline.
- Preferred init is a trained **6-class** P2 baseline checkpoint (it recovers head/neck too), not the 80-class stock checkpoint.
- Do **not** resume from `runs\detect\train-p2_dcn-norot\weights\best.pt`: it was trained with `reg_max=16` / non-end2end, so its Detect head is incompatible. Reinitialise instead.

## Scale naming

`ultralytics/nn/tasks.py:2005-2040` infers the scale from the filename (`guess_model_scale`, regex `yolo(e-)?[v]?\d+([nslmx])`). A name without a scale char (`yolo26-p2-snake-dcn.yaml`) warns "no model scale passed" and builds scale `n`. For m/l use the `yolo26m-…` / `yolo26l-…` files. Check with:

```powershell
python -c "from ultralytics.nn.tasks import guess_model_scale as g; print(g(r'ultralytics/cfg/models/26/yolo26m-p2-snake-dcn.yaml'))"
```

## Training

Baseline first, then variants initialised from it:

```python
import sys; sys.path.insert(0, r"F:\projects-20260803T230408Z-1-001 - Copy - Copy\new")
from ultralytics import YOLO

model = YOLO(r"F:\...\new\ultralytics\cfg\models\26\yolo26-p2.yaml").load(r"F:\...\new\yolo26n.pt")
model.train(
    data=r"G:\jingyuan\data.yaml",
    epochs=250, imgsz=640, batch=8, device=0, workers=0,
    seed=0, optimizer="auto", lr0=0.01, patience=100,
    close_mosaic=10, degrees=0.0, translate=0.1, scale=0.5,
    fliplr=0.5, flipud=0.0, mosaic=1.0, amp=True,
)
```

Keep every knob identical across baseline and variants; only the YAML changes. Batch 8 is known to fit a 640 input on the current GPU.

## Validation checklist before claiming a result

```powershell
python -c "
import sys, torch; sys.path.insert(0,'.')
from ultralytics import YOLO
m=YOLO(r'ultralytics/cfg/models/26/yolo26-p2-snake-dcn.yaml').model.eval()
print(sum(p.numel() for p in m.parameters()), len(m.model), m.model[-1].end2end, m.model[-1].reg_max)
with torch.no_grad(): m(torch.zeros(1,3,320,320))
"
```

Expect `3,032,975 33 True 1` for the n full variant, and a forward pass without error.

## Do not

- Do not edit `ultralytics/nn/modules/block.py` (`DCNv3Fast`, `DySnakeRes`, `_SnakeBranch`) without re-running the build/forward check for all configs.
- Do not commit `runs/`, `*.pt` weights, or `__pycache__`.
- Do not add lightweight backbones (ShuffleNetV2 / MobileNetV3 / GhostNet) as a fix: the bottleneck is the `grid_sample`-based DCN/Snake ops and small-defect features, not backbone capacity.
