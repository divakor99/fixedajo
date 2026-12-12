import sys

sys.path.insert(
    0, r"F:\projects-20260803T230408Z-1-001 - Copy - Copy\new"
)  # folder CONTAINING the patched 'ultralytics' package
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "True"

from ultralytics import YOLO

CFG = r"FF:\projects-20260803T230408Z-1-001 - Copy - Copy\new\ultralytics\cfg\models\26\yolo26-p2-snake-dcn.yaml"  # scale letter (n/s/m) in the filename
WEIGHTS = r"F:\projects-20260803T230408Z-1-001 - Copy - Copy\new\best.pt"  # must be the SAME scale as the yaml
RUNS = r"F:\projects-20260803T230408Z-1-001 - Copy - Copy\new\runs\detect"
RUN_NAME = "train-p2_dcn-640"
DATA = r"G:\jingyuan\data.yaml"


def main():
    model = YOLO(CFG)
    model.load(WEIGHTS)  # check the log: "Transferred N/M items from pretrained weights"

    model.train(
        data=DATA,
        project=RUNS,
        name=RUN_NAME,
        exist_ok=False,
        epochs=250,
        device="cuda",
        patience=30,
        imgsz=512,
        batch=4,  # 2 GPUs; nbs=64 gives the same effective batch as the base
        nbs=64,
        # optimizer="auto",
        # lr0=0.01,
        # lrf=0.01,
        # momentum=0.937,
        # weight_decay=0.0005,
        # warmup_epochs=3,
        # cos_lr=False,
        # close_mosaic=10,
        # amp=True,  # set False only if the loss goes NaN
        # seed=0,
        # deterministic=True,
        # workers=0,
        # plots=True,
    )
    # validate THIS run's best weights
    best = YOLO(rf"{RUNS}\{RUN_NAME}\weights\best.pt")
    best.val(data=DATA, imgsz=512, batch=8, plots=True)


if __name__ == "__main__":
    main()
