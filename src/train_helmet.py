"""
FINE-TUNING — teach YOLO a new skill (helmet vs no-helmet).

"Fine-tuning" = take the pre-trained YOLO (it already knows shapes/edges from
millions of images) and continue training it on OUR labelled data so it learns
OUR classes. This is ~5 lines of real code; the hard part is the labelled data
(which src/make_helmet_dataset.py produced).

What happens when you run this:
  1. Load yolov8n.pt (pre-trained weights).
  2. Train on datasets/helmet/data.yaml for a few epochs.
  3. Validate on the held-out val set -> prints PRECISION / RECALL / mAP.
  4. Save the best model to models/helmet.pt for the pipeline to use.

Usage:
    .venv/bin/python -m src.make_helmet_dataset   # once, builds data
    .venv/bin/python -m src.train_helmet          # trains + reports metrics

CPU training is slow but this tiny dataset finishes in ~1-2 min. With a real
dataset + GPU you would raise epochs to 50-100.
"""
import shutil
from pathlib import Path

from . import config
from .logger import setup, get

log = get("TRAIN")
DATA  = config.ROOT / "datasets" / "helmet" / "data.yaml"
OUT   = config.ROOT / "models" / "helmet.pt"
RUNS  = config.ROOT / "runs"


def train(epochs=20, imgsz=320):
    from ultralytics import YOLO

    if not DATA.exists():
        log.error("No dataset. Run: .venv/bin/python -m src.make_helmet_dataset")
        return

    log.info("Loading base model yolov8n.pt for fine-tuning...")
    model = YOLO("yolov8n.pt")

    log.info("Training: %d epochs, imgsz=%d, data=%s (CPU)", epochs, imgsz, DATA)
    results = model.train(
        data=str(DATA),
        epochs=epochs,
        imgsz=imgsz,
        batch=16,
        project=str(RUNS),
        name="helmet",
        exist_ok=True,
        verbose=False,
        plots=False,
    )

    log.info("Validating best weights on the held-out set...")
    metrics = model.val(data=str(DATA), imgsz=imgsz, project=str(RUNS),
                        name="helmet_val", exist_ok=True, verbose=False)

    # Ultralytics exposes precision/recall/mAP on the results object.
    p  = float(metrics.box.mp)      # mean precision
    r  = float(metrics.box.mr)      # mean recall
    m50 = float(metrics.box.map50)  # mAP@0.5
    log.info("RESULT  precision=%.3f  recall=%.3f  mAP@0.5=%.3f", p, r, m50)

    # copy the best.pt out to a stable path for the pipeline
    best = RUNS / "helmet" / "weights" / "best.pt"
    if best.exists():
        OUT.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(best, OUT)
        log.info("Saved fine-tuned model -> %s", OUT)

    print("\n" + "=" * 56)
    print("  HELMET DETECTOR — TRAINING RESULT")
    print("=" * 56)
    print(f"  precision : {p:6.1%}   (helmet/no-helmet calls that were right)")
    print(f"  recall    : {r:6.1%}   (heads it found)")
    print(f"  mAP@0.5   : {m50:6.1%}   (overall detection quality)")
    print(f"  model     : {OUT}")
    print("=" * 56)
    print("  NOTE: synthetic demo data — proves the pipeline, not production")
    print("  accuracy. Swap in a real helmet dataset to get real numbers.")
    print("=" * 56)


def main():
    setup()
    log.info("=== HELMET DETECTOR FINE-TUNING ===")
    train()


if __name__ == "__main__":
    main()
