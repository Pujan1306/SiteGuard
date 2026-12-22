from pathlib import Path
from ultralytics import YOLO
from computer_vision.paths import OUTPUT_DIR, get_device, write_training_yaml


def evaluate(weights: str | Path, *, name: str = "val", imgsz: int = 640) -> dict[str, float]:
    data_yaml = write_training_yaml()
    device = get_device()

    model = YOLO(str(weights))
    metrics = model.val(
        data=str(data_yaml),
        split="val",
        workers=0,
        device=device,
        imgsz=imgsz,
        plots=True,
        project=str(OUTPUT_DIR / "evaluation"),
        name=name,
        verbose=True,
    )

    scores = {
        "precision": metrics.box.mp,
        "recall": metrics.box.mr,
        "mAP50": metrics.box.map50,
        "mAP50-95": metrics.box.map,
    }
    print(f"\n=== {Path(weights).parent.parent.name} ===")
    for k, v in scores.items():
        print(f"{k}: {v:.4f}")
    return scores


def compare(checkpoints: dict[str, str | Path]) -> dict[str, dict[str, float]]:
    return {label: evaluate(w, name=label) for label, w in checkpoints.items()}
