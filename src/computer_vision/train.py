import shutil
from pathlib import Path
from ultralytics import YOLO
from computer_vision.paths import MODELS_DIR, OUTPUT_DIR, get_device, write_training_yaml

BASE_MODEL = "yolo26n.pt"

def train(
    *,
    epochs: int = 100,
    batch: int = 8,
    imgsz: int = 640,
    name: str = "siteguard_training",
    patience: int = 20,
    smoke_test: bool = False,
    archive: bool = True,
) -> Path:

    if smoke_test:
        epochs, batch, patience, name = 1, 4, 0, "siteguard_smoke_test"

    data_yaml = write_training_yaml()
    device = get_device()

    model = YOLO(BASE_MODEL)
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        patience=patience,
        imgsz=imgsz,
        batch=batch,
        device=device,
        workers=0,
        seed=42,
        deterministic=True,
        optimizer="auto",
        pretrained=True,
        val=True,
        save=True,
        plots=True,
        project=str(OUTPUT_DIR / "training"),
        name=name,
        exist_ok=True,
        verbose=True,
    )

    run_dir = Path(model.trainer.save_dir)
    print("Training completed!")
    print("Run directory:", run_dir)
    print("Best checkpoint:", run_dir / "weights" / "best.pt")

    if archive:
        save_best(run_dir)

    return run_dir


def save_best(run_dir: Path | str, dest_name: str | None = None) -> Path:
    run_dir = Path(run_dir)
    best = run_dir / "weights" / "best.pt"
    assert best.exists(), f"Best checkpoint not found at {best}"

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    dest = MODELS_DIR / (dest_name or f"{run_dir.name}_best.pt")
    shutil.copy2(best, dest)

    print("Final model saved:")
    print(dest)
    print("Model size:", round(dest.stat().st_size / (1024 * 1024), 2), "MB")
    return dest
