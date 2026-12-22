from pathlib import Path

from ultralytics import YOLO

from computer_vision.paths import OUTPUT_DIR, TEST_VIDEOS, get_device


def predict(
    weights: str | Path,
    source: str | Path | None = None,
    *,
    conf: float = 0.25,
    imgsz: int = 640,
    name: str = "predictions",
    vid_stride: int = 1,
):

    source = Path(source) if source is not None else TEST_VIDEOS
    device = get_device()

    model = YOLO(str(weights))
    results = model.predict(
        source=str(source),
        conf=conf,
        imgsz=imgsz,
        device=device,
        save=True,
        project=str(OUTPUT_DIR / "predictions"),
        name=name,
        exist_ok=True,
        stream=True,
        vid_stride=vid_stride,
    )

    count = 0
    for result in results:
        count += 1
        del result

    print(f"Prediction complete: {count} frames processed")
    return count
