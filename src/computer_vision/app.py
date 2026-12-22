import base64
import logging
import os
import tempfile
import threading
import uuid
from pathlib import Path

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from ultralytics import YOLO

from computer_vision.paths import MODELS_DIR, PROJECT_ROOT, get_device

MODEL_PATH = Path(os.environ.get("MODEL_PATH", str(MODELS_DIR / "siteguard_yolo26n_best.pt")))
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"
UPLOAD_DIR = Path(tempfile.gettempdir()) / "siteguard_uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

VIDEO_TYPES = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model weights not found: {MODEL_PATH}")

logger = logging.getLogger("uvicorn.error")
model = YOLO(str(MODEL_PATH))
device = get_device()
lock = threading.Lock()
app = FastAPI(title="SiteGuard API")
_predictor = None


def clamp_conf(conf: float) -> float:
    return min(max(conf, 0.01), 0.95)


def get_predictor():
    """Build the inference predictor once and reuse it for every frame.

    Calling model.predict() per frame creates a new predictor each time,
    re-running warmup and churning GPU memory until OOM on long videos.
    """
    global _predictor
    with lock:
        if _predictor is None:
            model.predict(
                np.zeros((640, 640, 3), dtype=np.uint8),
                conf=0.25,
                imgsz=640,
                device=device,
                verbose=False,
            )
            _predictor = model.predictor
        return _predictor


def detect(frame: np.ndarray, conf: float):
    """Run the model on one frame and return the annotated image + detections."""
    predictor = get_predictor()
    with lock:
        predictor.args.conf = clamp_conf(conf)
        try:
            result = predictor(frame)[0]
        except Exception:
            if device == "cuda":
                torch.cuda.empty_cache()
            result = predictor(frame)[0]

    detections = []
    for box in result.boxes:
        class_id = int(box.cls[0])
        detections.append(
            {
                "class_id": class_id,
                "label": str(result.names[class_id]),
                "confidence": round(float(box.conf[0]), 3),
                "box": [round(float(v), 1) for v in box.xyxy[0]],
            }
        )
    return result.plot(), detections


def to_jpeg(frame: np.ndarray, quality: int = 85) -> bytes:
    _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buffer.tobytes()


@app.get("/api/health")
@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": MODEL_PATH.name,
        "device": device,
        "classes": [
            {"id": int(i), "name": str(name)}
            for i, name in sorted(model.names.items())
        ],
    }


@app.post("/api/predict/image")
async def predict_image(file: UploadFile = File(...), conf: float = Form(0.25)):
    data = await file.read()
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if frame is None:
        raise HTTPException(400, "Could not read this image.")

    annotated, detections = await run_in_threadpool(detect, frame, conf)
    height, width = frame.shape[:2]
    image = base64.b64encode(to_jpeg(annotated)).decode()

    return {
        "filename": file.filename,
        "width": width,
        "height": height,
        "count": len(detections),
        "detections": detections,
        "image": f"data:image/jpeg;base64,{image}",
    }


@app.post("/api/video")
async def upload_video(file: UploadFile = File(...)):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in VIDEO_TYPES:
        raise HTTPException(400, "Unsupported video type.")

    video_id = uuid.uuid4().hex
    path = UPLOAD_DIR / f"{video_id}{suffix}"
    with path.open("wb") as output:
        while chunk := await file.read(1024 * 1024):
            output.write(chunk)

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        path.unlink(missing_ok=True)
        raise HTTPException(400, "Could not read this video.")

    info = {
        "id": video_id,
        "filename": file.filename,
        "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": round(capture.get(cv2.CAP_PROP_FPS), 2),
        "frames": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        "stream_url": f"/api/video/{video_id}/stream",
    }
    capture.release()
    return info


def resize_frame(frame: np.ndarray) -> np.ndarray:
    height, width = frame.shape[:2]
    if width > 960:
        return cv2.resize(frame, (960, int(height * 960 / width)))
    return frame


def frame_chunk(frame: np.ndarray, conf: float) -> bytes:
    annotated, _ = detect(resize_frame(frame), conf)
    jpeg = to_jpeg(annotated, 80)
    return b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"


def stream_frames(path: Path, conf: float, first_chunk: bytes):
    capture = cv2.VideoCapture(str(path))
    failures = 0
    try:
        yield first_chunk
        capture.read()  # skip the frame already sent above
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            try:
                chunk = frame_chunk(frame, conf)
                failures = 0
            except Exception:
                failures += 1
                logger.exception("Frame inference failed (%d)", failures)
                if failures >= 5:
                    break
                try:
                    chunk = (
                        b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                        + to_jpeg(resize_frame(frame), 80)
                        + b"\r\n"
                    )
                except Exception:
                    logger.exception("Could not encode fallback frame")
                    break
            yield chunk
    finally:
        capture.release()
        path.unlink(missing_ok=True)


@app.get("/api/video/{video_id}/stream")
def stream_video(video_id: str, conf: float = 0.25):
    valid_id = len(video_id) == 32 and video_id.isalnum()
    files = list(UPLOAD_DIR.glob(f"{video_id}.*")) if valid_id else []
    if not files:
        raise HTTPException(404, "Video not found. Please upload it again.")

    conf = clamp_conf(conf)
    capture = cv2.VideoCapture(str(files[0]))
    ok, frame = capture.read()
    capture.release()
    try:
        if not ok:
            raise HTTPException(400, "Could not read this video.")
        first_chunk = frame_chunk(frame, conf)
    except HTTPException:
        files[0].unlink(missing_ok=True)
        raise
    except Exception:
        logger.exception("Could not process first video frame")
        files[0].unlink(missing_ok=True)
        raise HTTPException(500, "Could not process this video.")

    return StreamingResponse(
        stream_frames(files[0], conf, first_chunk),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")
else:

    @app.get("/")
    def frontend_missing():
        return {"message": "Frontend not built. Run 'npm install && npm run build' in frontend/."}
