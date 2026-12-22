<div align="center">

# 🦺 SiteGuard

### Real-time construction-site PPE detection — from notebook to browser

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLO26n-111827)](https://docs.ultralytics.com/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.168-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![TypeScript](https://img.shields.io/badge/TypeScript-strict-3178C6?logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![Tailwind CSS](https://img.shields.io/badge/Tailwind_CSS-v4-06B6D4?logo=tailwindcss&logoColor=white)](https://tailwindcss.com/)
[![Docker](https://img.shields.io/badge/Docker-one_command-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Upload a site photo or video → the trained YOLO26n model labels it live in your browser.**

[Quick start](#-quick-start) · [Model results](#-model-results) · [API](#-api-reference) · [Troubleshooting](#-troubleshooting)

</div>

---

<p align="center">
  <img src="docs/assets/siteguard-ui.png" alt="SiteGuard web interface showing PPE detections" width="100%" />
</p>

---

## 📖 Table of Contents

- [What is SiteGuard?](#-what-is-siteguard)
- [At a Glance](#-at-a-glance)
- [Quick Start](#-quick-start)
- [How It Works](#-how-it-works)
- [Repository Contents](#-repository-contents)
- [Model Results](#-model-results)
- [Dataset](#-dataset)
- [Training & Reproducing the Model](#-training--reproducing-the-model)
- [API Reference](#-api-reference)
- [Frontend](#-frontend)
- [Docker](#-docker)
- [Configuration](#-configuration)
- [Troubleshooting](#-troubleshooting)
- [Limitations & Safety](#-limitations--safety)
- [License & Credits](#-license--credits)

---

## 🔍 What is SiteGuard?

**SiteGuard** is an end-to-end computer-vision demo for construction-site safety. It detects
personal protective equipment (PPE), workers and forklifts, and flags missing-PPE violations in
images and videos.

It is built around a fine-tuned **YOLO26n** detector trained on a custom **12-class PPE dataset**,
served by a **FastAPI** backend and a **TypeScript + Tailwind CSS** frontend. The trained model,
the complete web app and a one-command Docker setup are included in this repository.

| Capability | What it does |
| --- | --- |
| 🖼️ **Image detection** | Upload a photo → annotated image, object count, and confidence-sorted detections. |
| 🎥 **Live video labeling** | Upload a video → labeled frames stream back as MJPEG and play directly in the browser. |
| 🎚️ **Confidence control** | Move the threshold slider (0.05–0.90) to trade precision for recall; results re-run automatically. |
| 🧠 **12 safety classes** | PPE (`helmet`, `gloves`, `vest`, `boots`, `goggles`), people, forklifts, and missing-PPE labels. |
| 📦 **One server** | FastAPI serves both the JSON/MJPEG API and the production frontend build. |
| 🐳 **One command** | `docker compose up --build` builds the frontend, installs CPU PyTorch and starts the app. |
| 🧱 **Small stack** | No frontend framework, no database, no external services. Just Python + TypeScript + Docker. |

> **No dataset required for the demo.** The trained weights are committed at
> `models/siteguard_yolo26n_best.pt`, so Docker can run inference immediately.

---

## ⚡ At a Glance

| | |
| --- | --- |
| **Task** | Object detection (12 classes) |
| **Model** | YOLO26n, 2,508,480 parameters, 5.9 GFLOPs |
| **Input size** | 640 × 640 |
| **Validation mAP@50** | **0.755** |
| **Validation mAP@50-95** | **0.545** |
| **Precision / Recall** | 0.866 / 0.703 |
| **Training data** | 800 images (train) + 200 images (validation) |
| **Model file** | 5.2 MB (`models/siteguard_yolo26n_best.pt`) |
| **Backend** | FastAPI + Uvicorn |
| **Frontend** | TypeScript, Tailwind CSS v4, Vite (Rolldown) |
| **Deployment** | Docker Compose, CPU PyTorch, port `8000` |

---

## 🚀 Quick Start

### Requirements

- [Docker Desktop](https://www.docker.com/products/docker-desktop/) with Docker Compose v2.
- No Python, Node.js, CUDA or dataset installation required for the demo.

### Run everything

```bash
git clone https://github.com/Pujan1306/SiteGuard.git
cd SiteGuard
docker compose up --build
```

Open **http://localhost:8000** and upload an image or video.

That one command:

1. Builds the TypeScript/Tailwind frontend with **Vite + Rolldown**.
2. Installs **CPU PyTorch**, Ultralytics, FastAPI and Uvicorn in a Python 3.12 image.
3. Copies the backend, the trained model and the built frontend into the image.
4. Starts one server that serves both the UI and `/api/*`.

### Background mode

```bash
docker compose up --build -d   # build and run in the background
docker compose logs -f         # follow logs
docker compose down            # stop and remove the container
```

The Compose service uses `restart: unless-stopped`, so it comes back automatically after a
reboot unless you explicitly stop it.

<details>
<summary><strong>Plain Docker without Compose</strong></summary>

```bash
docker build -t siteguard .
docker run --rm -p 8000:8000 siteguard
```

If port `8000` is busy, change the host side: `-p 3000:8000` → open `http://localhost:3000`.
</details>

<details>
<summary><strong>Local development with hot reload</strong></summary>

Requires [uv](https://docs.astral.sh/uv/) (Python 3.12+) and Node.js 20+.

```bash
# Terminal 1 — FastAPI on :8000
uv sync
uv run uvicorn computer_vision.app:app --reload --port 8000

# Terminal 2 — Vite dev server on :5173
cd frontend
npm install
npm run dev
```

Open **http://localhost:5173**. Vite proxies `/api` to `http://127.0.0.1:8000`, so there are no
CORS issues. The backend also serves `frontend/dist` at `:8000` whenever that folder exists; in
development, Vite serves the live UI on `:5173`.
</details>

---

## 🔄 How It Works

```mermaid
flowchart LR
    B["Browser<br/>TypeScript + Tailwind"] -->|"POST /api/predict/image"| A["FastAPI<br/>app.py"]
    B -->|"POST /api/video"| A
    A -->|"load once at startup"| Y["YOLO26n<br/>siteguard_yolo26n_best.pt"]
    Y -->|"boxes + labels"| A
    A -->|"annotated JPEG (base64)"| B
    A -->|"MJPEG frames"| B
    A -->|"serves frontend/dist"| B
```

### Image flow

1. The browser sends the image as `multipart/form-data` to `/api/predict/image`.
2. FastAPI decodes it with OpenCV and runs the YOLO predictor in a worker thread.
3. Ultralytics draws boxes/labels with `result.plot()`; the JPEG is base64-encoded.
4. The browser receives JSON with the annotated image and a detection list.

### Video flow

1. The browser uploads the video to `/api/video`; the server writes it to a temporary folder in
   chunks (no whole-file read into memory).
2. The server reads the **first frame** and runs detection *before* returning the stream. A bad
   video or a failed first inference becomes a clear HTTP `400`/`500` instead of an empty stream.
3. `/api/video/{id}/stream` returns `multipart/x-mixed-replace` JPEG frames. The first frame is
   pre-rendered; the remaining frames are labeled one by one as fast as the machine allows.
4. The frontend displays the stream in a normal `<img>` tag, shows a “Buffering labeled frames…”
   overlay until the first frame arrives, then switches to **“Live labels streaming”**.
5. If the stream fails, the UI hides the broken image and shows **“Stream interrupted”** with a
   readable error. The temporary upload is deleted when the stream finishes or disconnects.

### Key implementation decisions

- **Model loaded once** at import time; a reusable Ultralytics predictor is initialized lazily.
- **`threading.Lock`** serializes predictor initialization, inference and confidence settings so
  concurrent image/video requests cannot corrupt each other.
- **Video frames are resized to at most 960 px wide** and JPEG-encoded at quality 80 for smooth
  streaming. Inference still uses `imgsz=640`.
- **CPU-first Docker**: CPU-only PyTorch runs anywhere; local runs automatically use CUDA when
  available via `get_device()`.
- **Static frontend mount**: after `npm run build`, `app.py` mounts `frontend/dist` with
  `StaticFiles(html=True)`.

---

## 📦 Repository Contents

| Path | Included? | Description |
| --- | --- | --- |
| `src/computer_vision/app.py` | ✅ | FastAPI backend, image inference, MJPEG video streaming, static frontend mount. |
| `src/computer_vision/{paths,train,evaluate,predict}.py` | ✅ | Reusable training/evaluation/prediction pipeline. |
| `frontend/` | ✅ | TypeScript + Tailwind CSS v4 UI, Vite/Rolldown config. |
| `models/siteguard_yolo26n_best.pt` | ✅ | Trained 12-class YOLO26n weights (5.2 MB). |
| `notebooks/exploration.ipynb` | ✅ | Original EDA, training, evaluation and test-video workflow. |
| `docs/assets/` | ✅ | Screenshots and selected training/evaluation plots used in this README. |
| `Dockerfile`, `compose.yaml` | ✅ | One-command CPU Docker deployment. |
| `Data/` | ❌ | ~734 MB dataset. Not committed; see [Dataset](#-dataset). |
| `outputs/` | ❌ | ~578 MB training/evaluation/prediction artifacts. Selected plots are in `docs/assets/`. |
| `.venv/`, `node_modules/`, `dist/` | ❌ | Local environments and generated build output. |

<details>
<summary><strong>Full project tree</strong></summary>

```text
SiteGuard/
├── Dockerfile                      # Multi-stage build: frontend → Python runtime
├── compose.yaml                    # One-command deployment, restart: unless-stopped
├── .dockerignore                   # Keeps Data/, outputs/, .venv/, node_modules out of the image
├── .gitignore
├── .gitattributes
├── LICENSE                         # MIT
├── README.md
├── pyproject.toml                  # Python dependencies (uv)
├── uv.lock
│
├── docs/
│   └── assets/
│       ├── siteguard-ui.png
│       ├── training-results.png
│       ├── confusion-matrix-normalized.png
│       ├── validation-predictions.jpg
│       └── validation-labels.jpg
│
├── notebooks/
│   └── exploration.ipynb           # EDA → smoke test → training → evaluation → video prediction
│
├── src/computer_vision/
│   ├── paths.py                    # Paths, device selection, class names, training YAML
│   ├── train.py                    # train(), save_best()
│   ├── evaluate.py                 # evaluate(), compare()
│   ├── predict.py                  # predict() on images/videos
│   ├── app.py                      # FastAPI backend + static frontend server
│   └── __init__.py
│
├── frontend/
│   ├── index.html                  # App markup (Tailwind utility classes)
│   ├── src/main.ts                 # Entry: file selection, analyze flow, stream state
│   ├── src/api.ts                  # Typed fetch helpers
│   ├── src/ui.ts                   # Badge, stats, detections, legend, notices
│   ├── src/types.ts                # Shared TypeScript interfaces
│   ├── src/style.css               # Tailwind v4 entry
│   ├── public/favicon.svg
│   ├── vite.config.ts              # Tailwind plugin + /api dev proxy
│   ├── tsconfig.json               # Strict TypeScript
│   └── package.json
│
├── models/
│   └── siteguard_yolo26n_best.pt   # Trained weights used by the app (5.2 MB)
│
├── Data/                           # Local only — not in Git
│   ├── data.yaml                   # 12 class names
│   ├── train/{images,labels}/      # 800 images + YOLO labels
│   ├── validation/{images,labels}/ # 200 images + YOLO labels
│   └── test/test-videos/           # UHD test clips
│
└── outputs/                        # Local only — not in Git
    ├── training/                   # weights, curves, batches, results.csv
    ├── evaluation/                 # confusion matrices, PR/F1 curves
    └── predictions/                # annotated test videos
```
</details>

---

## 📈 Model Results

The final model was validated on the 200-image validation split (2,961 instances):

| Checkpoint | Precision | Recall | mAP@50 | mAP@50-95 |
| --- | ---: | ---: | ---: | ---: |
| `siteguard_smoke_test` (1 epoch) | 0.458 | 0.388 | 0.364 | 0.224 |
| **`siteguard_yolo26n_best.pt`** | **0.866** | **0.703** | **0.755** | **0.545** |

### Per-class validation

| Class | P | R | mAP@50 | mAP@50-95 | | Class | P | R | mAP@50 | mAP@50-95 |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: |
| helmet | 0.931 | 0.782 | 0.848 | 0.655 | | no_helmet | 0.863 | 0.603 | 0.655 | 0.391 |
| gloves | 0.861 | 0.745 | 0.804 | 0.616 | | no_goggle | 0.531 | 0.220 | 0.302 | 0.098 |
| vest | 0.971 | 0.841 | 0.878 | 0.706 | | no_gloves | 0.909 | 0.586 | 0.655 | 0.404 |
| boots | 0.817 | 0.696 | 0.777 | 0.580 | | no_boots | 0.915 | 0.661 | 0.761 | 0.575 |
| goggles | 0.949 | 0.946 | 0.961 | 0.634 | | forklift | 0.841 | 0.781 | 0.782 | 0.590 |
| Person | 0.941 | 0.896 | 0.942 | 0.780 | | no_vest | 0.908 | 0.662 | 0.704 | 0.487 |

### What the numbers mean

- **Strong classes:** `goggles` (mAP@50 0.961), `Person` (0.942), `vest` (0.878) and `helmet` (0.848).
- **Weak class:** `no_goggle` (mAP@50 0.302) — goggles are small, often occluded, and the
  missing-goggle class has fewer examples.
- **Missing-PPE classes are harder than their positive counterparts.** Lower the confidence
  threshold to surface more boxes, but expect more false positives.

### Visual results

| Training curves | Normalized confusion matrix |
| --- | --- |
| ![Training results](docs/assets/training-results.png) | ![Confusion matrix](docs/assets/confusion-matrix-normalized.png) |
| **Validation predictions** | **Validation ground truth** |
| ![Predictions](docs/assets/validation-predictions.jpg) | ![Labels](docs/assets/validation-labels.jpg) |

### Quality checks performed

- Docker CPU container: health endpoint, image prediction, and tiny-video MJPEG stream.
- Portrait 4K test clip: **315/315 frames** streamed end-to-end (2160 × 3840 source, resized
  internally for inference/display).
- Browser: first frame rendered in under a second on the test machine; loading overlay transitions
  to “Live labels streaming”; no false “Stream interrupted” after normal completion.
- Error path: a missing/failed stream displays a clear message instead of a broken image.
- Frontend: `tsc --noEmit && vite build` passes with strict TypeScript.

---

## 🧪 Dataset

The dataset is **not included** because it is ~734 MB. To retrain or re-evaluate, place the files
under `Data/`:

```text
Data/
├── data.yaml
├── train/
│   ├── images/       # 800 JPGs
│   └── labels/       # 800 YOLO .txt files
├── validation/
│   ├── images/       # 200 JPGs
│   └── labels/       # 200 YOLO .txt files
└── test/
    └── test-videos/  # UHD clips used for qualitative predictions
```

`Data/data.yaml` defines the class names:

```yaml
names:
  0: helmet
  1: gloves
  2: vest
  3: boots
  4: goggles
  5: Person
  6: no_helmet
  7: no_goggle
  8: no_gloves
  9: no_boots
  10: forklift
  11: no_vest
```

`src/computer_vision/paths.py` writes a run-ready training YAML with **absolute** train/validation
paths (`outputs/sitegaurd_dataset.yaml`), so Ultralytics resolves the dataset correctly regardless
of the current working directory.

### Dataset statistics

- **800** training images and **200** validation images.
- Every image has a matching YOLO label file (0 backgrounds, 0 corrupt files).
- JPEG RGB images, standard YOLO labels: `class_id cx cy width height` (normalized).

| Stat | Width | Height | Aspect ratio |
| --- | ---: | ---: | ---: |
| Mean | 1798.6 | 1609.8 | 1.216 |
| Std | 363.2 | 388.0 | 0.435 |
| Min | 1152 | 848 | 0.562 |
| Median | 2048 | 1360 | 1.506 |
| Max | 2048 | 2048 | 1.778 |

| Class | Train | Validation | | Class | Train | Validation |
| --- | ---: | ---: | --- | --- | ---: | ---: |
| helmet | 1282 | 294 | | no_goggle | 265 | 82 |
| gloves | 1548 | 381 | | no_gloves | 839 | 203 |
| vest | 1476 | 340 | | no_boots | 569 | 178 |
| boots | 2003 | 481 | | forklift | 275 | 73 |
| goggles | 612 | 139 | | no_vest | 437 | 130 |
| Person | 1962 | 481 | | no_helmet | 634 | 179 |

> The dataset is subject to its original license/terms. It is not redistributed here. The trained
> weights are included so the demo can run without the dataset.

---

## 🏋 Training & Reproducing the Model

The original end-to-end walkthrough is in
[`notebooks/exploration.ipynb`](notebooks/exploration.ipynb). The same workflow is available as
importable functions in `src/computer_vision/`.

### Environment used for training

| Tool | Version |
| --- | --- |
| Python | 3.12.11 (Windows) |
| PyTorch | 2.15.0+cu132 |
| Ultralytics | 8.4.236 |
| OpenCV | 5.1.0 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU (8 GB) |

### Training configuration

| Setting | Value |
| --- | --- |
| Base model | `yolo26n.pt` (COCO pretrained, 80 classes → 12-class head) |
| Architecture | YOLO26n — 260 layers, **2,508,480 params**, **5.9 GFLOPs** |
| Epochs | 100 (early-stopping patience 20) |
| Batch / image size | 8 / 640 |
| Optimizer | `auto` → AdamW, lr 0.000625, momentum 0.9 |
| Augmentation | Mosaic 1.0 (closes last 10 epochs), horizontal flip 0.5, scale 0.5, translate 0.1, HSV jitter, RandAugment, random erasing 0.4 |
| Seed | 42, deterministic, AMP on |

**Outcome:** 100 epochs finished in **1.417 hours** on the RTX 4060 Laptop GPU. The best
checkpoint (epoch 82 by mAP@50-95) reached **P 0.872 / R 0.702 / mAP@50 0.756 / mAP@50-95 0.543**
during training; final validation of the archived model is shown above.

### Reproduce with the reusable pipeline

```bash
uv sync

# 1-epoch sanity check
uv run python -c "from computer_vision.train import train; train(smoke_test=True)"

# Full training (same settings as the notebook)
uv run python -c "from computer_vision.train import train; run = train(name='siteguard_training_yolo26n_v1'); print(run)"

# Archive best.pt under the exact name used by the app
uv run python -c "from computer_vision.train import save_best; save_best('outputs/training/siteguard_training_yolo26n_v1', 'siteguard_yolo26n_best.pt')"

# Evaluate the archived model
uv run python -c "from computer_vision.evaluate import evaluate; print(evaluate('models/siteguard_yolo26n_best.pt', name='val'))"

# Predict on the test videos
uv run python -c "from computer_vision.predict import predict; predict('models/siteguard_yolo26n_best.pt')"
```

> `train()` uses `name="siteguard_training"` and archives to `models/<name>_best.pt` by default.
> Call `save_best(run_dir, "siteguard_yolo26n_best.pt")` to use the exact filename the app loads.
> Training/evaluation/prediction require `Data/`; the Docker image only runs the web app and does
> not copy the dataset.

---

## ⚡ API Reference

The backend is a single file: [`src/computer_vision/app.py`](src/computer_vision/app.py). The model
is loaded once at startup with `YOLO("models/siteguard_yolo26n_best.pt")`. `get_device()` chooses
CUDA when available, otherwise CPU. A lock serializes inference and predictor configuration.

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/health` (alias `/health`) | Status, model filename, device (`cuda`/`cpu`) and 12 class names. |
| `POST` | `/api/predict/image` | `multipart/form-data`: `file` + optional `conf` (default `0.25`). Returns annotated JPEG (data URL) and detections. |
| `POST` | `/api/video` | `multipart/form-data`: `file`. Saves upload and returns `{id, width, height, fps, frames, stream_url}`. |
| `GET` | `/api/video/{id}/stream?conf=0.25` | Streams labeled frames as `multipart/x-mixed-replace` until the video ends; deletes the temp file afterwards. |
| `GET` | `/docs` | Interactive Swagger UI. |
| `GET` | `/` | Serves `frontend/dist` whenever it has been built (including Docker). |

### Image response example

```json
{
  "filename": "site.jpg",
  "width": 2048,
  "height": 1536,
  "count": 9,
  "detections": [
    {
      "class_id": 5,
      "label": "Person",
      "confidence": 0.955,
      "box": [733.9, 407.8, 1123.4, 1440.3]
    }
  ],
  "image": "data:image/jpeg;base64,/9j/4AAQ..."
}
```

### Try it from the terminal

```bash
curl http://localhost:8000/api/health

curl -X POST http://localhost:8000/api/predict/image \
  -F "file=@your-site-photo.jpg" \
  -F "conf=0.25"
```

```bash
# Upload a video and read the returned stream_url
curl -X POST http://localhost:8000/api/video -F "file=@your-video.mp4"
```

Implementation details:

- Confidence is clamped to `0.01–0.95`.
- Video frames are resized to at most **960 px** wide before inference and JPEG-encoded at quality
  80 for a smooth live stream.
- Invalid images/videos and unsupported types return `400` with a readable `detail` message.
- A failed first video frame returns `400`/`500` instead of an empty `200` stream.
- The model path can be overridden with the `MODEL_PATH` environment variable.

---

## 🎨 Frontend

**Folder:** [`frontend/`](frontend/) — no JS framework. It uses **strict TypeScript**,
**Tailwind CSS v4** and **Rolldown-powered Vite** (`rolldown-vite`).

| File | Role |
| --- | --- |
| `src/main.ts` | Entry point: file validation, confidence slider, analyze flow, stream state, events |
| `src/api.ts` | Typed `fetch` calls: `getHealth`, `predictImage`, `uploadVideo` |
| `src/ui.ts` | DOM rendering: badge, status, legend, stats, detections, notices |
| `src/types.ts` | Shared TypeScript interfaces for API responses |
| `src/style.css` | Tailwind entry (`@import 'tailwindcss'`) |

### What the UI does

- Drag & drop or browse for an image (`JPG`, `PNG`, `WebP`, `BMP`) or video
  (`MP4`, `MOV`, `AVI`, `MKV`, `WebM`), up to **300 MB**.
- Detection starts automatically as soon as a file is chosen.
- Confidence slider re-runs detection or restarts the stream when released.
- Image results show the annotated image, “Objects / Size / Confidence” stats and a
  confidence-sorted detection list.
- Video results show a live MJPEG stream plus resolution, FPS and frame count.
- Loading overlay, first-frame timeout, stream error handling and a class legend driven by
  `/api/health`.
- Responsive light-blue Tailwind theme with accessible labels and keyboard support for the drop
  zone.

### Build

```bash
cd frontend
npm install
npm run build        # tsc --noEmit && vite build → frontend/dist
```

`npm run typecheck` runs TypeScript only. Restart the backend after creating `frontend/dist` if it
was not present when the server started.

---

## 🐳 Docker

The [`Dockerfile`](Dockerfile) is a two-stage build:

| Stage | Base image | What happens |
| --- | --- | --- |
| `frontend` | `node:24-alpine` | `npm ci` → `npm run build` produces `/app/frontend/dist`. |
| runtime | `python:3.12-slim` | Installs OpenCV/PyTorch runtime libs; installs **CPU** `torch`/`torchvision`; installs Ultralytics, FastAPI and Uvicorn; copies `src/`, the model and the built `dist/`. |

- `.dockerignore` excludes `Data/`, `outputs/`, `notebooks/`, `.venv/`, `node_modules/` and
  `dist/`, so the build context is small (mostly the 5.2 MB model).
- The app starts with `uvicorn computer_vision.app:app --host 0.0.0.0 --port 8000`.
- `compose.yaml` maps `8000:8000` and sets `restart: unless-stopped`.

```bash
docker compose up --build      # build + run
docker compose ps              # status
docker compose logs -f         # logs
docker compose down            # stop
```

**No GPU in Docker?** That is expected. The container intentionally installs CPU-only PyTorch so it
runs on any machine. Local runs use CUDA automatically when available. Large 4K videos will stream
slower than real time on CPU; frames are resized to keep the UI responsive.

---

## 🔧 Configuration

| Variable / setting | Default | Purpose |
| --- | --- | --- |
| `MODEL_PATH` | `models/siteguard_yolo26n_best.pt` | Override the weights file loaded at startup. |
| Host port | `8000` | Change the left side of `"8000:8000"` in `compose.yaml`. |
| Confidence | `0.25` | UI slider / `conf` API parameter; clamped to `0.01–0.95`. |
| Upload limit | `300 MB` | Client-side check in `frontend/src/main.ts`. |
| Frame width | `960 px` | Maximum width before inference/JPEG encoding for video. |
| Device | auto | `cuda` if available, otherwise `cpu` (`get_device()`). |

---

## 🧯 Troubleshooting

<details>
<summary><strong>The browser cannot connect to localhost:8000</strong></summary>

Check that Docker Desktop is running and the container is up:

```bash
docker compose ps
docker compose logs --tail 50
```

Then open **http://localhost:8000**. If port `8000` is already in use, change the Compose port
mapping to `"3000:8000"` and open `http://localhost:3000`.
</details>

<details>
<summary><strong>Video stays on “Buffering labeled frames…”</strong></summary>

The first 4K frame can take a moment on CPU. The UI waits up to 20 seconds, then shows a clear
timeout message. If it keeps happening:

- Check `docker compose logs -f` for inference or memory errors.
- Try a smaller/shorter video first.
- Ensure the container has enough memory, especially with several simultaneous 4K streams.
</details>

<details>
<summary><strong>“Stream interrupted” appears</strong></summary>

This means the MJPEG request failed or the server stopped sending frames. Check the backend logs.
The temp upload is removed when the stream ends; re-upload the file to try again. A missing upload
returns `404` with a readable error.
</details>

<details>
<summary><strong>Docker build is slow or fails on a fresh machine</strong></summary>

The first build downloads CPU PyTorch, which is large. Make sure Docker Desktop is running and
you have a stable internet connection. Subsequent builds are cached.
</details>

<details>
<summary><strong>Training commands cannot find the dataset</strong></summary>

The demo model is included, but training/evaluation/prediction need `Data/` (not committed).
Create the dataset layout described in [Dataset](#-dataset) and run the commands from the
repository root.
</details>

<details>
<summary><strong>Frontend changes do not appear in Docker</strong></summary>

Rebuild the image so the frontend stage runs again:

```bash
docker compose up --build -d
```
</details>

---

## 🚧 Limitations & Safety

- **This is a demo/portfolio project, not a certified safety system.** Do not use it as the only
  control for workplace safety. Always pair automated detection with trained human supervision.
- **No authentication or rate limiting.** Do not expose the API directly to the public internet
  without adding auth, limits and HTTPS.
- **Dataset bias:** performance depends on lighting, camera angle, PPE style and the original
  dataset domain. Small/occluded items such as missing goggles are the weakest classes.
- **Video streaming is one-shot MJPEG.** It plays through once; re-upload or move the slider to
  replay. It is not a low-latency production video pipeline.
- **CPU inference is slower than real time for large videos.** Resize/stride or use a GPU for
  higher throughput.
- **Uploaded files are temporary** and deleted after streaming, but the server has no persistent
  storage or job queue.

---

## 📄 License & Credits

The application code and trained weights in this repository are released under the
[MIT License](LICENSE). The dataset is not included and remains subject to its original
license/terms. Third-party libraries retain their own licenses.

Built with:

- [Ultralytics YOLO26](https://docs.ultralytics.com/) — model training and inference
- [FastAPI](https://fastapi.tiangolo.com/) + [Uvicorn](https://www.uvicorn.org/) — backend
- [Vite](https://vite.dev/) / [Rolldown](https://rolldown.rs/) — frontend build
- [Tailwind CSS](https://tailwindcss.com/) — UI styling
- [OpenCV](https://opencv.org/) — image/video processing
- [Docker](https://www.docker.com/) — one-command deployment

---

<div align="center">

**If you found SiteGuard useful or interesting, consider giving the repo a ⭐.**

Made with ❤️ by [Pujan1306](https://github.com/Pujan1306)

</div>
