# SiteShield AI — System Architecture

## 1. High-Level Overview

SiteShield AI is structured into three decoupled layers:

1. **Frontend (`frontend/`)**: React + Vite + Tailwind CSS + Recharts industrial operations dashboard.
2. **Backend (`backend/`)**: FastAPI REST API, SQLAlchemy ORM (SQLite default, PostgreSQL/MySQL compatible), JWT authentication, background video orchestration, and inference services.
3. **Machine Learning (`ml/`)**: Dataset preparation, reproducible training pipelines, evaluation reports, and versioned model checkpoints.

## 2. Three Deep Learning Engines

### A. CNN Main Object Detection Engine (`backend/app/detection/yolo_detector.py`)
- Uses **Ultralytics YOLO26** (`yolo26n.pt` / `yolo26s.pt`, with `yolo11n.pt` fallback) fine-tuned via transfer learning on construction PPE annotations.
- Detects 12 construction safety classes: `helmet`, `gloves`, `vest`, `boots`, `goggles`, `person`, `no_helmet`, `no_gloves`, `no_vest`, `no_boots`, `no_goggles`, `forklift`.
- Returns normalized class names, confidence scores, and pixel bounding boxes.

### B. Convolutional Autoencoder (`backend/app/anomaly/autoencoder.py`)
- `SceneConvAutoencoder`: 4-stage strided convolutional encoder (`3 -> 32 -> 64 -> 128 -> 128`) compressing `128x128` RGB construction scenes into an `8x8x128` latent tensor, followed by a symmetric transposed-convolution decoder.
- Trained primarily on normal construction scenes; anomaly threshold is calibrated from the 95th percentile of validation reconstruction MSE.
- Outputs a scalar reconstruction MSE score and a Gaussian-smoothed spatial error heatmap overlay (`COLORMAP_JET`).
- Operates **independently** from PPE classification: an elevated anomaly score triggers a `scene_anomaly` manual-review signal rather than accusing a worker of a PPE violation.

### C. LSTM Temporal Safety Analysis (`backend/app/temporal/lstm_model.py`)
- Video inspection extracts sampled frames via OpenCV and links worker identities across frames using **ByteTrack** (`bytetrack.yaml`) with an IoU fallback tracker (`SimpleIoUTracker`).
- Each tracked worker accumulates an `8 x 11` temporal feature sequence encoding per-item PPE presence/absence, mean detection confidence, body-region visibility sufficiency, elapsed violation duration, and forklift proximity.
- `TemporalSafetyLSTM` (2-layer LSTM + MLP head) classifies sequences into `compliant`, `uncertain_review`, or `persistent_violation`.
- Runs alongside a deterministic **rule-based temporal persistence engine** (`TemporalViolationTracker`) that suppresses single-frame flicker, prevents occluded/out-of-frame false alarms, and deduplicates repeated violations per worker episode cooldown.

## 3. Worker-Level PPE Spatial Association (`backend/app/detection/ppe_associator.py`)

Instead of checking whether a helmet exists anywhere in an image, SiteShield AI:
1. Estimates anatomical bounding regions (`helmet`, `goggles`, `vest`, `gloves`, `boots`) per detected `person`.
2. Checks frame-edge clipping, minimum pixel size, and foreground worker occlusion per region.
3. Assigns each PPE or `no_*` detection **exclusively** to the single highest-scoring worker using Intersection-over-Detection-Area (IoA) and normalized center distance.
4. Emits `"Insufficient visibility — manual review required."` whenever the relevant body region is clipped, too small, or occluded.
