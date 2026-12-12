# SiteShield AI — Intelligent Construction Safety Monitoring

**SiteShield AI** is an end-to-end computer vision and deep-learning safety-monitoring platform for construction sites. It analyzes uploaded images and recorded CCTV videos to detect workers, personal protective equipment (helmets, vests, gloves, boots, goggles), visible missing-PPE classes, and forklifts — combining **CNN Object Detection (YOLO26)**, **Convolutional Autoencoder Scene Anomaly Detection**, and **ByteTrack + LSTM Temporal Analysis** behind a FastAPI + SQLAlchemy backend and a React + Tailwind CSS operations console.

> **Safety Notice**: SiteShield AI is a safety-assistance decision-support tool. It must not replace trained safety inspectors or certified site safety procedures.

---

## Key Capabilities

1. **CNN PPE & Equipment Detector (`YOLO26`)**: Detects `helmet`, `gloves`, `vest`, `boots`, `goggles`, `person`, `no_helmet`, `no_goggle`, `no_gloves`, `no_boots`, `no_vest`, and `forklift`.
2. **Worker-Level PPE Spatial Association**: Pairs detected equipment to individual workers' anatomical regions (`head`, `face`, `torso`, `hands`, `feet`) with exclusive assignment and frame-boundary / occlusion visibility checks (`"Insufficient visibility — manual review required."`).
3. **Convolutional Autoencoder Scene Anomaly Scan**: Evaluates reconstruction MSE independently from PPE rules against a validation-calibrated threshold (`0.01001`) and produces a spatial anomaly heatmap.
4. **ByteTrack + LSTM Temporal Analysis**: Tracks workers across sampled video frames, suppresses single-frame jitter, confirms persistent violations, and generates H.264 annotated MP4 output.
5. **Configurable Safety Rules & Review Workflow**: Site policies, thresholds, severity mapping, incident filtering, reviewer comments, and CSV export persisted in SQLite (portable to PostgreSQL/MySQL).

---

## Project Structure

```
Chapter 9/
├── backend/                # FastAPI REST API, SQLAlchemy models, detection/tracking/temporal/anomaly services
├── frontend/               # React + Vite + Tailwind CSS + Recharts industrial dashboard
├── ml/
│   ├── datasets/           # Download, inspection, and leak-free 70/15/15 split scripts
│   ├── training/           # CNN, Autoencoder, and LSTM training pipelines
│   ├── checkpoints/        # Trained PyTorch / Ultralytics weights and calibration metadata
│   └── reports/            # Real evaluation metrics, curves, confusion matrices, and test reports
├── docs/                   # Architecture, API, dataset, and model documentation
└── scripts/                # Startup and demo inference scripts
```

---

## Setup & Installation

### Prerequisites
- Python 3.12 (verified with `3.12.10`)
- Node.js 18+ & npm (verified with `v24.18.0` / `11.16.0`)
- `ffmpeg` on `PATH` (optional, used to transcode annotated MP4 videos to H.264 for browser playback)

### 1. Backend & ML Environment

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
```

### 2. Frontend Dependencies

```powershell
Set-Location frontend
npm install
Set-Location ..
```

---

## Dataset Preparation & Model Training

```powershell
# 1. Download & inspect Ultralytics Construction-PPE (CC BY 4.0)
.\.venv\Scripts\python.exe -u ml\datasets\download_and_inspect.py

# 2. Generate dHash-grouped 70% train / 15% val / 15% test splits and quality reports
.\.venv\Scripts\python.exe -u ml\datasets\prepare_splits.py

# 3. Train & evaluate Convolutional Autoencoder and Temporal Safety LSTM
.\.venv\Scripts\python.exe -u ml\training\train_autoencoder.py
.\.venv\Scripts\python.exe -u ml\training\train_lstm.py

# 4. Evaluate pretrained baseline & fine-tune YOLO26n + YOLO26s on held-out test set
.\.venv\Scripts\python.exe -u ml\training\train_cnn.py --model yolo26n.pt --secondary-model yolo26s.pt --epochs 15 --secondary-epochs 10 --imgsz 416 --batch 16
```

### Observed Held-Out Test Evaluation Summary

| Engine | Variant | Precision | Recall | F1-Score | mAP@50 | Latency (CPU) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| CNN Baseline | `yolo26n.pt` (zero-shot) | 0.42% | 1.74% | 0.67% | 0.03% | 16.80 ms/img |
| CNN Fine-Tuned | `yolo26n` (15 ep @ 416) | 85.77% | 55.24% | 67.20% | 61.16% | 16.37 ms/img |
| CNN Fine-Tuned (Active) | `yolo26s` (10 ep @ 416) | **87.70%** | **64.76%** | **74.51%** | **69.88%** | 27.83 ms/img |
| Autoencoder | `SceneConvAutoencoder` | 88.52% | 36.00% | 51.18% | — (AUROC 0.5156) | 0.57 ms/img |
| LSTM Temporal | `TemporalSafetyLSTM` (benchmark*) | 100.00% | 100.00% | 100.00% | — | 0.004 ms/seq |

*\*Note: Construction-PPE contains still images without video ground-truth tracks; LSTM metrics reflect the documented split-isolated temporal sequence benchmark, while production video confirmation uses ByteTrack + a deterministic persistence rule baseline alongside the LSTM. See [docs/model_documentation.md](docs/model_documentation.md).*

---

## Running the Application

### Start the FastAPI Backend (`http://127.0.0.1:8000`)

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```
Or run `.\scripts\run_backend.ps1`.

### Start the React Frontend (`http://localhost:5173`)

```powershell
Set-Location frontend
npm run dev
```
Or run `.\scripts\run_frontend.ps1`.

### Seeded Credentials (Development)
- **Admin**: `admin` / `SiteShield@2026`
- **Safety Officer**: `inspector` / `Inspector@2026`

---

## Running Tests & Demo Inference

```powershell
# Automated unit & API integration tests (11 tests)
.\.venv\Scripts\python.exe -m pytest backend\tests\test_siteshield.py -v

# Run end-to-end sample image and video inference using trained weights
.\.venv\Scripts\python.exe -u scripts\run_demo_inference.py
```

## Documentation
- [Architecture Overview](docs/architecture.md)
- [Dataset Documentation & Attribution](docs/dataset_documentation.md)
- [Model Evaluation & Limitations](docs/model_documentation.md)
- [REST API Reference](docs/api_documentation.md)
- [Test Report](ml/reports/test_report.md)
