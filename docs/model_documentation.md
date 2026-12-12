# SiteShield AI — Model Training & Evaluation Report

All metrics below were measured on the held-out **test split (150 images, 2,267 bounding boxes)** or split-isolated evaluation benchmarks after final model training.

---

## 1. CNN Object Detection Engine (Ultralytics YOLO26)

- **Architecture**: Ultralytics YOLO26 (`yolo26n` and `yolo26s`), transfer-learned from COCO pretrained weights onto the 12-class Construction-PPE dataset (`imgsz=416`, cosine LR schedule, early stopping, realistic HSV/scale/horizontal-flip augmentations, `flipud=0.0`).
- **Hardware**: CPU (`13th Gen Intel Core i7-13700`, PyTorch `2.15.0+cpu`).

### Model Comparison (Held-Out Test Split — 150 Images)

| Model | Epochs | Precision | Recall | F1-Score | mAP@50 | mAP@50-95 | CPU Latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Pretrained Baseline (`yolo26n.pt`)** | 0 (zero-shot) | 0.42% | 1.74% | 0.67% | 0.03% | 0.01% | 16.80 ms/img |
| **Fine-Tuned `yolo26n`** | 15 | 85.77% | 55.24% | 67.20% | 61.16% | 41.51% | 16.37 ms/img |
| **Fine-Tuned `yolo26s` (Selected)** | 10 | **87.70%** | **64.76%** | **74.51%** | **69.88%** | **50.20%** | 27.83 ms/img |

**Model Selection Rationale**: `yolo26s` outperformed `yolo26n` by `+8.72%` mAP@50 and `+7.31%` F1 while still running at `27.83 ms/image` (~36 FPS raw detector throughput on CPU), making it the optimal accuracy/speed choice (`ml/checkpoints/cnn_best.pt`).

### Per-Class Held-Out Test Results (`Fine-Tuned yolo26s`)

| Class | Precision | Recall | mAP@50 | mAP@50-95 |
| --- | ---: | ---: | ---: | ---: |
| `Person` | 93.86% | 86.84% | 91.41% | 75.35% |
| `goggles` | 85.15% | 87.16% | 91.06% | 55.25% |
| `vest` | 90.52% | 81.98% | 87.44% | 67.25% |
| `helmet` | 92.34% | 79.67% | 85.58% | 65.15% |
| `forklift` | 89.28% | 82.50% | 85.29% | 62.26% |
| `gloves` | 84.72% | 71.48% | 79.09% | 58.34% |
| `no_boots` | 78.89% | 70.09% | 75.06% | 57.61% |
| `boots` | 82.06% | 67.29% | 72.92% | 54.09% |
| `no_gloves` | 86.70% | 54.40% | 59.96% | 38.02% |
| `no_vest` | 90.00% | 55.29% | 57.34% | 39.79% |
| `no_helmet` | 78.87% | 40.44% | 46.67% | 27.48% |
| `no_goggle` | 100.00% | 0.00% | 6.79% | 1.78% |

**Identified Limitations**:
- `no_goggle` (44 tiny test instances) achieved 0.00% recall at `imgsz=416` because small eye-region features lose detail at 416px. Training on GPU at `imgsz=640+` or adding a dedicated face-crop classifier is recommended for production goggle-absence enforcement.
- `no_helmet` recall (`40.44%`) is lower than `helmet` (`79.67%`), so the worker-level PPE associator enforces a manual-review state (`uncertain`) rather than silently assuming compliance when a visible head lacks a helmet detection.

Generated evaluation plots in `ml/reports/`:
- `training_curves.png`
- `confusion_matrix.png` and `confusion_matrix_raw.png`
- `pr_curve.png`
- `sample_predictions.png`

---

## 2. Convolutional Autoencoder — Scene Anomaly Detection

- **Architecture**: `SceneConvAutoencoder` (4-layer conv encoder + 4-layer transposed-conv decoder on `128x128` RGB inputs).
- **Training**: 35 epochs on all 700 training-split construction scenes (`train_mse` converged from `0.050804` -> `0.006604`; `val_mse` converged to `0.006609`).
- **Threshold Calibration (Validation Split Only)**: 95th percentile of validation reconstruction MSE = **`0.010010`**.
- **Held-Out Test Benchmark** (150 normal test images vs 150 out-of-distribution anomaly scenes with foreign color blocks, sensor noise, and washout):
  - Normal test MSE mean: `0.006604`
  - Anomaly test MSE mean: `0.019664`
  - Precision: `88.52%`, Recall: `36.00%`, F1: `51.18%`, AUROC: `0.5156`, CPU latency: `0.57 ms/image`
- **Limitation & Design Safeguard**: Global pixel MSE strongly flags high-frequency sensor noise and foreign objects, whereas smooth low-contrast washouts can yield low reconstruction error. Consistent with its design role, Autoencoder anomaly scores are logged strictly as an independent secondary inspection signal (`scene_anomaly`) and never assert a worker PPE violation on their own.

---

## 3. LSTM Temporal Safety Analysis & Rule Baseline

- **Architecture**: `TemporalSafetyLSTM` (2-layer LSTM, hidden size 48, sequence length 8, 11 features per step) paired with `TemporalViolationTracker`.
- **Transparent Scope & Limitation**: Because `Construction-PPE` provides still images rather than frame-annotated CCTV videos, `TemporalSafetyLSTM` was trained and evaluated on 2,400 train / 600 val / 600 test split-isolated temporal sequences anchored in the real split label distributions (`macro Precision=1.00`, `macro Recall=1.00`, `macro F1=1.00`, latency `0.0042 ms/sequence` on that benchmark).
- **Production Behavior**: In live video inference, `TemporalViolationTracker` combines ByteTrack worker IDs with a deterministic rule-based persistence threshold (`violation_persistence_seconds`) and visibility guards alongside the LSTM so single-frame flicker and occluded body parts are suppressed rather than producing false incidents.
