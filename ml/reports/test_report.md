# SiteShield AI — Automated & Integration Test Report

## 1. Automated Pytest Suite (`backend/tests/test_siteshield.py`)

Command executed:
```powershell
.\.venv\Scripts\python.exe -m pytest backend\tests\test_siteshield.py -v
```
Result: **11 passed in 5.81s** (0 skipped, 0 failed).

| # | Test Case | Scenario Covered | Outcome |
| ---: | --- | --- | --- |
| 1 | `test_worker_compliant_helmet_and_vest` | Worker wearing helmet & vest | PASSED |
| 2 | `test_worker_without_helmet_and_without_vest` | Missing helmet & missing vest (`high` severity) | PASSED |
| 3 | `test_worker_without_gloves_and_boots_when_required` | Missing gloves & boots (`medium` severity) | PASSED |
| 4 | `test_partial_body_occlusion_and_frame_clipping_never_marks_missing` | Head/feet clipped at frame edge -> `Insufficient visibility` manual review | PASSED |
| 5 | `test_multiple_workers_close_together_no_cross_assignment` | Adjacent workers do not inherit neighbor PPE | PASSED |
| 6 | `test_forklift_proximity_escalates_to_critical` | Worker near forklift without helmet -> `critical` | PASSED |
| 7 | `test_no_person_present_returns_empty` | Scene with equipment only -> 0 workers | PASSED |
| 8 | `test_temporal_persistence_and_duplicate_suppression` | Single-frame flicker suppressed; multi-frame persistent violation deduplicated to 1 incident | PASSED |
| 9 | `test_autoencoder_and_lstm_shapes_and_missing_checkpoints` | Tensor shapes + graceful fallback when weights missing | PASSED |
| 10 | `test_api_end_to_end_workflows` | Health, JWT login, settings, corrupted image/video 400 rejection, image inspection, video upload, incidents export, dashboard | PASSED |
| 11 | `test_unusual_ppe_color_and_low_light_blur_resilience` | Unusual PPE color pairing + low-confidence `review_required` handling | PASSED |

## 2. Live Inference & Server Verification

Executed `scripts/run_demo_inference.py` using actual fine-tuned `cnn_best.pt` (`yolo26s`), `autoencoder_best.pt`, and `lstm_best.pt` on held-out test-split images and an 8-second (120-frame) video:
- Image Inspection #1 (`no_vest` sample): 1 worker, 1 violation, 0.0% compliance, anomaly score `0.002008`, `1507.58 ms` (cold warmup).
- Image Inspection #2 (`no_helmet` sample): 2 workers, 2 violations, 0.0% compliance, anomaly score `0.007678`, `159.82 ms`.
- Image Inspection #3 (`multi` worker sample): 3 workers, 1 violation, 66.67% compliance, anomaly score `0.005704`, `150.35 ms`.
- Image Inspection #4 (`compliant` sample): 1 worker, 0 violations, 100.0% compliance, anomaly score `0.008269`, `158.87 ms`.
- Video Inspection #5 (`demo_site_clip.mp4`, 120 frames @ 15 fps): `status=completed`, 2 tracked workers, 3 deduplicated persistent violations, `3283.07 ms` total (including ByteTrack, LSTM, and ffmpeg H.264 transcoding).

Live FastAPI HTTP checks against `uvicorn backend.main:app`:
- `GET /api/health` -> `200 OK` (`detector_loaded=True`, `autoencoder_loaded=True`, `lstm_loaded=True`)
- `GET /api/dashboard/summary` -> `200 OK` (`total_inspections=5`)
- `GET /api/model/status` -> `200 OK` (9 generated report PNGs available)
- `GET /api/incidents` -> `200 OK` (7 persisted incidents)
- `GET /api/inspection/1/annotated-image` -> `200 OK` (`image/jpeg`, 793,173 bytes)
- `GET /api/inspection/1/anomaly-heatmap` -> `200 OK` (`image/jpeg`, 645,214 bytes)
- `GET /api/inspection/video/5/annotated-video` -> `200 OK` (`video/mp4`, 752,787 bytes)
- `GET /api/model/artifacts/confusion_matrix.png` -> `200 OK` (`image/png`, 270,588 bytes)

Frontend production build (`frontend/npm run build`):
- Vite v7.3.8 production bundle succeeded cleanly (`dist/index.html` + CSS + JS chunks).
