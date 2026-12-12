# SiteShield AI — REST API Documentation

Base URL (development): `http://127.0.0.1:8000`
Interactive OpenAPI Docs: `http://127.0.0.1:8000/docs`

All protected endpoints require `Authorization: Bearer <access_token>`.

## Authentication
- `POST /api/auth/register` — Register a new user (`username`, `email`, `password`, `role`). Returns JWT token and user profile.
- `POST /api/auth/login` — Authenticate with `username` (or email) and `password`. Returns JWT bearer token.
- `GET /api/auth/me` — Return the authenticated user profile.

## Dashboard Analytics
- `GET /api/dashboard/summary` — Live KPI totals (inspections, workers, compliance %, violations, critical incidents, pending reviews, most common violation, recent activity, latest model metrics).
- `GET /api/dashboard/trends` — Daily compliance percentage and incident counts.
- `GET /api/dashboard/violations` — Counts grouped by violation category and severity.

## Image Inspection
- `GET /api/inspection` — List recent inspections.
- `POST /api/inspection/image` — Multipart upload (`file`: `.jpg`, `.jpeg`, `.png`). Validates file, runs CNN + PPE association + Autoencoder anomaly check, persists DB records, returns full `InspectionDetailOut`.
- `GET /api/inspection/{id}` — Full inspection detail including workers and incidents.
- `GET /api/inspection/{id}/detections` — Raw bounding-box detections stored for the inspection.
- `GET /api/inspection/{id}/annotated-image` — Annotated JPEG image.
- `GET /api/inspection/{id}/anomaly-heatmap` — Autoencoder reconstruction error heatmap JPEG overlay.

## Video Inspection
- `POST /api/inspection/video` — Multipart upload (`file`: `.mp4`, `.avi`, `.mov`). Validates stream, creates `queued` inspection record, dispatches background processing task.
- `GET /api/inspection/video/{id}/status` — Poll background job status (`queued`, `processing`, `completed`, `failed`) and `progress` (0–100).
- `GET /api/inspection/video/{id}/results` — Full tracked worker summaries and deduplicated temporal incidents.
- `GET /api/inspection/video/{id}/annotated-video` — H.264 MP4 annotated output video stream.

## Incidents
- `GET /api/incidents` — Filter incidents by `date_from`, `date_to`, `violation_type`, `severity`, `review_status`.
- `GET /api/incidents/export` — Download filtered incidents as CSV.
- `GET /api/incidents/{id}` — Fetch single incident detail.
- `PATCH /api/incidents/{id}/review` — Update `review_status` (`pending_review`, `confirmed`, `reviewed`, `false_positive`) and `reviewer_comment` (requires `admin` or `safety_officer`).

## Models & Training
- `GET /api/model/metrics` — Persisted evaluation metrics across CNN, Autoencoder, and LSTM.
- `GET /api/model/status` — Loaded checkpoint versions, device, available evaluation plots, and training state.
- `POST /api/model/train` — Trigger background CNN training (`epochs`, `model_variant`, `imgsz`).
- `GET /api/model/training-status` — Live status of background training job.
- `GET /api/model/artifacts/{filename}` — Fetch generated evaluation PNGs/reports from `ml/reports/`.

## Settings
- `GET /api/settings` — Read active site, camera, threshold, PPE policy, and severity mapping settings.
- `PATCH /api/settings` — Update configuration in the database (requires `admin` or `safety_officer`).
