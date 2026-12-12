"""Image and Video Inspection orchestration pipelines."""

import json
import logging
import time
import uuid
from pathlib import Path
from typing import Dict, List

import cv2
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.database.session import SessionLocal
from app.detection.ppe_associator import RawDetection, WorkerAssessment, associate_worker_ppe
from app.detection.yolo_detector import draw_safety_annotations
from app.models.db_models import Detection, Incident, Inspection, Worker
from app.services.ml_registry import get_ml_registry
from app.services.settings_service import load_settings_dict
from app.temporal.lstm_model import TemporalViolationTracker
from app.temporal.rules_engine import CORRECTIVE_ACTIONS, generate_worker_incident_candidates
from app.tracking.tracker import SimpleIoUTracker
from app.utils.media import read_and_validate_image, transcode_to_h264_mp4, validate_video_file

logger = logging.getLogger("siteshield.inspection")


def _save_evidence_crop(frame, bbox, output_dir: Path, prefix: str) -> str:
    """Save cropped worker/scene evidence image and return filename."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = map(int, bbox)
    pad_x = int(0.15 * max(1, x2 - x1))
    pad_y = int(0.15 * max(1, y2 - y1))
    cx1 = max(0, x1 - pad_x)
    cy1 = max(0, y1 - pad_y)
    cx2 = min(w, x2 + pad_x)
    cy2 = min(h, y2 + pad_y)
    crop = frame[cy1:cy2, cx1:cx2]
    if crop is None or crop.size == 0:
        crop = frame
    fname = f"{prefix}_{uuid.uuid4().hex[:10]}.jpg"
    cv2.imwrite(str(output_dir / fname), crop)
    return fname


def run_image_inspection(
    db: Session,
    source_path: Path,
    original_filename: str,
) -> Inspection:
    """Run synchronous CNN + PPE association + Autoencoder analysis on an uploaded image."""
    cfg = get_settings()
    registry = get_ml_registry()
    sys_cfg = load_settings_dict(db)
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    bgr_img = read_and_validate_image(source_path)
    img_h, img_w = bgr_img.shape[:2]

    conf_thresh = float(sys_cfg["confidence_threshold"])
    required_ppe = sys_cfg["required_ppe"]
    severity_mapping = sys_cfg["severity_mapping"]
    restricted_zone = bool(sys_cfg["restricted_zone_enabled"])
    anomaly_thresh = float(sys_cfg["anomaly_threshold"])

    # 1. CNN Detection
    raw_dets = registry.detector.predict(bgr_img, conf=max(0.15, conf_thresh * 0.75))

    # 2. Worker-Level PPE Association & Visibility Verification
    assessments, forklifts = associate_worker_ppe(
        raw_dets,
        img_w=img_w,
        img_h=img_h,
        required_ppe=required_ppe,
        confidence_threshold=conf_thresh,
    )

    # 3. Autoencoder Unusual Scene Anomaly Check (independent signal)
    anomaly_res = registry.anomaly.analyze(bgr_img, threshold_override=anomaly_thresh)
    heatmap_fname = None
    if anomaly_res.available and anomaly_res.heatmap_image is not None:
        heatmap_fname = f"anomaly_{uuid.uuid4().hex[:12]}.jpg"
        cv2.imwrite(str(output_dir / heatmap_fname), anomaly_res.heatmap_image)

    # 4. Annotated Output Image
    annotated = draw_safety_annotations(
        bgr_img,
        raw_dets,
        assessments,
        anomaly_score=anomaly_res.anomaly_score,
        anomaly_flag=anomaly_res.is_anomalous,
    )
    annotated_fname = f"annotated_{uuid.uuid4().hex[:12]}.jpg"
    cv2.imwrite(str(output_dir / annotated_fname), annotated)

    # 5. Compute stats & create incidents via configurable rules engine
    total_workers = len(assessments)
    compliant_workers = sum(1 for a in assessments if a.compliance_status == "compliant")
    compliance_pct = round((compliant_workers / total_workers) * 100.0, 2) if total_workers > 0 else 100.0

    incident_payloads: List[Dict] = []
    for a in assessments:
        cands = generate_worker_incident_candidates(
            a,
            required_ppe=required_ppe,
            severity_mapping=severity_mapping,
            restricted_zone_enabled=restricted_zone,
        )
        for c in cands:
            ev_fname = _save_evidence_crop(annotated, c["bbox"], output_dir, f"ev_w{a.tracking_id}")
            c["evidence_path"] = ev_fname
            incident_payloads.append(c)

    # If scene anomaly triggered without any PPE violation, add a review-required anomaly ticket
    if anomaly_res.is_anomalous:
        ev_fname = heatmap_fname or annotated_fname
        incident_payloads.append(
            {
                "worker_tracking_id": None,
                "violation_type": "scene_anomaly",
                "severity": severity_mapping.get("scene_anomaly", "review_required"),
                "confidence": min(0.99, round(float(anomaly_res.anomaly_score or 0.0) * 10.0, 4)),
                "visibility_status": "scene_scan",
                "review_status": "pending_review",
                "corrective_action": CORRECTIVE_ACTIONS["scene_anomaly"],
                "evidence_path": ev_fname,
                "reason": anomaly_res.message,
            }
        )

    confirmed_violations = sum(1 for inc in incident_payloads if inc["severity"] != "review_required")
    pending_reviews = sum(1 for inc in incident_payloads if inc["severity"] == "review_required")
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    summary_data = {
        "image_dimensions": {"width": img_w, "height": img_h},
        "forklifts_detected": len(forklifts),
        "raw_detections_count": len(raw_dets),
        "compliant_workers": compliant_workers,
        "anomaly": {
            "available": anomaly_res.available,
            "score": anomaly_res.anomaly_score,
            "threshold": anomaly_res.threshold,
            "is_anomalous": anomaly_res.is_anomalous,
            "message": anomaly_res.message,
        },
        "is_fine_tuned_detector": registry.detector.is_fine_tuned,
    }

    inspection = Inspection(
        inspection_type="image",
        source_filename=source_path.name,
        processed_filename=annotated_fname,
        status="completed",
        progress=100.0,
        total_workers=total_workers,
        total_violations=confirmed_violations,
        pending_reviews=pending_reviews,
        compliance_percentage=compliance_pct,
        anomaly_score=anomaly_res.anomaly_score,
        anomaly_flag=anomaly_res.is_anomalous,
        anomaly_heatmap_path=heatmap_fname,
        model_version=registry.detector.model_version,
        processing_time_ms=elapsed_ms,
        summary_json=json.dumps(summary_data),
    )
    db.add(inspection)
    db.flush()

    worker_id_map: Dict[int, int] = {}
    for a in assessments:
        w_row = Worker(
            inspection_id=inspection.id,
            tracking_id=a.tracking_id,
            first_seen=0.0,
            last_seen=0.0,
            helmet_status=a.ppe_status["helmet"].status,
            vest_status=a.ppe_status["vest"].status,
            gloves_status=a.ppe_status["gloves"].status,
            boots_status=a.ppe_status["boots"].status,
            goggles_status=a.ppe_status["goggles"].status,
            visibility_status=a.visibility_status,
            compliance_status=a.compliance_status,
        )
        db.add(w_row)
        db.flush()
        worker_id_map[a.tracking_id] = w_row.id

    for det in raw_dets:
        db.add(
            Detection(
                inspection_id=inspection.id,
                class_name=det.class_name,
                confidence=round(det.confidence, 4),
                x1=round(det.x1, 2),
                y1=round(det.y1, 2),
                x2=round(det.x2, 2),
                y2=round(det.y2, 2),
                frame_number=0,
                timestamp=0.0,
                worker_tracking_id=det.tracking_id,
            )
        )

    for inc in incident_payloads:
        wtid = inc.get("worker_tracking_id")
        db.add(
            Incident(
                inspection_id=inspection.id,
                worker_id=worker_id_map.get(wtid) if wtid is not None else None,
                worker_tracking_id=wtid,
                violation_type=inc["violation_type"],
                severity=inc["severity"],
                confidence=inc["confidence"],
                evidence_path=inc.get("evidence_path"),
                frame_number=0,
                timestamp=0.0,
                visibility_status=inc["visibility_status"],
                review_status=inc["review_status"],
                corrective_action=inc["corrective_action"],
                temporal_source="single_frame" if inc["violation_type"] != "scene_anomaly" else "anomaly",
            )
        )

    db.commit()
    db.refresh(inspection)
    return inspection


def process_video_inspection_task(inspection_id: int, source_path_str: str) -> None:
    """Background worker for asynchronous video validation, tracking, LSTM analysis, and rendering."""
    cfg = get_settings()
    registry = get_ml_registry()
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    source_path = Path(source_path_str)

    db: Session = SessionLocal()
    cap = None
    writer = None
    try:
        inspection = db.query(Inspection).filter(Inspection.id == inspection_id).first()
        if not inspection:
            return

        inspection.status = "processing"
        inspection.progress = 2.0
        db.commit()

        sys_cfg = load_settings_dict(db)
        conf_thresh = float(sys_cfg["confidence_threshold"])
        sample_rate = max(1, int(sys_cfg["frame_sampling_rate"]))
        persistence_sec = float(sys_cfg["violation_persistence_seconds"])
        required_ppe = sys_cfg["required_ppe"]
        severity_mapping = sys_cfg["severity_mapping"]
        restricted_zone = bool(sys_cfg["restricted_zone_enabled"])
        anomaly_thresh = float(sys_cfg["anomaly_threshold"])

        t0 = time.perf_counter()
        total_frames, fps, width, height = validate_video_file(source_path)

        raw_out_mp4 = output_dir / f"raw_{uuid.uuid4().hex[:12]}.mp4"
        final_out_fname = f"annotated_video_{inspection_id}_{uuid.uuid4().hex[:8]}.mp4"
        final_out_mp4 = output_dir / final_out_fname

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(raw_out_mp4), fourcc, fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError("Failed to initialize OpenCV VideoWriter for annotated output.")

        tracker_model = registry.detector.create_tracker_instance()
        fallback_tracker = SimpleIoUTracker()
        temporal_tracker = TemporalViolationTracker(
            required_ppe=required_ppe,
            persistence_seconds=persistence_sec,
            severity_mapping=severity_mapping,
            restricted_zone_enabled=restricted_zone,
            lstm_service=registry.lstm,
        )

        cap = cv2.VideoCapture(str(source_path))
        frame_idx = 0
        sampled_count = 0
        last_dets: List[RawDetection] = []
        last_assessments: List[WorkerAssessment] = []
        last_anomaly_score = None
        last_anomaly_flag = False
        max_anomaly_score = None
        all_incidents: List[Dict] = []
        stored_detections_buffer: List[Detection] = []

        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            timestamp = round(frame_idx / fps, 3)

            if frame_idx % sample_rate == 0:
                sampled_count += 1
                if tracker_model is not None:
                    raw_dets = registry.detector.track_frame(
                        tracker_model, frame, conf=max(0.15, conf_thresh * 0.75)
                    )
                else:
                    raw_dets = registry.detector.predict(frame, conf=max(0.15, conf_thresh * 0.75))

                # Ensure every person has a tracking ID even on frame 0 or tracker drop
                if any(d.class_name == "person" and d.tracking_id is None for d in raw_dets):
                    raw_dets = fallback_tracker.assign_ids(raw_dets, frame_idx)

                assessments, _ = associate_worker_ppe(
                    raw_dets,
                    img_w=width,
                    img_h=height,
                    required_ppe=required_ppe,
                    confidence_threshold=conf_thresh,
                )

                # Sample anomaly check every 5th sampled frame to keep CPU fast
                if sampled_count == 1 or sampled_count % 5 == 0:
                    anom_res = registry.anomaly.analyze(frame, threshold_override=anomaly_thresh)
                    if anom_res.available and anom_res.anomaly_score is not None:
                        last_anomaly_score = anom_res.anomaly_score
                        last_anomaly_flag = anom_res.is_anomalous
                        if max_anomaly_score is None or anom_res.anomaly_score > max_anomaly_score:
                            max_anomaly_score = anom_res.anomaly_score

                annotated_frame = draw_safety_annotations(
                    frame,
                    raw_dets,
                    assessments,
                    anomaly_score=last_anomaly_score,
                    anomaly_flag=last_anomaly_flag,
                )

                frame_incidents = temporal_tracker.update(assessments, frame_idx, timestamp)
                for inc in frame_incidents:
                    ev_fname = _save_evidence_crop(
                        annotated_frame, inc["bbox"], output_dir, f"vid{inspection_id}_w{inc['worker_tracking_id']}"
                    )
                    inc["evidence_path"] = ev_fname
                    all_incidents.append(inc)

                # Persist up to 2000 sampled detections for inspection detail view without bloating SQLite
                if len(stored_detections_buffer) < 2000:
                    for det in raw_dets:
                        stored_detections_buffer.append(
                            Detection(
                                inspection_id=inspection.id,
                                class_name=det.class_name,
                                confidence=round(det.confidence, 4),
                                x1=round(det.x1, 2),
                                y1=round(det.y1, 2),
                                x2=round(det.x2, 2),
                                y2=round(det.y2, 2),
                                frame_number=frame_idx,
                                timestamp=timestamp,
                                worker_tracking_id=det.tracking_id,
                            )
                        )

                last_dets = raw_dets
                last_assessments = assessments
            else:
                annotated_frame = draw_safety_annotations(
                    frame,
                    last_dets,
                    last_assessments,
                    anomaly_score=last_anomaly_score,
                    anomaly_flag=last_anomaly_flag,
                )

            writer.write(annotated_frame)
            frame_idx += 1

            if frame_idx % 15 == 0:
                pct = min(90.0, round((frame_idx / max(1, total_frames)) * 90.0, 1))
                inspection.progress = pct
                db.commit()

        cap.release()
        cap = None
        writer.release()
        writer = None

        inspection.progress = 92.0
        db.commit()

        transcode_to_h264_mp4(raw_out_mp4, final_out_mp4)

        worker_summaries = temporal_tracker.finalize_worker_summaries()
        worker_id_map: Dict[int, int] = {}
        for ws in worker_summaries:
            w_row = Worker(
                inspection_id=inspection.id,
                tracking_id=ws["tracking_id"],
                first_seen=ws["first_seen"],
                last_seen=ws["last_seen"],
                helmet_status=ws["helmet_status"],
                vest_status=ws["vest_status"],
                gloves_status=ws["gloves_status"],
                boots_status=ws["boots_status"],
                goggles_status=ws["goggles_status"],
                visibility_status=ws["visibility_status"],
                compliance_status=ws["compliance_status"],
            )
            db.add(w_row)
            db.flush()
            worker_id_map[ws["tracking_id"]] = w_row.id

        if stored_detections_buffer:
            db.add_all(stored_detections_buffer)

        for inc in all_incidents:
            wtid = inc.get("worker_tracking_id")
            db.add(
                Incident(
                    inspection_id=inspection.id,
                    worker_id=worker_id_map.get(wtid) if wtid is not None else None,
                    worker_tracking_id=wtid,
                    violation_type=inc["violation_type"],
                    severity=inc["severity"],
                    confidence=inc["confidence"],
                    evidence_path=inc.get("evidence_path"),
                    frame_number=inc["frame_number"],
                    timestamp=inc["timestamp"],
                    visibility_status=inc["visibility_status"],
                    review_status=inc["review_status"],
                    corrective_action=inc["corrective_action"],
                    temporal_source=inc["temporal_source"],
                )
            )

        total_workers = len(worker_summaries)
        compliant_workers = sum(1 for w in worker_summaries if w["compliance_status"] == "compliant")
        compliance_pct = round((compliant_workers / total_workers) * 100.0, 2) if total_workers > 0 else 100.0
        confirmed_violations = sum(1 for inc in all_incidents if inc["severity"] != "review_required")
        pending_reviews = sum(1 for inc in all_incidents if inc["severity"] == "review_required")
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        inspection.processed_filename = final_out_fname
        inspection.status = "completed"
        inspection.progress = 100.0
        inspection.total_workers = total_workers
        inspection.total_violations = confirmed_violations
        inspection.pending_reviews = pending_reviews
        inspection.compliance_percentage = compliance_pct
        inspection.anomaly_score = max_anomaly_score
        inspection.anomaly_flag = bool(max_anomaly_score is not None and max_anomaly_score > anomaly_thresh)
        inspection.model_version = f"{registry.detector.model_version} | {registry.lstm.model_version}"
        inspection.processing_time_ms = elapsed_ms
        inspection.summary_json = json.dumps(
            {
                "video_metadata": {
                    "frames_processed": frame_idx,
                    "sampled_frames": sampled_count,
                    "sample_rate": sample_rate,
                    "fps": round(fps, 2),
                    "width": width,
                    "height": height,
                    "duration_seconds": round(frame_idx / fps, 2),
                },
                "lstm_active": registry.lstm.model is not None,
                "max_anomaly_score": max_anomaly_score,
            }
        )
        db.commit()
    except Exception as exc:
        logger.exception("Video inspection %s failed: %s", inspection_id, exc)
        db.rollback()
        inspection = db.query(Inspection).filter(Inspection.id == inspection_id).first()
        if inspection:
            inspection.status = "failed"
            inspection.error_message = str(exc)
            db.commit()
    finally:
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()
        db.close()
