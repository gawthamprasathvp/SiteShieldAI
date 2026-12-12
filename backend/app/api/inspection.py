"""Image and Video Inspection API routes."""

import json
from pathlib import Path
from typing import List

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.security import get_current_user
from app.database.session import get_db
from app.models.db_models import Detection, Incident, Inspection, User, Worker
from app.schemas.schemas import (
    DetectionOut,
    IncidentOut,
    InspectionDetailOut,
    InspectionSummaryOut,
    WorkerOut,
)
from app.services.inspection_service import process_video_inspection_task, run_image_inspection
from app.utils.media import (
    ALLOWED_IMAGE_EXTS,
    ALLOWED_VIDEO_EXTS,
    validate_and_save_upload,
    validate_video_file,
)

router = APIRouter(prefix="/api/inspection", tags=["Inspection"])


def _to_summary(insp: Inspection) -> InspectionSummaryOut:
    summary = None
    if insp.summary_json:
        try:
            summary = json.loads(insp.summary_json)
        except json.JSONDecodeError:
            summary = None
    return InspectionSummaryOut(
        id=insp.id,
        inspection_type=insp.inspection_type,
        source_filename=insp.source_filename,
        processed_filename=insp.processed_filename,
        status=insp.status,
        progress=insp.progress,
        total_workers=insp.total_workers,
        total_violations=insp.total_violations,
        pending_reviews=insp.pending_reviews,
        compliance_percentage=insp.compliance_percentage,
        anomaly_score=insp.anomaly_score,
        anomaly_flag=insp.anomaly_flag,
        anomaly_heatmap_path=insp.anomaly_heatmap_path,
        model_version=insp.model_version,
        processing_time_ms=insp.processing_time_ms,
        error_message=insp.error_message,
        summary=summary,
        created_at=insp.created_at,
    )


def _to_detail(insp: Inspection, db: Session) -> InspectionDetailOut:
    base = _to_summary(insp).model_dump()
    workers = db.query(Worker).filter(Worker.inspection_id == insp.id).order_by(Worker.tracking_id.asc()).all()
    incidents = db.query(Incident).filter(Incident.inspection_id == insp.id).order_by(Incident.frame_number.asc()).all()
    det_count = db.query(Detection).filter(Detection.inspection_id == insp.id).count()
    return InspectionDetailOut(
        **base,
        workers=[WorkerOut.model_validate(w) for w in workers],
        incidents=[IncidentOut.model_validate(i) for i in incidents],
        detections_count=det_count,
    )


@router.get("", response_model=List[InspectionSummaryOut])
def list_inspections(
    db: Session = Depends(get_db),
    _user: User = Depends(get_current_user),
):
    rows = db.query(Inspection).order_by(Inspection.created_at.desc()).limit(100).all()
    return [_to_summary(r) for r in rows]


@router.post("/image", response_model=InspectionDetailOut)
async def inspect_image(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    _user: User = Depends(get_current_user),
):
    cfg = get_settings()
    content = await file.read()
    try:
        saved_path = validate_and_save_upload(
            content=content,
            original_filename=file.filename or "upload.jpg",
            upload_dir=Path(cfg.upload_dir),
            allowed_exts=ALLOWED_IMAGE_EXTS,
            max_size_mb=cfg.max_image_size_mb,
        )
        inspection = run_image_inspection(db, saved_path, file.filename or saved_path.name)
        return _to_detail(inspection, db)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Image analysis failed: {exc}") from exc


@router.post("/video", response_model=InspectionSummaryOut)
async def inspect_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    _user: User = Depends(get_current_user),
):
    cfg = get_settings()
    content = await file.read()
    try:
        saved_path = validate_and_save_upload(
            content=content,
            original_filename=file.filename or "upload.mp4",
            upload_dir=Path(cfg.upload_dir),
            allowed_exts=ALLOWED_VIDEO_EXTS,
            max_size_mb=cfg.max_video_size_mb,
        )
        # Validate readable video stream before queueing
        validate_video_file(saved_path)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    inspection = Inspection(
        inspection_type="video",
        source_filename=saved_path.name,
        status="queued",
        progress=0.0,
    )
    db.add(inspection)
    db.commit()
    db.refresh(inspection)

    background_tasks.add_task(process_video_inspection_task, inspection.id, str(saved_path))
    return _to_summary(inspection)


@router.get("/video/{inspection_id}/status")
def get_video_status(
    inspection_id: int,
    db: Session = Depends(get_db),
    _user: User = Depends(get_current_user),
):
    insp = db.query(Inspection).filter(Inspection.id == inspection_id, Inspection.inspection_type == "video").first()
    if not insp:
        raise HTTPException(status_code=404, detail="Video inspection not found.")
    return {
        "id": insp.id,
        "status": insp.status,
        "progress": insp.progress,
        "error_message": insp.error_message,
        "processed_filename": insp.processed_filename,
    }


@router.get("/video/{inspection_id}/results", response_model=InspectionDetailOut)
def get_video_results(
    inspection_id: int,
    db: Session = Depends(get_db),
    _user: User = Depends(get_current_user),
):
    insp = db.query(Inspection).filter(Inspection.id == inspection_id, Inspection.inspection_type == "video").first()
    if not insp:
        raise HTTPException(status_code=404, detail="Video inspection not found.")
    return _to_detail(insp, db)


@router.get("/video/{inspection_id}/annotated-video")
def get_annotated_video(
    inspection_id: int,
    db: Session = Depends(get_db),
):
    cfg = get_settings()
    insp = db.query(Inspection).filter(Inspection.id == inspection_id, Inspection.inspection_type == "video").first()
    if not insp or not insp.processed_filename:
        raise HTTPException(status_code=404, detail="Annotated video not available.")
    video_path = Path(cfg.output_dir) / insp.processed_filename
    if not video_path.exists():
        raise HTTPException(status_code=404, detail="Annotated video file missing on disk.")
    return FileResponse(str(video_path), media_type="video/mp4", filename=insp.processed_filename)


@router.get("/{inspection_id}", response_model=InspectionDetailOut)
def get_inspection(
    inspection_id: int,
    db: Session = Depends(get_db),
    _user: User = Depends(get_current_user),
):
    insp = db.query(Inspection).filter(Inspection.id == inspection_id).first()
    if not insp:
        raise HTTPException(status_code=404, detail="Inspection not found.")
    return _to_detail(insp, db)


@router.get("/{inspection_id}/detections", response_model=List[DetectionOut])
def get_inspection_detections(
    inspection_id: int,
    db: Session = Depends(get_db),
    _user: User = Depends(get_current_user),
):
    insp = db.query(Inspection).filter(Inspection.id == inspection_id).first()
    if not insp:
        raise HTTPException(status_code=404, detail="Inspection not found.")
    rows = (
        db.query(Detection)
        .filter(Detection.inspection_id == inspection_id)
        .order_by(Detection.frame_number.asc(), Detection.confidence.desc())
        .all()
    )
    return [DetectionOut.model_validate(r) for r in rows]


@router.get("/{inspection_id}/annotated-image")
def get_annotated_image(
    inspection_id: int,
    db: Session = Depends(get_db),
):
    cfg = get_settings()
    insp = db.query(Inspection).filter(Inspection.id == inspection_id).first()
    if not insp or not insp.processed_filename:
        raise HTTPException(status_code=404, detail="Annotated image not available.")
    img_path = Path(cfg.output_dir) / insp.processed_filename
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="Annotated image file missing on disk.")
    return FileResponse(str(img_path), media_type="image/jpeg", filename=insp.processed_filename)


@router.get("/{inspection_id}/anomaly-heatmap")
def get_anomaly_heatmap(
    inspection_id: int,
    db: Session = Depends(get_db),
):
    cfg = get_settings()
    insp = db.query(Inspection).filter(Inspection.id == inspection_id).first()
    if not insp or not insp.anomaly_heatmap_path:
        raise HTTPException(status_code=404, detail="Anomaly heatmap not available for this inspection.")
    img_path = Path(cfg.output_dir) / insp.anomaly_heatmap_path
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="Anomaly heatmap file missing on disk.")
    return FileResponse(str(img_path), media_type="image/jpeg", filename=insp.anomaly_heatmap_path)
