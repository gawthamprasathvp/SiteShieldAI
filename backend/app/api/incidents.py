"""Incident listing, filtering, review workflow, and report export routes."""

import csv
import io
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.core.security import get_current_user, require_roles
from app.database.session import get_db
from app.models.db_models import Incident, User
from app.schemas.schemas import IncidentOut, IncidentReviewRequest

router = APIRouter(prefix="/api/incidents", tags=["Incidents"])


def _apply_incident_filters(
    query,
    date_from: Optional[str],
    date_to: Optional[str],
    violation_type: Optional[str],
    severity: Optional[str],
    review_status: Optional[str],
):
    if violation_type:
        query = query.filter(Incident.violation_type == violation_type)
    if severity:
        query = query.filter(Incident.severity == severity)
    if review_status:
        query = query.filter(Incident.review_status == review_status)
    if date_from:
        try:
            dt_from = datetime.fromisoformat(date_from)
            query = query.filter(Incident.created_at >= dt_from)
        except ValueError:
            pass
    if date_to:
        try:
            dt_to = datetime.fromisoformat(date_to)
            query = query.filter(Incident.created_at <= dt_to)
        except ValueError:
            pass
    return query


@router.get("", response_model=list[IncidentOut])
def list_incidents(
    date_from: Optional[str] = Query(default=None),
    date_to: Optional[str] = Query(default=None),
    violation_type: Optional[str] = Query(default=None),
    severity: Optional[str] = Query(default=None),
    review_status: Optional[str] = Query(default=None),
    limit: int = Query(default=200, ge=1, le=1000),
    db: Session = Depends(get_db),
    _user: User = Depends(get_current_user),
):
    query = db.query(Incident)
    query = _apply_incident_filters(query, date_from, date_to, violation_type, severity, review_status)
    rows = query.order_by(Incident.created_at.desc()).limit(limit).all()
    return [IncidentOut.model_validate(r) for r in rows]


@router.get("/export")
def export_incidents_csv(
    date_from: Optional[str] = Query(default=None),
    date_to: Optional[str] = Query(default=None),
    violation_type: Optional[str] = Query(default=None),
    severity: Optional[str] = Query(default=None),
    review_status: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
    _user: User = Depends(get_current_user),
):
    query = db.query(Incident)
    query = _apply_incident_filters(query, date_from, date_to, violation_type, severity, review_status)
    rows = query.order_by(Incident.created_at.desc()).all()

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "incident_id",
            "inspection_id",
            "worker_tracking_id",
            "violation_type",
            "severity",
            "confidence",
            "frame_number",
            "timestamp_sec",
            "visibility_status",
            "review_status",
            "reviewer_comment",
            "corrective_action",
            "temporal_source",
            "created_at",
        ]
    )
    for r in rows:
        writer.writerow(
            [
                r.id,
                r.inspection_id,
                r.worker_tracking_id,
                r.violation_type,
                r.severity,
                r.confidence,
                r.frame_number,
                r.timestamp,
                r.visibility_status,
                r.review_status,
                r.reviewer_comment or "",
                r.corrective_action or "",
                r.temporal_source,
                r.created_at.isoformat(),
            ]
        )

    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=siteshield_incidents_report.csv"},
    )


@router.get("/{incident_id}", response_model=IncidentOut)
def get_incident(
    incident_id: int,
    db: Session = Depends(get_db),
    _user: User = Depends(get_current_user),
):
    inc = db.query(Incident).filter(Incident.id == incident_id).first()
    if not inc:
        raise HTTPException(status_code=404, detail="Incident not found.")
    return IncidentOut.model_validate(inc)


@router.patch("/{incident_id}/review", response_model=IncidentOut)
def review_incident(
    incident_id: int,
    payload: IncidentReviewRequest,
    db: Session = Depends(get_db),
    _user: User = Depends(require_roles("admin", "safety_officer")),
):
    inc = db.query(Incident).filter(Incident.id == incident_id).first()
    if not inc:
        raise HTTPException(status_code=404, detail="Incident not found.")

    inc.review_status = payload.review_status
    if payload.reviewer_comment is not None:
        inc.reviewer_comment = payload.reviewer_comment
    db.commit()
    db.refresh(inc)
    return IncidentOut.model_validate(inc)
