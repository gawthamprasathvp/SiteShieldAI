"""Dashboard analytics routes powered strictly by live database records."""

from collections import Counter, defaultdict
from typing import Dict, List

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.core.security import get_current_user
from app.database.session import get_db
from app.models.db_models import Incident, Inspection, ModelMetric, User

router = APIRouter(prefix="/api/dashboard", tags=["Dashboard"])


@router.get("/summary")
def get_dashboard_summary(
    db: Session = Depends(get_db),
    _user: User = Depends(get_current_user),
):
    inspections = db.query(Inspection).order_by(Inspection.created_at.desc()).all()
    incidents = db.query(Incident).all()

    completed = [i for i in inspections if i.status == "completed"]
    total_inspections = len(completed)
    total_workers = sum(i.total_workers for i in completed)
    total_violations = sum(i.total_violations for i in completed)

    if completed:
        avg_compliance = round(sum(i.compliance_percentage for i in completed) / len(completed), 2)
    else:
        avg_compliance = None

    critical_incidents = sum(1 for inc in incidents if inc.severity == "critical" and inc.review_status != "false_positive")
    pending_reviews = sum(1 for inc in incidents if inc.review_status == "pending_review")

    non_fp_violations = [
        inc.violation_type
        for inc in incidents
        if inc.review_status != "false_positive" and inc.severity != "review_required"
    ]
    most_common = Counter(non_fp_violations).most_common(1)[0][0] if non_fp_violations else None

    recent_activity = [
        {
            "id": i.id,
            "inspection_type": i.inspection_type,
            "source_filename": i.source_filename,
            "status": i.status,
            "total_workers": i.total_workers,
            "total_violations": i.total_violations,
            "compliance_percentage": i.compliance_percentage,
            "anomaly_flag": i.anomaly_flag,
            "created_at": i.created_at.isoformat(),
        }
        for i in inspections[:8]
    ]

    latest_metrics = db.query(ModelMetric).order_by(ModelMetric.created_at.desc()).limit(6).all()
    model_summary = [
        {
            "model_name": m.model_name,
            "model_version": m.model_version,
            "model_role": m.model_role,
            "precision": m.precision,
            "recall": m.recall,
            "f1_score": m.f1_score,
            "map50": m.map50,
            "map50_95": m.map50_95,
            "inference_latency_ms": m.inference_latency_ms,
        }
        for m in latest_metrics
    ]

    return {
        "has_data": len(inspections) > 0,
        "total_inspections": total_inspections,
        "total_workers_detected": total_workers,
        "compliance_percentage": avg_compliance,
        "total_violations": total_violations,
        "critical_incidents": critical_incidents,
        "pending_manual_reviews": pending_reviews,
        "most_common_violation": most_common,
        "recent_activity": recent_activity,
        "model_metrics": model_summary,
    }


@router.get("/trends")
def get_dashboard_trends(
    db: Session = Depends(get_db),
    _user: User = Depends(get_current_user),
):
    completed = (
        db.query(Inspection)
        .filter(Inspection.status == "completed")
        .order_by(Inspection.created_at.asc())
        .all()
    )
    incidents = db.query(Incident).filter(Incident.review_status != "false_positive").all()

    daily_comp: Dict[str, List[float]] = defaultdict(list)
    for insp in completed:
        day = insp.created_at.strftime("%Y-%m-%d")
        daily_comp[day].append(insp.compliance_percentage)

    daily_inc_count: Dict[str, int] = defaultdict(int)
    for inc in incidents:
        day = inc.created_at.strftime("%Y-%m-%d")
        daily_inc_count[day] += 1

    all_days = sorted(set(daily_comp.keys()) | set(daily_inc_count.keys()))
    compliance_trend = [
        {
            "date": day,
            "compliance_percentage": round(sum(daily_comp[day]) / len(daily_comp[day]), 2)
            if daily_comp[day]
            else None,
            "incident_count": daily_inc_count[day],
            "inspection_count": len(daily_comp[day]),
        }
        for day in all_days
    ]

    return {"compliance_trend": compliance_trend}


@router.get("/violations")
def get_dashboard_violations(
    db: Session = Depends(get_db),
    _user: User = Depends(get_current_user),
):
    incidents = db.query(Incident).filter(Incident.review_status != "false_positive").all()
    by_category = Counter(inc.violation_type for inc in incidents)
    by_severity = Counter(inc.severity for inc in incidents)

    return {
        "by_category": [{"category": k, "count": v} for k, v in by_category.most_common()],
        "by_severity": [{"severity": k, "count": v} for k, v in by_severity.items()],
    }
