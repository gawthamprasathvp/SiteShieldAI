"""Model metrics, runtime status, artifact serving, and background training trigger."""

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import List

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.core.config import PROJECT_ROOT
from app.core.security import get_current_user, require_roles
from app.database.session import SessionLocal, get_db
from app.models.db_models import ModelMetric, User
from app.schemas.schemas import ModelMetricOut, TrainRequest
from app.services.ml_registry import get_ml_registry

router = APIRouter(prefix="/api/model", tags=["Model & Analytics"])
REPORTS_DIR = PROJECT_ROOT / "ml" / "reports"


def _run_training_subprocess(model_variant: str, epochs: int, imgsz: int) -> None:
    registry = get_ml_registry()
    train_script = PROJECT_ROOT / "ml" / "training" / "train_cnn.py"
    if not train_script.exists():
        registry.training_state.update(
            {
                "status": "failed",
                "message": "Training script ml/training/train_cnn.py not found.",
                "finished_at": datetime.now(timezone.utc).isoformat(),
            }
        )
        return

    try:
        registry.training_state.update(
            {
                "status": "running",
                "progress": 10.0,
                "message": f"Training {model_variant} for {epochs} epochs (imgsz={imgsz})...",
                "model_variant": model_variant,
                "epochs": epochs,
                "started_at": datetime.now(timezone.utc).isoformat(),
                "finished_at": None,
                "result": None,
            }
        )
        cmd = [
            sys.executable,
            str(train_script),
            "--model",
            model_variant,
            "--epochs",
            str(epochs),
            "--imgsz",
            str(imgsz),
        ]
        proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), capture_output=True, text=True, timeout=7200)
        if proc.returncode == 0:
            registry.reload_all()
            registry.training_state.update(
                {
                    "status": "completed",
                    "progress": 100.0,
                    "message": "Training and evaluation completed successfully.",
                    "finished_at": datetime.now(timezone.utc).isoformat(),
                    "result": proc.stdout[-1500:],
                }
            )
        else:
            registry.training_state.update(
                {
                    "status": "failed",
                    "progress": 0.0,
                    "message": f"Training exited with code {proc.returncode}",
                    "finished_at": datetime.now(timezone.utc).isoformat(),
                    "result": proc.stderr[-1500:],
                }
            )
    except Exception as exc:
        registry.training_state.update(
            {
                "status": "failed",
                "message": str(exc),
                "finished_at": datetime.now(timezone.utc).isoformat(),
            }
        )


@router.get("/metrics", response_model=List[ModelMetricOut])
def get_model_metrics(
    db: Session = Depends(get_db),
    _user: User = Depends(get_current_user),
):
    rows = db.query(ModelMetric).order_by(ModelMetric.created_at.desc()).all()
    out: List[ModelMetricOut] = []
    for r in rows:
        extra = None
        if r.extra_metrics_json:
            try:
                extra = json.loads(r.extra_metrics_json)
            except json.JSONDecodeError:
                extra = None
        out.append(
            ModelMetricOut(
                id=r.id,
                model_name=r.model_name,
                model_version=r.model_version,
                model_role=r.model_role,
                precision=r.precision,
                recall=r.recall,
                f1_score=r.f1_score,
                map50=r.map50,
                map50_95=r.map50_95,
                inference_latency_ms=r.inference_latency_ms,
                evaluation_dataset=r.evaluation_dataset,
                extra_metrics=extra,
                created_at=r.created_at,
            )
        )
    return out


@router.get("/status")
def get_model_status(_user: User = Depends(get_current_user)):
    registry = get_ml_registry()
    available_artifacts = (
        sorted([p.name for p in REPORTS_DIR.glob("*.png")])
        if REPORTS_DIR.exists()
        else []
    )
    eval_report = None
    eval_json = REPORTS_DIR / "evaluation_summary.json"
    if eval_json.exists():
        try:
            eval_report = json.loads(eval_json.read_text(encoding="utf-8"))
        except Exception:
            eval_report = None

    return {
        "detector": {
            "loaded": registry.detector.model is not None,
            "model_version": registry.detector.model_version,
            "is_fine_tuned": registry.detector.is_fine_tuned,
            "device": registry.detector.device,
        },
        "autoencoder": {
            "loaded": registry.anomaly.model is not None,
            "model_version": registry.anomaly.model_version,
            "threshold": registry.anomaly.threshold,
        },
        "lstm": {
            "loaded": registry.lstm.model is not None,
            "model_version": registry.lstm.model_version,
            "seq_len": registry.lstm.seq_len,
            "rule_fallback_active": True,
        },
        "available_artifacts": available_artifacts,
        "evaluation_summary": eval_report,
        "training_state": registry.training_state,
    }


@router.post("/train")
def trigger_training(
    payload: TrainRequest,
    background_tasks: BackgroundTasks,
    _user: User = Depends(require_roles("admin", "safety_officer")),
):
    registry = get_ml_registry()
    if registry.training_state.get("status") == "running":
        raise HTTPException(status_code=409, detail="A training job is already running.")

    background_tasks.add_task(
        _run_training_subprocess,
        payload.model_variant,
        payload.epochs,
        payload.imgsz,
    )
    return {"message": "Model training started in background.", "status": "queued"}


@router.get("/training-status")
def get_training_status(_user: User = Depends(get_current_user)):
    return get_ml_registry().training_state


@router.get("/artifacts/{filename}")
def get_report_artifact(filename: str):
    # Prevent path traversal
    safe_name = Path(filename).name
    target = REPORTS_DIR / safe_name
    if not target.exists() or target.suffix.lower() not in {".png", ".jpg", ".json", ".md"}:
        raise HTTPException(status_code=404, detail="Artifact not found.")
    media_type = "image/png" if target.suffix.lower() == ".png" else "application/json"
    return FileResponse(str(target), media_type=media_type, filename=safe_name)
