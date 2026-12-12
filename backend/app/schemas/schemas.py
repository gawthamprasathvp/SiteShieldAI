"""Pydantic request and response schemas for SiteShield AI."""

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class UserRegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=64)
    email: str = Field(..., min_length=5, max_length=255)
    password: str = Field(..., min_length=6, max_length=128)
    role: str = Field(default="safety_officer")


class UserLoginRequest(BaseModel):
    username: str
    password: str


class UserResponse(BaseModel):
    id: int
    username: str
    email: str
    role: str
    created_at: datetime

    model_config = {"from_attributes": True}


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserResponse


class DetectionOut(BaseModel):
    id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    frame_number: int
    timestamp: float
    worker_tracking_id: Optional[int] = None

    model_config = {"from_attributes": True}


class WorkerOut(BaseModel):
    id: int
    tracking_id: int
    first_seen: float
    last_seen: float
    helmet_status: str
    vest_status: str
    gloves_status: str
    boots_status: str
    goggles_status: str
    visibility_status: str
    compliance_status: str

    model_config = {"from_attributes": True}


class IncidentOut(BaseModel):
    id: int
    inspection_id: int
    worker_id: Optional[int] = None
    worker_tracking_id: Optional[int] = None
    violation_type: str
    severity: str
    confidence: float
    evidence_path: Optional[str] = None
    frame_number: int
    timestamp: float
    visibility_status: str
    review_status: str
    reviewer_comment: Optional[str] = None
    corrective_action: Optional[str] = None
    temporal_source: str
    created_at: datetime

    model_config = {"from_attributes": True}


class IncidentReviewRequest(BaseModel):
    review_status: str = Field(..., pattern="^(pending_review|confirmed|reviewed|false_positive)$")
    reviewer_comment: Optional[str] = Field(default=None, max_length=1000)


class InspectionSummaryOut(BaseModel):
    id: int
    inspection_type: str
    source_filename: str
    processed_filename: Optional[str] = None
    status: str
    progress: float
    total_workers: int
    total_violations: int
    pending_reviews: int
    compliance_percentage: float
    anomaly_score: Optional[float] = None
    anomaly_flag: bool = False
    anomaly_heatmap_path: Optional[str] = None
    model_version: Optional[str] = None
    processing_time_ms: Optional[float] = None
    error_message: Optional[str] = None
    summary: Optional[Dict[str, Any]] = None
    created_at: datetime


class InspectionDetailOut(InspectionSummaryOut):
    workers: List[WorkerOut] = []
    incidents: List[IncidentOut] = []
    detections_count: int = 0


class ModelMetricOut(BaseModel):
    id: int
    model_name: str
    model_version: str
    model_role: str
    precision: Optional[float] = None
    recall: Optional[float] = None
    f1_score: Optional[float] = None
    map50: Optional[float] = None
    map50_95: Optional[float] = None
    inference_latency_ms: Optional[float] = None
    evaluation_dataset: str
    extra_metrics: Optional[Dict[str, Any]] = None
    created_at: datetime


class TrainRequest(BaseModel):
    epochs: int = Field(default=15, ge=1, le=200)
    model_variant: str = Field(default="yolo26n.pt")
    imgsz: int = Field(default=640, ge=320, le=1280)


class SettingsUpdateRequest(BaseModel):
    site_name: Optional[str] = None
    camera_name: Optional[str] = None
    camera_fps_target: Optional[int] = Field(default=None, ge=1, le=60)
    confidence_threshold: Optional[float] = Field(default=None, ge=0.05, le=0.95)
    violation_persistence_seconds: Optional[float] = Field(default=None, ge=0.2, le=30.0)
    frame_sampling_rate: Optional[int] = Field(default=None, ge=1, le=30)
    anomaly_threshold: Optional[float] = Field(default=None, ge=0.001, le=1.0)
    required_ppe: Optional[Dict[str, bool]] = None
    severity_mapping: Optional[Dict[str, str]] = None
    restricted_zone_enabled: Optional[bool] = None
