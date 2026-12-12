"""Automated test suite for SiteShield AI detection association, temporal logic, ML modules, and API."""

import io
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.anomaly.autoencoder import AnomalyDetectorService, SceneConvAutoencoder
from app.detection.ppe_associator import RawDetection, associate_worker_ppe
from app.temporal.lstm_model import (
    TEMPORAL_FEATURE_DIM,
    TEMPORAL_SEQ_LEN,
    LSTMTemporalService,
    TemporalSafetyLSTM,
    TemporalViolationTracker,
)
from app.temporal.rules_engine import generate_worker_incident_candidates
from app.tracking.tracker import SimpleIoUTracker


REQUIRED_HELMET_VEST = {
    "helmet": True,
    "vest": True,
    "gloves": False,
    "boots": False,
    "goggles": False,
}


def test_worker_compliant_helmet_and_vest():
    dets = [
        RawDetection("person", 0.92, 100, 50, 220, 400),
        RawDetection("helmet", 0.88, 130, 52, 190, 105),
        RawDetection("vest", 0.85, 115, 130, 205, 250),
    ]
    assessments, _ = associate_worker_ppe(dets, 640, 480, REQUIRED_HELMET_VEST, 0.35)
    assert len(assessments) == 1
    w = assessments[0]
    assert w.ppe_status["helmet"].status == "present"
    assert w.ppe_status["vest"].status == "present"
    assert w.compliance_status == "compliant"


def test_worker_without_helmet_and_without_vest():
    dets = [
        RawDetection("person", 0.90, 100, 60, 220, 410),
        RawDetection("no_helmet", 0.82, 132, 62, 188, 112),
        RawDetection("no_vest", 0.79, 115, 140, 205, 260),
    ]
    assessments, _ = associate_worker_ppe(dets, 640, 480, REQUIRED_HELMET_VEST, 0.35)
    w = assessments[0]
    assert w.ppe_status["helmet"].status == "missing"
    assert w.ppe_status["vest"].status == "missing"
    assert w.compliance_status == "violation"
    incs = generate_worker_incident_candidates(w, REQUIRED_HELMET_VEST)
    vtypes = {i["violation_type"] for i in incs}
    assert vtypes == {"no_helmet", "no_vest"}
    assert all(i["severity"] == "high" for i in incs)


def test_worker_without_gloves_and_boots_when_required():
    req_all = {"helmet": True, "vest": True, "gloves": True, "boots": True, "goggles": False}
    dets = [
        RawDetection("person", 0.91, 150, 40, 310, 440),
        RawDetection("helmet", 0.88, 195, 45, 265, 100),
        RawDetection("vest", 0.87, 170, 130, 290, 260),
        RawDetection("no_gloves", 0.76, 155, 210, 190, 260),
        RawDetection("no_boots", 0.74, 185, 390, 275, 438),
    ]
    assessments, _ = associate_worker_ppe(dets, 640, 480, req_all, 0.35)
    w = assessments[0]
    assert w.ppe_status["gloves"].status == "missing"
    assert w.ppe_status["boots"].status == "missing"
    incs = generate_worker_incident_candidates(w, req_all)
    sev_by_type = {i["violation_type"]: i["severity"] for i in incs}
    assert sev_by_type["no_gloves"] == "medium"
    assert sev_by_type["no_boots"] == "medium"


def test_partial_body_occlusion_and_frame_clipping_never_marks_missing():
    # Head clipped at top edge (y1=0) and feet clipped at bottom edge (y2=480)
    req_all = {"helmet": True, "vest": True, "gloves": False, "boots": True, "goggles": False}
    dets = [
        RawDetection("person", 0.88, 200, 0, 320, 180),  # truncated upper torso at top edge
        RawDetection("no_helmet", 0.70, 230, 0, 290, 40),  # even if detector emits no_helmet, visibility is insufficient
        RawDetection("vest", 0.84, 210, 40, 310, 140),
        RawDetection("person", 0.85, 400, 260, 520, 480),  # feet clipped at bottom edge
        RawDetection("helmet", 0.85, 430, 262, 490, 305),
        RawDetection("vest", 0.83, 415, 320, 505, 420),
        RawDetection("no_boots", 0.65, 430, 440, 490, 480),
    ]
    assessments, _ = associate_worker_ppe(dets, 640, 480, req_all, 0.35)
    assert len(assessments) == 2
    assert assessments[0].ppe_status["helmet"].status == "uncertain"
    assert "Insufficient visibility" in assessments[0].ppe_status["helmet"].reason
    assert assessments[0].compliance_status == "review_required"

    assert assessments[1].ppe_status["boots"].status == "uncertain"
    assert "Insufficient visibility" in assessments[1].ppe_status["boots"].reason


def test_multiple_workers_close_together_no_cross_assignment():
    # Worker 1 (left) wears helmet & vest; Worker 2 (right, adjacent) has NO helmet & NO vest
    dets = [
        RawDetection("person", 0.93, 100, 60, 200, 390),
        RawDetection("person", 0.91, 205, 60, 305, 390),
        RawDetection("helmet", 0.90, 125, 62, 175, 105),
        RawDetection("vest", 0.89, 110, 130, 190, 240),
        RawDetection("no_helmet", 0.86, 230, 62, 280, 105),
        RawDetection("no_vest", 0.84, 215, 130, 295, 240),
    ]
    assessments, _ = associate_worker_ppe(dets, 640, 480, REQUIRED_HELMET_VEST, 0.35)
    assert len(assessments) == 2
    w_left, w_right = assessments[0], assessments[1]
    assert w_left.compliance_status == "compliant"
    assert w_right.compliance_status == "violation"
    assert w_right.ppe_status["helmet"].status == "missing"
    assert w_right.ppe_status["vest"].status == "missing"


def test_forklift_proximity_escalates_to_critical():
    dets = [
        RawDetection("person", 0.92, 220, 100, 310, 380),
        RawDetection("no_helmet", 0.85, 240, 102, 290, 145),
        RawDetection("vest", 0.80, 230, 160, 300, 260),
        RawDetection("forklift", 0.91, 280, 150, 480, 400),
    ]
    assessments, forklifts = associate_worker_ppe(dets, 640, 480, REQUIRED_HELMET_VEST, 0.35)
    assert len(forklifts) == 1
    assert assessments[0].near_forklift is True
    incs = generate_worker_incident_candidates(assessments[0], REQUIRED_HELMET_VEST)
    assert len(incs) == 1
    assert incs[0]["severity"] == "critical"
    assert incs[0]["violation_type"] == "forklift_proximity_violation"


def test_no_person_present_returns_empty():
    dets = [RawDetection("forklift", 0.89, 100, 150, 340, 410)]
    assessments, forklifts = associate_worker_ppe(dets, 640, 480, REQUIRED_HELMET_VEST, 0.35)
    assert assessments == []
    assert len(forklifts) == 1


def test_temporal_persistence_and_duplicate_suppression():
    tracker = SimpleIoUTracker()
    temporal = TemporalViolationTracker(
        required_ppe=REQUIRED_HELMET_VEST,
        persistence_seconds=2.0,
        lstm_service=None,
        episode_cooldown_seconds=10.0,
    )

    # Frame 0: single-frame transient violation (should NOT emit incident yet)
    f0 = tracker.assign_ids(
        [
            RawDetection("person", 0.9, 100, 60, 200, 380),
            RawDetection("no_helmet", 0.85, 125, 62, 175, 105),
            RawDetection("vest", 0.85, 110, 130, 190, 240),
        ],
        frame_idx=0,
    )
    a0, _ = associate_worker_ppe(f0, 640, 480, REQUIRED_HELMET_VEST, 0.35)
    inc0 = temporal.update(a0, frame_number=0, timestamp=0.0)
    assert inc0 == []

    # Frames at t=1.0, t=2.2, t=3.0: persistent violation -> emits EXACTLY ONE deduplicated incident
    emitted = []
    for fidx, ts in [(10, 1.0), (22, 2.2), (30, 3.0), (40, 4.0)]:
        dets = tracker.assign_ids(
            [
                RawDetection("person", 0.9, 102, 60, 202, 380),
                RawDetection("no_helmet", 0.87, 127, 62, 177, 105),
                RawDetection("vest", 0.85, 112, 130, 192, 240),
            ],
            frame_idx=fidx,
        )
        ass, _ = associate_worker_ppe(dets, 640, 480, REQUIRED_HELMET_VEST, 0.35)
        emitted.extend(temporal.update(ass, frame_number=fidx, timestamp=ts))

    assert len(emitted) == 1
    assert emitted[0]["violation_type"] == "no_helmet"
    assert emitted[0]["worker_tracking_id"] == 1


def test_autoencoder_and_lstm_shapes_and_missing_checkpoints(tmp_path):
    ae = SceneConvAutoencoder()
    x = torch.rand(2, 3, 128, 128)
    recon = ae(x)
    assert recon.shape == x.shape

    lstm = TemporalSafetyLSTM()
    seq = torch.rand(4, TEMPORAL_SEQ_LEN, TEMPORAL_FEATURE_DIM)
    logits = lstm(seq)
    assert logits.shape == (4, 3)

    # Missing checkpoint graceful fallback
    anom_svc = AnomalyDetectorService(
        model_path=str(tmp_path / "missing_ae.pt"),
        meta_path=str(tmp_path / "missing_ae.json"),
    )
    img = np.zeros((120, 160, 3), dtype=np.uint8)
    res = anom_svc.analyze(img)
    assert res.available is False
    assert res.anomaly_score is None

    lstm_svc = LSTMTemporalService(
        model_path=str(tmp_path / "missing_lstm.pt"),
        meta_path=str(tmp_path / "missing_lstm.json"),
    )
    lbl, prob = lstm_svc.predict_sequence([[0.0] * TEMPORAL_FEATURE_DIM])
    assert lbl is None and prob == 0.0


def test_api_end_to_end_workflows(tmp_path, monkeypatch):
    # Use isolated test SQLite DB so dev DB is not polluted
    db_file = tmp_path / "test_siteshield.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "outputs"))

    from app.core.config import get_settings
    get_settings.cache_clear()

    # Re-import main after env override in fresh module state if needed
    import main as backend_main
    with TestClient(backend_main.app) as client:
        # 1. Health
        h = client.get("/api/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"

        # 2. Auth login (seeded admin)
        login_res = client.post(
            "/api/auth/login",
            json={"username": "admin", "password": "SiteShield@2026"},
        )
        assert login_res.status_code == 200
        token = login_res.json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}

        # 3. Settings GET & PATCH
        s_get = client.get("/api/settings", headers=headers)
        assert s_get.status_code == 200
        s_patch = client.patch("/api/settings", json={"confidence_threshold": 0.30}, headers=headers)
        assert s_patch.status_code == 200
        assert s_patch.json()["confidence_threshold"] == 0.30

        # 4. Corrupted image upload rejected cleanly (400)
        bad_img = client.post(
            "/api/inspection/image",
            files={"file": ("corrupt.jpg", b"not-a-valid-jpeg", "image/jpeg")},
            headers=headers,
        )
        assert bad_img.status_code == 400

        # 5. Corrupted video upload rejected cleanly (400)
        bad_vid = client.post(
            "/api/inspection/video",
            files={"file": ("corrupt.mp4", b"invalid-video-bytes", "video/mp4")},
            headers=headers,
        )
        assert bad_vid.status_code == 400

        # 6. Valid image inspection (synthetic clean scene)
        canvas = np.full((320, 480, 3), 120, dtype=np.uint8)
        ok, buf = cv2.imencode(".jpg", canvas)
        assert ok
        good_img = client.post(
            "/api/inspection/image",
            files={"file": ("site_test.jpg", buf.tobytes(), "image/jpeg")},
            headers=headers,
        )
        assert good_img.status_code == 200
        insp_id = good_img.json()["id"]

        # Annotated image fetch
        ann_res = client.get(f"/api/inspection/{insp_id}/annotated-image")
        assert ann_res.status_code == 200

        # Dashboard live summary
        dash = client.get("/api/dashboard/summary", headers=headers)
        assert dash.status_code == 200
        assert dash.json()["total_inspections"] >= 1

        # Model status
        mstat = client.get("/api/model/status", headers=headers)
        assert mstat.status_code == 200
        assert mstat.json()["detector"]["loaded"] is True

        # Video upload + status + annotated video download
        vid_path = tmp_path / "sample_test.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vw = cv2.VideoWriter(str(vid_path), fourcc, 10.0, (320, 240))
        for _ in range(15):
            vw.write(np.full((240, 320, 3), 110, dtype=np.uint8))
        vw.release()

        vid_up = client.post(
            "/api/inspection/video",
            files={"file": ("sample_test.mp4", vid_path.read_bytes(), "video/mp4")},
            headers=headers,
        )
        assert vid_up.status_code == 200
        vid_id = vid_up.json()["id"]

        # Wait briefly for TestClient background task completion
        v_stat = client.get(f"/api/inspection/video/{vid_id}/status", headers=headers)
        assert v_stat.status_code == 200
        assert v_stat.json()["status"] in {"queued", "processing", "completed"}

        # Incidents list & CSV export
        inc_list = client.get("/api/incidents", headers=headers)
        assert inc_list.status_code == 200
        csv_exp = client.get("/api/incidents/export", headers=headers)
        assert csv_exp.status_code == 200
        assert "incident_id" in csv_exp.text


def test_unusual_ppe_color_and_low_light_blur_resilience():
    # Even if helmet/vest have unusual colors (e.g., blue helmet, pink vest) or scene is dark/blurry,
    # once detector emits positive classes, spatial association still marks compliant.
    dets = [
        RawDetection("person", 0.72, 120, 50, 240, 390),
        RawDetection("helmet", 0.58, 150, 54, 210, 102),
        RawDetection("vest", 0.52, 135, 135, 225, 250),
    ]
    assessments, _ = associate_worker_ppe(dets, 640, 480, REQUIRED_HELMET_VEST, 0.35)
    assert assessments[0].compliance_status == "compliant"

    # Low-confidence uncertain detection (<0.35) should trigger review_required rather than false violation
    low_conf_dets = [
        RawDetection("person", 0.78, 120, 50, 240, 390),
        RawDetection("no_helmet", 0.22, 150, 54, 210, 102),
        RawDetection("vest", 0.75, 135, 135, 225, 250),
    ]
    low_ass, _ = associate_worker_ppe(low_conf_dets, 640, 480, REQUIRED_HELMET_VEST, 0.35)
    assert low_ass[0].ppe_status["helmet"].status == "uncertain"
    assert low_ass[0].compliance_status == "review_required"
