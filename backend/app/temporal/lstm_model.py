"""LSTM Temporal Safety Classifier and Rule-Based Temporal Persistence Engine."""

import json
import logging
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from app.detection.ppe_associator import PPE_ITEMS, WorkerAssessment
from app.temporal.rules_engine import CORRECTIVE_ACTIONS, DEFAULT_SEVERITY_MAPPING

logger = logging.getLogger("siteshield.temporal")

TEMPORAL_FEATURE_DIM = 11
TEMPORAL_SEQ_LEN = 8
TEMPORAL_CLASSES = {
    0: "compliant",
    1: "uncertain_review",
    2: "persistent_violation",
}


class TemporalSafetyLSTM(nn.Module):
    """2-layer LSTM classifier over per-worker temporal PPE observation sequences."""

    def __init__(
        self,
        input_size: int = TEMPORAL_FEATURE_DIM,
        hidden_size: int = 48,
        num_layers: int = 2,
        num_classes: int = 3,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        last_hidden = out[:, -1, :]
        return self.head(last_hidden)


def build_feature_vector(assessment: WorkerAssessment, elapsed_violation_sec: float) -> List[float]:
    """Construct the 11-dimensional temporal feature vector from a WorkerAssessment."""
    helmet = assessment.ppe_status.get("helmet")
    vest = assessment.ppe_status.get("vest")
    gloves = assessment.ppe_status.get("gloves")
    boots = assessment.ppe_status.get("boots")
    goggles = assessment.ppe_status.get("goggles")

    confs = [
        ev.confidence
        for ev in assessment.ppe_status.values()
        if ev.status in ("present", "missing") and ev.confidence > 0
    ]
    mean_conf = float(np.mean(confs)) if confs else assessment.confidence
    vis_flag = 1.0 if assessment.visibility_status == "sufficient" else 0.0

    return [
        1.0 if helmet and helmet.status == "present" else 0.0,
        1.0 if helmet and helmet.status == "missing" else 0.0,
        1.0 if vest and vest.status == "present" else 0.0,
        1.0 if vest and vest.status == "missing" else 0.0,
        1.0 if gloves and gloves.status == "missing" else 0.0,
        1.0 if boots and boots.status == "missing" else 0.0,
        1.0 if goggles and goggles.status == "missing" else 0.0,
        float(np.clip(mean_conf, 0.0, 1.0)),
        vis_flag,
        float(np.clip(elapsed_violation_sec / 10.0, 0.0, 1.0)),
        1.0 if assessment.near_forklift else 0.0,
    ]


class LSTMTemporalService:
    """Inference wrapper for TemporalSafetyLSTM with rule-based fallback."""

    def __init__(self, model_path: str, meta_path: str):
        self.model_path = Path(model_path)
        self.meta_path = Path(meta_path)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: Optional[TemporalSafetyLSTM] = None
        self.seq_len = TEMPORAL_SEQ_LEN
        self.model_version = "rule_baseline_only"
        self._load()

    def _load(self) -> None:
        if self.meta_path.exists():
            try:
                meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
                self.seq_len = int(meta.get("seq_len", TEMPORAL_SEQ_LEN))
                self.model_version = str(meta.get("model_version", "lstm-v1"))
            except Exception as exc:
                logger.warning("Failed reading LSTM metadata: %s", exc)

        if not self.model_path.exists():
            logger.info("LSTM checkpoint not found at %s; using transparent rule-based temporal engine.", self.model_path)
            return

        try:
            model = TemporalSafetyLSTM()
            state = torch.load(self.model_path, map_location=self.device, weights_only=True)
            model.load_state_dict(state)
            model.to(self.device)
            model.eval()
            self.model = model
            logger.info("Loaded LSTM temporal classifier from %s", self.model_path)
        except Exception as exc:
            logger.error("Failed loading LSTM checkpoint: %s", exc)
            self.model = None

    def predict_sequence(self, sequence: List[List[float]]) -> Tuple[Optional[str], float]:
        """Return predicted temporal class and probability, or (None, 0.0) if model not loaded."""
        if self.model is None or not sequence:
            return None, 0.0

        arr = np.array(sequence, dtype=np.float32)
        if len(arr) < self.seq_len:
            pad_count = self.seq_len - len(arr)
            pad = np.repeat(arr[:1], pad_count, axis=0)
            arr = np.vstack([pad, arr])
        elif len(arr) > self.seq_len:
            arr = arr[-self.seq_len :]

        tensor = torch.from_numpy(arr).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

        cls_idx = int(np.argmax(probs))
        return TEMPORAL_CLASSES[cls_idx], float(probs[cls_idx])


@dataclass
class TrackState:
    tracking_id: int
    first_seen: float
    last_seen: float
    feature_history: Deque[List[float]] = field(default_factory=lambda: deque(maxlen=TEMPORAL_SEQ_LEN))
    violation_streaks: Dict[str, Dict] = field(default_factory=dict)
    uncertain_streaks: Dict[str, Dict] = field(default_factory=dict)
    latest_ppe: Dict[str, str] = field(default_factory=dict)
    latest_visibility: str = "sufficient"
    latest_compliance: str = "compliant"
    emitted_episodes: Dict[str, float] = field(default_factory=dict)


class TemporalViolationTracker:
    """
    Combines ByteTrack worker IDs, rule-based violation persistence, duplicate suppression,
    and LSTM temporal pattern classification across video frames.
    """

    def __init__(
        self,
        required_ppe: Dict[str, bool],
        persistence_seconds: float = 2.0,
        severity_mapping: Optional[Dict[str, str]] = None,
        restricted_zone_enabled: bool = False,
        lstm_service: Optional[LSTMTemporalService] = None,
        episode_cooldown_seconds: float = 10.0,
    ):
        self.required_ppe = required_ppe
        self.persistence_seconds = persistence_seconds
        self.severity_mapping = {**DEFAULT_SEVERITY_MAPPING, **(severity_mapping or {})}
        self.restricted_zone_enabled = restricted_zone_enabled
        self.lstm_service = lstm_service
        self.episode_cooldown_seconds = episode_cooldown_seconds
        self.tracks: Dict[int, TrackState] = {}

    def update(
        self,
        assessments: List[WorkerAssessment],
        frame_number: int,
        timestamp: float,
    ) -> List[Dict]:
        """Update temporal state for all workers observed in the current sampled frame and return confirmed/review incidents."""
        new_incidents: List[Dict] = []

        for w in assessments:
            tid = w.tracking_id
            if tid not in self.tracks:
                self.tracks[tid] = TrackState(tracking_id=tid, first_seen=timestamp, last_seen=timestamp)
            state = self.tracks[tid]
            state.last_seen = timestamp
            state.latest_visibility = w.visibility_status

            for item in PPE_ITEMS:
                if item in w.ppe_status:
                    state.latest_ppe[item] = w.ppe_status[item].status

            # Compute current max violation elapsed time for feature vector
            max_elapsed = 0.0
            for vinfo in state.violation_streaks.values():
                max_elapsed = max(max_elapsed, timestamp - vinfo["start_ts"])

            feat = build_feature_vector(w, max_elapsed)
            state.feature_history.append(feat)

            lstm_label, lstm_prob = (
                self.lstm_service.predict_sequence(list(state.feature_history))
                if self.lstm_service is not None
                else (None, 0.0)
            )
            temporal_source = "lstm+rule" if (lstm_label is not None) else "rule_baseline"

            for item in PPE_ITEMS:
                if not self.required_ppe.get(item, False):
                    continue
                ev = w.ppe_status.get(item)
                if ev is None:
                    continue

                vkey = f"no_{item}"
                ukey = f"uncertain_{item}"

                if ev.status == "missing" and ev.visibility_sufficient:
                    # Reset uncertain streak
                    state.uncertain_streaks.pop(ukey, None)

                    if vkey not in state.violation_streaks:
                        state.violation_streaks[vkey] = {
                            "start_ts": timestamp,
                            "start_frame": frame_number,
                            "confs": [ev.confidence],
                            "obs_count": 1,
                            "best_frame": frame_number,
                            "best_ts": timestamp,
                            "best_conf": ev.confidence,
                            "bbox": w.bbox,
                            "near_forklift": w.near_forklift,
                        }
                    else:
                        st = state.violation_streaks[vkey]
                        st["confs"].append(ev.confidence)
                        st["obs_count"] += 1
                        st["near_forklift"] = st["near_forklift"] or w.near_forklift
                        if ev.confidence >= st["best_conf"]:
                            st["best_conf"] = ev.confidence
                            st["best_frame"] = frame_number
                            st["best_ts"] = timestamp
                            st["bbox"] = w.bbox

                    st = state.violation_streaks[vkey]
                    duration = timestamp - st["start_ts"]

                    # Confirm persistence: either elapsed duration >= persistence_seconds OR >= 3 consecutive observations
                    # AND if LSTM is available, verify LSTM doesn't strongly classify as compliant
                    rule_confirmed = (duration >= self.persistence_seconds and st["obs_count"] >= 2) or st["obs_count"] >= 4
                    lstm_agrees = lstm_label in (None, "persistent_violation", "uncertain_review") or lstm_prob < 0.85

                    last_emitted = state.emitted_episodes.get(vkey, -1e9)
                    if rule_confirmed and lstm_agrees and (timestamp - last_emitted >= self.episode_cooldown_seconds):
                        state.emitted_episodes[vkey] = timestamp
                        state.latest_compliance = "violation"
                        mean_conf = float(np.mean(st["confs"]))
                        severity = self.severity_mapping.get(
                            vkey, "high" if item in ("helmet", "vest") else "medium"
                        )
                        vtype_out = vkey
                        action = CORRECTIVE_ACTIONS.get(vkey, "Enforce required PPE.")
                        if st["near_forklift"] or self.restricted_zone_enabled:
                            severity = "critical"
                            vtype_out = f"{vkey}_danger_zone" if self.restricted_zone_enabled else "forklift_proximity_violation"
                            action = CORRECTIVE_ACTIONS["forklift_proximity_violation"]

                        new_incidents.append(
                            {
                                "worker_tracking_id": tid,
                                "violation_type": vtype_out,
                                "severity": severity,
                                "confidence": round(mean_conf, 4),
                                "frame_number": st["best_frame"],
                                "timestamp": round(st["best_ts"], 2),
                                "visibility_status": "sufficient",
                                "review_status": "pending_review",
                                "corrective_action": action,
                                "temporal_source": temporal_source,
                                "duration_seconds": round(duration, 2),
                                "observations": st["obs_count"],
                                "lstm_prediction": lstm_label,
                                "lstm_confidence": round(lstm_prob, 4) if lstm_label else None,
                                "bbox": st["bbox"],
                            }
                        )

                elif ev.status == "present":
                    # Reset missing & uncertain streaks when PPE is clearly seen
                    state.violation_streaks.pop(vkey, None)
                    state.uncertain_streaks.pop(ukey, None)

                elif ev.status == "uncertain":
                    # Do NOT increment missing violation streak on occlusion/low-visibility!
                    if ukey not in state.uncertain_streaks:
                        state.uncertain_streaks[ukey] = {
                            "start_ts": timestamp,
                            "obs_count": 1,
                            "bbox": w.bbox,
                            "frame": frame_number,
                            "conf": ev.confidence,
                        }
                    else:
                        ust = state.uncertain_streaks[ukey]
                        ust["obs_count"] += 1
                        ust["bbox"] = w.bbox
                        ust["frame"] = frame_number

                    ust = state.uncertain_streaks[ukey]
                    last_u_emitted = state.emitted_episodes.get(ukey, -1e9)
                    # Only emit one manual review ticket if uncertainty persists across >= 3 observations
                    if ust["obs_count"] >= 3 and (timestamp - last_u_emitted >= self.episode_cooldown_seconds * 1.5):
                        state.emitted_episodes[ukey] = timestamp
                        if state.latest_compliance != "violation":
                            state.latest_compliance = "review_required"
                        new_incidents.append(
                            {
                                "worker_tracking_id": tid,
                                "violation_type": ukey,
                                "severity": self.severity_mapping.get("uncertain_ppe", "review_required"),
                                "confidence": round(ust["conf"], 4),
                                "frame_number": frame_number,
                                "timestamp": round(timestamp, 2),
                                "visibility_status": "insufficient" if not ev.visibility_sufficient else "uncertain",
                                "review_status": "pending_review",
                                "corrective_action": CORRECTIVE_ACTIONS["uncertain_ppe"],
                                "temporal_source": temporal_source,
                                "duration_seconds": round(timestamp - ust["start_ts"], 2),
                                "observations": ust["obs_count"],
                                "lstm_prediction": lstm_label,
                                "lstm_confidence": round(lstm_prob, 4) if lstm_label else None,
                                "bbox": w.bbox,
                            }
                        )

            if state.latest_compliance != "violation" and any(
                st == "missing" for st in state.latest_ppe.values()
            ):
                state.latest_compliance = "review_required"

        return new_incidents

    def finalize_worker_summaries(self) -> List[Dict]:
        """Produce aggregated per-worker database records after video completion."""
        summaries = []
        for tid, st in sorted(self.tracks.items()):
            # Check if any violation episode was emitted for this worker
            has_confirmed_ep = any(k.startswith("no_") for k in st.emitted_episodes)
            has_uncertain_ep = any(k.startswith("uncertain_") for k in st.emitted_episodes)
            if has_confirmed_ep:
                comp = "violation"
            elif has_uncertain_ep or st.latest_compliance == "review_required":
                comp = "review_required"
            else:
                comp = "compliant"

            summaries.append(
                {
                    "tracking_id": tid,
                    "first_seen": round(st.first_seen, 2),
                    "last_seen": round(st.last_seen, 2),
                    "helmet_status": st.latest_ppe.get("helmet", "uncertain"),
                    "vest_status": st.latest_ppe.get("vest", "uncertain"),
                    "gloves_status": st.latest_ppe.get("gloves", "uncertain"),
                    "boots_status": st.latest_ppe.get("boots", "uncertain"),
                    "goggles_status": st.latest_ppe.get("goggles", "uncertain"),
                    "visibility_status": st.latest_visibility,
                    "compliance_status": comp,
                }
            )
        return summaries
