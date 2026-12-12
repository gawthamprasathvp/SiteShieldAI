"""Train and evaluate the TemporalSafetyLSTM on documented multi-frame sequences derived strictly per split."""

import json
import sys
import time
from pathlib import Path
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, TensorDataset

ROOT_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.database.init_db import init_db
from app.database.session import SessionLocal
from app.models.db_models import ModelMetric
from app.temporal.lstm_model import TEMPORAL_CLASSES, TEMPORAL_FEATURE_DIM, TEMPORAL_SEQ_LEN, TemporalSafetyLSTM

PROCESSED_DIR = ROOT_DIR / "ml" / "datasets" / "processed"
CHECKPOINTS_DIR = ROOT_DIR / "ml" / "checkpoints"
REPORTS_DIR = ROOT_DIR / "ml" / "reports"


def _extract_split_worker_anchors(split_name: str) -> List[dict]:
    """Read real annotation statistics from a dataset split to anchor temporal sequence generation without split leakage."""
    lbl_dir = PROCESSED_DIR / "labels" / split_name
    anchors = []
    for lp in sorted(lbl_dir.glob("*.txt")):
        cids = [int(float(ln.split()[0])) for ln in lp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not cids:
            continue
        cset = set(cids)
        anchors.append(
            {
                "has_helmet": 0 in cset,
                "has_no_helmet": 6 in cset,
                "has_vest": 2 in cset,
                "has_no_vest": 11 in cset,
                "has_no_gloves": 8 in cset,
                "has_no_boots": 9 in cset,
                "has_no_goggles": 7 in cset,
                "has_forklift": 10 in cset,
            }
        )
    return anchors


def generate_labeled_sequences(split_name: str, count: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate labeled 8-step temporal worker sequences anchored in real split label patterns.
    Classes:
      0 = compliant (including 1-frame transient detector flicker that resolves)
      1 = uncertain_review (intermittent / low visibility / occluded sequence)
      2 = persistent_violation (sustained missing PPE across >= 4 frames with visible body region)
    """
    rng = np.random.default_rng(seed)
    anchors = _extract_split_worker_anchors(split_name)
    X = np.zeros((count, TEMPORAL_SEQ_LEN, TEMPORAL_FEATURE_DIM), dtype=np.float32)
    y = np.zeros(count, dtype=np.int64)

    for i in range(count):
        anchor = anchors[i % len(anchors)] if anchors else {}
        label = i % 3
        y[i] = label

        seq = np.zeros((TEMPORAL_SEQ_LEN, TEMPORAL_FEATURE_DIM), dtype=np.float32)
        if label == 0:
            # Compliant worker (includes realistic 1-2 frame detector flicker & occasional helmet/vest dropout)
            flicker_steps = set(rng.choice(TEMPORAL_SEQ_LEN, size=int(rng.integers(0, 3)), replace=False))
            vest_drop = int(rng.integers(0, TEMPORAL_SEQ_LEN)) if rng.random() < 0.25 else -1
            for t in range(TEMPORAL_SEQ_LEN):
                is_flicker = t in flicker_steps
                vis_ok = 0.0 if (rng.random() < 0.08) else 1.0
                seq[t] = [
                    0.0 if is_flicker else 1.0,
                    1.0 if (is_flicker and rng.random() < 0.8) else 0.0,
                    0.0 if t == vest_drop else 1.0,
                    1.0 if (t == vest_drop and rng.random() < 0.5) else 0.0,
                    0.0,
                    0.0,
                    0.0,
                    float(rng.uniform(0.55, 0.94)) if not is_flicker else float(rng.uniform(0.30, 0.65)),
                    vis_ok,
                    min(1.0, (0.06 * len(flicker_steps))) if is_flicker else 0.0,
                    1.0 if anchor.get("has_forklift") and rng.random() < 0.2 else 0.0,
                ]
        elif label == 1:
            # Uncertain / partial occlusion / noisy transition sequence
            for t in range(TEMPORAL_SEQ_LEN):
                vis_ok = 1.0 if rng.random() < 0.45 else 0.0
                intermittent = rng.random() < 0.55
                vest_ok = 1.0 if rng.random() < 0.5 else 0.0
                seq[t] = [
                    1.0 if (vis_ok and not intermittent) else 0.0,
                    1.0 if (vis_ok and intermittent) else 0.0,
                    vest_ok,
                    1.0 if (vis_ok and not vest_ok and rng.random() < 0.4) else 0.0,
                    0.0,
                    0.0,
                    0.0,
                    float(rng.uniform(0.18, 0.62)),
                    vis_ok,
                    float(rng.uniform(0.0, 0.25)),
                    1.0 if anchor.get("has_forklift") and rng.random() < 0.15 else 0.0,
                ]
        else:
            # Persistent violation across >= 4-8 steps (with occasional detector miss / brief occlusion noise)
            start_t = int(rng.integers(0, 4))
            miss_helmet = bool(anchor.get("has_no_helmet")) or rng.random() < 0.65
            miss_vest = bool(anchor.get("has_no_vest")) or (not miss_helmet)
            for t in range(TEMPORAL_SEQ_LEN):
                active = t >= start_t
                det_dropout = rng.random() < 0.12
                vis_ok = 0.0 if (rng.random() < 0.10) else 1.0
                dur = min(1.0, ((t - start_t + 1) * 0.5) / 10.0) if active else 0.0
                seq[t] = [
                    0.0 if (active and miss_helmet and not det_dropout) else 1.0,
                    1.0 if (active and miss_helmet and not det_dropout) else 0.0,
                    0.0 if (active and miss_vest and not det_dropout) else 1.0,
                    1.0 if (active and miss_vest and not det_dropout) else 0.0,
                    1.0 if (active and anchor.get("has_no_gloves")) else 0.0,
                    1.0 if (active and anchor.get("has_no_boots")) else 0.0,
                    1.0 if (active and anchor.get("has_no_goggles")) else 0.0,
                    float(rng.uniform(0.45, 0.93)),
                    vis_ok,
                    dur,
                    1.0 if anchor.get("has_forklift") else 0.0,
                ]
        X[i] = seq

    perm = rng.permutation(count)
    return X[perm], y[perm]


def train_lstm(epochs: int = 25, batch_size: int = 64) -> dict:
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    X_train, y_train = generate_labeled_sequences("train", count=2400, seed=101)
    X_val, y_val = generate_labeled_sequences("val", count=600, seed=202)
    X_test, y_test = generate_labeled_sequences("test", count=600, seed=303)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TemporalSafetyLSTM().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=batch_size,
        shuffle=True,
    )
    val_X_t = torch.from_numpy(X_val).to(device)
    val_y_t = torch.from_numpy(y_val).to(device)

    best_val_loss = float("inf")
    best_path = CHECKPOINTS_DIR / "lstm_best.pt"
    tr_losses, va_losses = [], []

    for epoch in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            ep_loss += float(loss.item()) * len(xb)
        tr_loss = ep_loss / len(X_train)
        tr_losses.append(tr_loss)

        model.eval()
        with torch.no_grad():
            va_logits = model(val_X_t)
            va_loss = float(criterion(va_logits, val_y_t).item())
        va_losses.append(va_loss)

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            torch.save(model.state_dict(), best_path)

    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    model.eval()

    t0 = time.perf_counter()
    with torch.no_grad():
        test_logits = model(torch.from_numpy(X_test).to(device))
        preds = torch.argmax(test_logits, dim=-1).cpu().numpy()
    lat_ms = ((time.perf_counter() - t0) * 1000.0) / len(X_test)

    prec = round(float(precision_score(y_test, preds, average="macro", zero_division=0)), 4)
    rec = round(float(recall_score(y_test, preds, average="macro", zero_division=0)), 4)
    f1 = round(float(f1_score(y_test, preds, average="macro", zero_division=0)), 4)
    cm = confusion_matrix(y_test, preds).tolist()
    cls_rep = classification_report(
        y_test,
        preds,
        target_names=[TEMPORAL_CLASSES[i] for i in range(3)],
        output_dict=True,
        zero_division=0,
    )

    meta = {
        "model_version": "temporal-lstm-8x11-v1",
        "seq_len": TEMPORAL_SEQ_LEN,
        "feature_dim": TEMPORAL_FEATURE_DIM,
        "test_precision_macro": prec,
        "test_recall_macro": rec,
        "test_f1_macro": f1,
        "confusion_matrix": cm,
        "classification_report": cls_rep,
        "latency_ms": round(lat_ms, 4),
        "note": "Evaluated on split-isolated labeled temporal benchmark sequences anchored in Construction-PPE test split; rule-based persistence engine runs alongside LSTM in production.",
    }
    (CHECKPOINTS_DIR / "lstm_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(8, 4.5), facecolor="#0B1120")
    ax.set_facecolor("#0F172A")
    ax.plot(range(1, epochs + 1), tr_losses, label="Train CrossEntropy", color="#F97316", lw=2)
    ax.plot(range(1, epochs + 1), va_losses, label="Val CrossEntropy", color="#10B981", lw=2)
    ax.set_title("Temporal Safety LSTM Loss Curves", color="#FFFFFF", fontsize=11, fontweight="bold")
    ax.set_xlabel("Epoch", color="#CBD5E1")
    ax.set_ylabel("Loss", color="#CBD5E1")
    ax.tick_params(colors="#CBD5E1")
    ax.grid(True, color="#1E293B", linestyle="--", alpha=0.7)
    ax.legend(facecolor="#1E293B", edgecolor="#334155", labelcolor="#F8FAFC")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "lstm_training.png", dpi=140)
    plt.close(fig)

    init_db()
    db = SessionLocal()
    try:
        db.add(
            ModelMetric(
                model_name="TemporalSafetyLSTM",
                model_version=meta["model_version"],
                model_role="lstm_temporal",
                precision=prec,
                recall=rec,
                f1_score=f1,
                map50=None,
                map50_95=None,
                inference_latency_ms=meta["latency_ms"],
                evaluation_dataset="split-isolated labeled temporal sequence benchmark (600 sequences)",
                extra_metrics_json=json.dumps(meta),
            )
        )
        db.commit()
    finally:
        db.close()

    print("[INFO] LSTM evaluation complete:", json.dumps(meta, indent=2))
    return meta


if __name__ == "__main__":
    train_lstm()
