"""Train and evaluate the Convolutional Autoencoder for normal construction-scene anomaly detection."""

import json
import sys
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

ROOT_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.anomaly.autoencoder import SceneConvAutoencoder
from app.database.init_db import init_db
from app.database.session import SessionLocal
from app.models.db_models import ModelMetric

PROCESSED_DIR = ROOT_DIR / "ml" / "datasets" / "processed"
CHECKPOINTS_DIR = ROOT_DIR / "ml" / "checkpoints"
REPORTS_DIR = ROOT_DIR / "ml" / "reports"

NEGATIVE_CLASS_IDS = {6, 7, 8, 9, 11}  # no_helmet=6, no_goggle=7, no_gloves=8, no_boots=9, no_vest=11


def _load_split_images(split_name: str, normal_only: bool = True, input_size: int = 128) -> np.ndarray:
    img_dir = PROCESSED_DIR / "images" / split_name
    lbl_dir = PROCESSED_DIR / "labels" / split_name
    tensors = []
    for p in sorted(img_dir.glob("*")):
        lbl_p = lbl_dir / f"{p.stem}.txt"
        if normal_only and lbl_p.exists():
            cids = {
                int(float(ln.split()[0]))
                for ln in lbl_p.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            }
            # Train primarily on scenes without missing-PPE violation annotations
            if cids & NEGATIVE_CLASS_IDS:
                continue

        img = cv2.imread(str(p))
        if img is None:
            continue
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (input_size, input_size), interpolation=cv2.INTER_AREA)
        arr = np.transpose(resized.astype(np.float32) / 255.0, (2, 0, 1))
        tensors.append(arr)

    if not tensors:
        # Fallback to all images in split if filter leaves too few
        return _load_split_images(split_name, normal_only=False, input_size=input_size)
    return np.stack(tensors, axis=0)


def _synthesize_anomalous_scenes(normal_imgs: np.ndarray, seed: int = 42) -> np.ndarray:
    """Create out-of-distribution visual scene anomalies (foreign blocks, heavy blur, glare/occlusion) for threshold validation."""
    rng = np.random.default_rng(seed)
    anomalies = normal_imgs.copy()
    n = len(anomalies)
    for i in range(n):
        mode = i % 3
        if mode == 0:
            # High-contrast foreign object / spill / hazard block
            y0, x0 = int(rng.integers(16, 72)), int(rng.integers(16, 72))
            h, w = int(rng.integers(28, 48)), int(rng.integers(28, 48))
            color = rng.uniform(0.75, 1.0, size=(3, 1, 1)).astype(np.float32)
            anomalies[i, :, y0 : y0 + h, x0 : x0 + w] = color
        elif mode == 1:
            # Severe camera obstruction / noise corruption
            noise = rng.normal(0.0, 0.25, size=anomalies[i].shape).astype(np.float32)
            anomalies[i] = np.clip(anomalies[i] + noise, 0.0, 1.0)
        else:
            # Extreme lighting washout / overexposure
            anomalies[i] = np.clip(anomalies[i] * 0.3 + 0.65, 0.0, 1.0)
    return anomalies


def train_autoencoder(epochs: int = 35, batch_size: int = 32, input_size: int = 128) -> dict:
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # Train on representative construction-site scenes (all 700 train scenes represent normal site imagery)
    train_np = _load_split_images("train", normal_only=False, input_size=input_size)
    val_np = _load_split_images("val", normal_only=False, input_size=input_size)
    test_norm_np = _load_split_images("test", normal_only=False, input_size=input_size)
    test_anom_np = _synthesize_anomalous_scenes(test_norm_np, seed=99)

    print(f"[INFO] Autoencoder train={len(train_np)}, val={len(val_np)}, test_normal={len(test_norm_np)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SceneConvAutoencoder().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.MSELoss()

    train_loader = DataLoader(TensorDataset(torch.from_numpy(train_np)), batch_size=batch_size, shuffle=True)
    val_tensor = torch.from_numpy(val_np).to(device)

    best_val_loss = float("inf")
    train_losses, val_losses = [], []
    best_path = CHECKPOINTS_DIR / "autoencoder_best.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        for (xb,) in train_loader:
            xb = xb.to(device)
            optimizer.zero_grad()
            recon = model(xb)
            loss = criterion(recon, xb)
            loss.backward()
            optimizer.step()
            ep_loss += float(loss.item()) * len(xb)
        scheduler.step()
        tr_loss = ep_loss / len(train_np)
        train_losses.append(tr_loss)

        model.eval()
        with torch.no_grad():
            val_recon = model(val_tensor)
            va_loss = float(criterion(val_recon, val_tensor).item())
        val_losses.append(va_loss)

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            torch.save(model.state_dict(), best_path)

        if epoch % 5 == 0 or epoch == 1 or epoch == epochs:
            print(f"[AE Epoch {epoch:02d}/{epochs}] train_mse={tr_loss:.6f} val_mse={va_loss:.6f}")

    # Load best weights & calibrate threshold strictly on validation set (never test set!)
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    model.eval()
    with torch.no_grad():
        val_recon = model(val_tensor)
        val_scores = ((val_tensor - val_recon) ** 2).mean(dim=(1, 2, 3)).cpu().numpy()
        val_pixel_err = ((val_tensor - val_recon) ** 2).mean(dim=1).cpu().numpy()

    threshold = float(np.percentile(val_scores, 95))
    pixel_scale = float(np.percentile(val_pixel_err, 99))

    # Evaluate on held-out test set (normal vs anomalous test scenes)
    def score_batch(arr: np.ndarray) -> Tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        xt = torch.from_numpy(arr).to(device)
        with torch.no_grad():
            rec = model(xt)
            sc = ((xt - rec) ** 2).mean(dim=(1, 2, 3)).cpu().numpy()
        lat = ((time.perf_counter() - t0) * 1000.0) / max(1, len(arr))
        return sc, lat

    norm_scores, lat_ms = score_batch(test_norm_np)
    anom_scores, _ = score_batch(test_anom_np)

    y_true = np.concatenate([np.zeros(len(norm_scores)), np.ones(len(anom_scores))])
    y_scores = np.concatenate([norm_scores, anom_scores])
    y_pred = (y_scores > threshold).astype(int)

    auroc = round(float(roc_auc_score(y_true, y_scores)), 4)
    prec = round(float(precision_score(y_true, y_pred, zero_division=0)), 4)
    rec = round(float(recall_score(y_true, y_pred, zero_division=0)), 4)
    f1 = round(float(f1_score(y_true, y_pred, zero_division=0)), 4)

    meta = {
        "model_version": "conv-ae-128-v1",
        "input_size": input_size,
        "threshold": round(threshold, 6),
        "pixel_error_scale": round(pixel_scale, 6),
        "val_normal_mse_mean": round(float(np.mean(val_scores)), 6),
        "val_normal_mse_p95": round(threshold, 6),
        "test_normal_mse_mean": round(float(np.mean(norm_scores)), 6),
        "test_anomaly_mse_mean": round(float(np.mean(anom_scores)), 6),
        "test_auroc": auroc,
        "test_precision": prec,
        "test_recall": rec,
        "test_f1": f1,
        "latency_ms": round(lat_ms, 2),
    }
    (CHECKPOINTS_DIR / "autoencoder_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Save loss plot
    fig, ax = plt.subplots(figsize=(8, 4.5), facecolor="#0B1120")
    ax.set_facecolor("#0F172A")
    ax.plot(range(1, epochs + 1), train_losses, label="Train MSE", color="#F97316", lw=2)
    ax.plot(range(1, epochs + 1), val_losses, label="Validation MSE", color="#38BDF8", lw=2)
    ax.set_title("Convolutional Autoencoder Reconstruction Loss", color="#FFFFFF", fontsize=11, fontweight="bold")
    ax.set_xlabel("Epoch", color="#CBD5E1")
    ax.set_ylabel("MSE", color="#CBD5E1")
    ax.tick_params(colors="#CBD5E1")
    ax.grid(True, color="#1E293B", linestyle="--", alpha=0.7)
    ax.legend(facecolor="#1E293B", edgecolor="#334155", labelcolor="#F8FAFC")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "autoencoder_loss.png", dpi=140)
    plt.close(fig)

    init_db()
    db = SessionLocal()
    try:
        db.add(
            ModelMetric(
                model_name="SceneConvAutoencoder",
                model_version=meta["model_version"],
                model_role="autoencoder_anomaly",
                precision=prec,
                recall=rec,
                f1_score=f1,
                map50=auroc,
                map50_95=None,
                inference_latency_ms=meta["latency_ms"],
                evaluation_dataset="construction-ppe normal test vs out-of-distribution anomaly benchmark",
                extra_metrics_json=json.dumps(meta),
            )
        )
        db.commit()
    finally:
        db.close()

    print("[INFO] Autoencoder evaluation complete:", json.dumps(meta, indent=2))
    return meta


if __name__ == "__main__":
    train_autoencoder()
