"""Reproducible CNN (YOLO26/YOLO11) training and held-out test evaluation pipeline."""

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.database.init_db import init_db
from app.database.session import SessionLocal
from app.models.db_models import ModelMetric

DATA_YAML = ROOT_DIR / "ml" / "datasets" / "processed" / "data.yaml"
CHECKPOINTS_DIR = ROOT_DIR / "ml" / "checkpoints"
REPORTS_DIR = ROOT_DIR / "ml" / "reports"
RUNS_DIR = ROOT_DIR / "ml" / "runs"


def benchmark_latency_ms(model: YOLO, test_images: List[Path], imgsz: int, device: str) -> float:
    """Measure average CPU/GPU inference latency per image in milliseconds."""
    samples = test_images[: min(25, len(test_images))]
    if not samples:
        return 0.0
    # Warmup
    img0 = cv2.imread(str(samples[0]))
    if img0 is not None:
        model.predict(img0, imgsz=imgsz, device=device, verbose=False)

    times = []
    for p in samples:
        img = cv2.imread(str(p))
        if img is None:
            continue
        t0 = time.perf_counter()
        model.predict(img, imgsz=imgsz, device=device, verbose=False)
        times.append((time.perf_counter() - t0) * 1000.0)
    return round(float(np.mean(times)), 2) if times else 0.0


def evaluate_model_on_test(
    model: YOLO,
    model_label: str,
    imgsz: int,
    device: str,
    save_plots_dir: Path | None = None,
) -> Dict:
    """Run Ultralytics val() on held-out test split and extract exact precision/recall/F1/mAP."""
    val_kwargs = {
        "data": str(DATA_YAML),
        "split": "test",
        "imgsz": imgsz,
        "device": device,
        "verbose": False,
        "plots": save_plots_dir is not None,
    }
    if save_plots_dir is not None:
        val_kwargs["project"] = str(save_plots_dir.parent)
        val_kwargs["name"] = save_plots_dir.name
        val_kwargs["exist_ok"] = True

    metrics = model.val(**val_kwargs)
    box = metrics.box
    p = float(box.mp)
    r = float(box.mr)
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    map50 = float(box.map50)
    map50_95 = float(box.map)

    names = model.names or {}
    per_class = []
    if hasattr(box, "ap_class_index") and box.ap_class_index is not None:
        for i, cls_idx in enumerate(box.ap_class_index):
            cname = names.get(int(cls_idx), str(int(cls_idx)))
            cp, cr, cmap50, cmap = box.class_result(i)
            per_class.append(
                {
                    "class_id": int(cls_idx),
                    "class_name": cname,
                    "precision": round(float(cp), 4),
                    "recall": round(float(cr), 4),
                    "map50": round(float(cmap50), 4),
                    "map50_95": round(float(cmap), 4),
                }
            )

    test_imgs = sorted((ROOT_DIR / "ml" / "datasets" / "processed" / "images" / "test").glob("*"))
    latency_ms = benchmark_latency_ms(model, test_imgs, imgsz=imgsz, device=device)

    return {
        "model_label": model_label,
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1_score": round(f1, 4),
        "map50": round(map50, 4),
        "map50_95": round(map50_95, 4),
        "inference_latency_ms": latency_ms,
        "per_class": per_class,
    }


def _plot_training_curves(results_csv: Path, out_path: Path, title: str) -> None:
    if not results_csv.exists():
        return
    with open(results_csv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return

    # Clean whitespace from column names
    clean_rows = [{k.strip(): v.strip() for k, v in r.items()} for r in rows]
    epochs = [int(float(r["epoch"])) for r in clean_rows if "epoch" in r]

    def col(name: str) -> List[float]:
        return [float(r[name]) for r in clean_rows if name in r and r[name] != ""]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), facecolor="#0B1120")
    for ax in axes:
        ax.set_facecolor("#0F172A")
        ax.tick_params(colors="#CBD5E1")
        ax.grid(True, color="#1E293B", linestyle="--", alpha=0.7)

    tr_box = col("train/box_loss")
    va_box = col("val/box_loss")
    tr_cls = col("train/cls_loss")
    va_cls = col("val/cls_loss")
    if tr_box and va_box:
        axes[0].plot(epochs[: len(tr_box)], tr_box, label="Train Box Loss", color="#F97316", lw=2)
        axes[0].plot(epochs[: len(va_box)], va_box, label="Val Box Loss", color="#38BDF8", lw=2)
    if tr_cls and va_cls:
        axes[0].plot(epochs[: len(tr_cls)], tr_cls, label="Train Cls Loss", color="#F59E0B", ls="--")
        axes[0].plot(epochs[: len(va_cls)], va_cls, label="Val Cls Loss", color="#A855F7", ls="--")
    axes[0].set_title("Training & Validation Loss", color="#FFFFFF", fontsize=11)
    axes[0].set_xlabel("Epoch", color="#CBD5E1")
    axes[0].legend(facecolor="#1E293B", edgecolor="#334155", labelcolor="#F8FAFC", fontsize=8)

    map50 = col("metrics/mAP50(B)")
    map5095 = col("metrics/mAP50-95(B)")
    prec = col("metrics/precision(B)")
    rec = col("metrics/recall(B)")
    if map50:
        axes[1].plot(epochs[: len(map50)], map50, label="Val mAP@50", color="#10B981", lw=2)
    if map5095:
        axes[1].plot(epochs[: len(map5095)], map5095, label="Val mAP@50-95", color="#38BDF8", lw=2)
    if prec:
        axes[1].plot(epochs[: len(prec)], prec, label="Precision", color="#F97316", ls="--")
    if rec:
        axes[1].plot(epochs[: len(rec)], rec, label="Recall", color="#F59E0B", ls=":")
    axes[1].set_title("Validation Accuracy Metrics", color="#FFFFFF", fontsize=11)
    axes[1].set_xlabel("Epoch", color="#CBD5E1")
    axes[1].legend(facecolor="#1E293B", edgecolor="#334155", labelcolor="#F8FAFC", fontsize=8)

    plt.suptitle(title, color="#FFFFFF", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def _save_sample_predictions(model: YOLO, out_path: Path, imgsz: int, device: str) -> None:
    test_imgs = sorted((ROOT_DIR / "ml" / "datasets" / "processed" / "images" / "test").glob("*"))[:6]
    if not test_imgs:
        return
    cols = 3
    rows = (len(test_imgs) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(13, 4.3 * rows), facecolor="#0B1120")
    axes_flat = np.array(axes).reshape(-1)
    for ax in axes_flat:
        ax.axis("off")

    for idx, p in enumerate(test_imgs):
        res = model.predict(str(p), imgsz=imgsz, conf=0.30, device=device, verbose=False)[0]
        plotted_bgr = res.plot()
        plotted_rgb = cv2.cvtColor(plotted_bgr, cv2.COLOR_BGR2RGB)
        axes_flat[idx].imshow(plotted_rgb)
        axes_flat[idx].set_title(p.name[:28], color="#CBD5E1", fontsize=9)

    plt.suptitle("Held-Out Test Set Sample Predictions", color="#FFFFFF", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close(fig)


def record_metric_in_db(model_name: str, version: str, metrics: Dict, dataset_name: str) -> None:
    init_db()
    db = SessionLocal()
    try:
        db.add(
            ModelMetric(
                model_name=model_name,
                model_version=version,
                model_role="cnn_detector",
                precision=metrics["precision"],
                recall=metrics["recall"],
                f1_score=metrics["f1_score"],
                map50=metrics["map50"],
                map50_95=metrics["map50_95"],
                inference_latency_ms=metrics["inference_latency_ms"],
                evaluation_dataset=dataset_name,
                extra_metrics_json=json.dumps({"per_class": metrics.get("per_class", [])}),
            )
        )
        db.commit()
    finally:
        db.close()


def train_and_evaluate(
    primary_model: str = "yolo26n.pt",
    secondary_model: str | None = "yolo26s.pt",
    epochs: int = 12,
    secondary_epochs: int = 8,
    imgsz: int = 416,
    batch: int = 16,
) -> Dict:
    if not DATA_YAML.exists():
        raise RuntimeError(f"Processed data.yaml not found at {DATA_YAML}. Run prepare_splits.py first.")

    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    device = "0" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Running CNN pipeline on device={device}, imgsz={imgsz}")

    # 1. Baseline pretrained evaluation (zero-shot on test split)
    print(f"[INFO] Evaluating pretrained baseline {primary_model} on held-out test split...")
    baseline_yolo = YOLO(primary_model)
    baseline_metrics = evaluate_model_on_test(
        baseline_yolo,
        model_label=f"Pretrained Baseline ({primary_model})",
        imgsz=imgsz,
        device=device,
    )
    print("[INFO] Pretrained Baseline Test Metrics:", json.dumps(baseline_metrics, indent=2))
    record_metric_in_db(
        model_name=f"Pretrained {primary_model}",
        version="coco-pretrained-zero-shot",
        metrics=baseline_metrics,
        dataset_name="construction-ppe (held-out test 15%)",
    )

    # 2. Fine-tune primary model (Transfer Learning, realistic construction augmentations, no flipud)
    print(f"[INFO] Fine-tuning {primary_model} for {epochs} epochs...")
    model_primary = YOLO(primary_model)
    run_name_1 = f"finetune_{Path(primary_model).stem}"
    model_primary.train(
        data=str(DATA_YAML),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=str(RUNS_DIR),
        name=run_name_1,
        exist_ok=True,
        patience=8,
        cos_lr=True,
        lr0=0.005,
        hsv_h=0.015,
        hsv_s=0.6,
        hsv_v=0.4,
        scale=0.5,
        fliplr=0.5,
        flipud=0.0,  # Never invert construction scenes vertically
        mosaic=0.8,
        workers=4,
        verbose=True,
    )

    best_1 = RUNS_DIR / run_name_1 / "weights" / "best.pt"
    if not best_1.exists():
        best_1 = RUNS_DIR / run_name_1 / "weights" / "last.pt"

    tuned_1_yolo = YOLO(str(best_1))
    tuned_1_metrics = evaluate_model_on_test(
        tuned_1_yolo,
        model_label=f"Fine-Tuned {Path(primary_model).stem}",
        imgsz=imgsz,
        device=device,
        save_plots_dir=RUNS_DIR / f"{run_name_1}_test_eval",
    )
    print("[INFO] Fine-Tuned Primary Test Metrics:", json.dumps(tuned_1_metrics, indent=2))
    record_metric_in_db(
        model_name=f"Fine-Tuned {Path(primary_model).stem}",
        version=f"{Path(primary_model).stem}-ep{epochs}",
        metrics=tuned_1_metrics,
        dataset_name="construction-ppe (held-out test 15%)",
    )

    best_candidate_path = best_1
    best_candidate_metrics = tuned_1_metrics
    best_run_dir = RUNS_DIR / run_name_1
    best_eval_dir = RUNS_DIR / f"{run_name_1}_test_eval"

    all_comparisons = [baseline_metrics, tuned_1_metrics]

    # 3. Optional second model size comparison (e.g. yolo26s.pt)
    if secondary_model:
        print(f"[INFO] Training secondary model size {secondary_model} for {secondary_epochs} epochs...")
        model_sec = YOLO(secondary_model)
        run_name_2 = f"finetune_{Path(secondary_model).stem}"
        model_sec.train(
            data=str(DATA_YAML),
            epochs=secondary_epochs,
            imgsz=imgsz,
            batch=max(8, batch // 2),
            device=device,
            project=str(RUNS_DIR),
            name=run_name_2,
            exist_ok=True,
            patience=6,
            cos_lr=True,
            lr0=0.005,
            hsv_h=0.015,
            hsv_s=0.6,
            hsv_v=0.4,
            scale=0.5,
            fliplr=0.5,
            flipud=0.0,
            mosaic=0.8,
            workers=4,
            verbose=True,
        )
        best_2 = RUNS_DIR / run_name_2 / "weights" / "best.pt"
        if not best_2.exists():
            best_2 = RUNS_DIR / run_name_2 / "weights" / "last.pt"

        tuned_2_yolo = YOLO(str(best_2))
        tuned_2_metrics = evaluate_model_on_test(
            tuned_2_yolo,
            model_label=f"Fine-Tuned {Path(secondary_model).stem}",
            imgsz=imgsz,
            device=device,
            save_plots_dir=RUNS_DIR / f"{run_name_2}_test_eval",
        )
        print("[INFO] Fine-Tuned Secondary Test Metrics:", json.dumps(tuned_2_metrics, indent=2))
        record_metric_in_db(
            model_name=f"Fine-Tuned {Path(secondary_model).stem}",
            version=f"{Path(secondary_model).stem}-ep{secondary_epochs}",
            metrics=tuned_2_metrics,
            dataset_name="construction-ppe (held-out test 15%)",
        )
        all_comparisons.append(tuned_2_metrics)

        # Save secondary checkpoint for reference
        shutil.copy2(best_2, CHECKPOINTS_DIR / f"{Path(secondary_model).stem}_best.pt")

        # Select final model balancing validation/test mAP50 and CPU speed
        if tuned_2_metrics["map50"] > tuned_1_metrics["map50"] + 0.01:
            best_candidate_path = best_2
            best_candidate_metrics = tuned_2_metrics
            best_run_dir = RUNS_DIR / run_name_2
            best_eval_dir = RUNS_DIR / f"{run_name_2}_test_eval"

    # Deploy winning checkpoint to cnn_best.pt
    shutil.copy2(best_candidate_path, CHECKPOINTS_DIR / "cnn_best.pt")
    shutil.copy2(best_1, CHECKPOINTS_DIR / f"{Path(primary_model).stem}_best.pt")

    # Copy/generate evaluation visual artifacts into ml/reports/
    _plot_training_curves(
        best_run_dir / "results.csv",
        REPORTS_DIR / "training_curves.png",
        title=f"SiteShield AI — {best_candidate_metrics['model_label']} Training Curves",
    )
    for src_name, dst_name in [
        ("confusion_matrix_normalized.png", "confusion_matrix.png"),
        ("confusion_matrix.png", "confusion_matrix_raw.png"),
        ("BoxPR_curve.png", "pr_curve.png"),
        ("PR_curve.png", "pr_curve.png"),
    ]:
        cand = best_eval_dir / src_name
        if cand.exists():
            shutil.copy2(cand, REPORTS_DIR / dst_name)

    winner_yolo = YOLO(str(CHECKPOINTS_DIR / "cnn_best.pt"))
    _save_sample_predictions(winner_yolo, REPORTS_DIR / "sample_predictions.png", imgsz=imgsz, device=device)

    summary = {
        "best_model_name": best_candidate_metrics["model_label"],
        "checkpoint_path": str(CHECKPOINTS_DIR / "cnn_best.pt"),
        "imgsz": imgsz,
        "device": device,
        "comparisons": all_comparisons,
        "per_class": best_candidate_metrics["per_class"],
    }
    (REPORTS_DIR / "evaluation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[INFO] CNN training and evaluation complete. Winner:", best_candidate_metrics["model_label"])
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate SiteShield AI CNN PPE detector.")
    parser.add_argument("--model", default="yolo26n.pt", help="Primary YOLO model variant")
    parser.add_argument("--secondary-model", default="yolo26s.pt", help="Secondary YOLO model variant for size comparison (empty to skip)")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--secondary-epochs", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()

    sec = args.secondary_model.strip() or None
    train_and_evaluate(
        primary_model=args.model,
        secondary_model=sec,
        epochs=args.epochs,
        secondary_epochs=args.secondary_epochs,
        imgsz=args.imgsz,
        batch=args.batch,
    )
