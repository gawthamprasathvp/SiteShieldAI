"""Download and inspect the Ultralytics Construction-PPE dataset."""

import hashlib
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import requests
import yaml

ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT_DIR / "ml" / "datasets" / "raw"
ZIP_PATH = RAW_DIR / "construction-ppe.zip"
EXTRACT_DIR = RAW_DIR / "construction-ppe"
DATASET_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/construction-ppe.zip"


def download_file(url: str, dest: Path) -> None:
    """Download file with parallel HTTP Range chunks (with single-stream fallback) if not already complete."""
    from concurrent.futures import ThreadPoolExecutor

    dest.parent.mkdir(parents=True, exist_ok=True)
    head = requests.head(url, allow_redirects=True, timeout=30)
    total = int(head.headers.get("content-length", 0))
    accept_ranges = head.headers.get("accept-ranges", "").lower() == "bytes"
    final_url = head.url

    if dest.exists() and total > 0 and dest.stat().st_size == total:
        print(f"[INFO] Complete archive already exists at {dest} ({total / (1024*1024):.2f} MB)")
        return

    if accept_ranges and total > 10_000_000:
        num_workers = 8
        chunk_size = total // num_workers
        ranges = []
        for i in range(num_workers):
            start = i * chunk_size
            end = (total - 1) if i == num_workers - 1 else (start + chunk_size - 1)
            ranges.append((i, start, end))

        print(f"[INFO] Downloading {total / (1024*1024):.2f} MB with {num_workers} parallel range streams...")
        part_files = [dest.with_suffix(f".part{i}") for i in range(num_workers)]

        def _fetch_range(args):
            idx, start, end = args
            pf = part_files[idx]
            expected = end - start + 1
            if pf.exists() and pf.stat().st_size == expected:
                return
            headers = {"Range": f"bytes={start}-{end}"}
            with requests.get(final_url, headers=headers, stream=True, timeout=180) as r:
                r.raise_for_status()
                with open(pf, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 256):
                        if chunk:
                            f.write(chunk)

        with ThreadPoolExecutor(max_workers=num_workers) as ex:
            list(ex.map(_fetch_range, ranges))

        with open(dest, "wb") as out_f:
            for pf in part_files:
                out_f.write(pf.read_bytes())
                pf.unlink(missing_ok=True)
        print(f"[INFO] Parallel download complete: {dest.stat().st_size / (1024*1024):.2f} MB")
        return

    print(f"[INFO] Downloading {url} -> {dest}")
    with requests.get(url, stream=True, timeout=180) as resp:
        resp.raise_for_status()
        downloaded = 0
        with open(dest, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
        print(f"[INFO] Downloaded {downloaded / (1024*1024):.2f} MB")


def extract_zip(zip_path: Path, extract_dir: Path) -> None:
    """Extract zip archive cleanly."""
    if extract_dir.exists() and any(extract_dir.rglob("*.jpg")) or any(extract_dir.rglob("*.png")):
        print(f"[INFO] Extracted dataset already present at {extract_dir}")
        return
    extract_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Extracting {zip_path} -> {extract_dir}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)
    print("[INFO] Extraction complete.")


def compute_dhash(image: np.ndarray, hash_size: int = 8) -> str:
    """Compute perceptual difference hash (dHash) to detect near-duplicate images."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = "".join("1" if b else "0" for b in diff.flatten())
    return f"{int(bits, 2):016x}"


def inspect_dataset() -> Dict:
    """Inspect directory layout, YAML files, image integrity, class counts, and duplicates."""
    download_file(DATASET_URL, ZIP_PATH)
    extract_zip(ZIP_PATH, EXTRACT_DIR)

    yaml_files = list(EXTRACT_DIR.rglob("*.yaml")) + list(EXTRACT_DIR.rglob("*.yml"))
    print(f"[INFO] Found YAML files: {[str(p.relative_to(EXTRACT_DIR)) for p in yaml_files]}")

    yaml_contents = {}
    for yp in yaml_files:
        with open(yp, "r", encoding="utf-8") as f:
            yaml_contents[str(yp.relative_to(EXTRACT_DIR))] = yaml.safe_load(f)
            print(f"\n--- YAML: {yp.name} ---")
            print(yaml.dump(yaml_contents[str(yp.relative_to(EXTRACT_DIR))], sort_keys=False))

    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    all_images = [p for p in EXTRACT_DIR.rglob("*") if p.suffix.lower() in image_exts]
    all_labels = [p for p in EXTRACT_DIR.rglob("*.txt") if "readme" not in p.name.lower()]

    print(f"[INFO] Total images found: {len(all_images)}")
    print(f"[INFO] Total label .txt files found: {len(all_labels)}")

    split_counts = Counter()
    class_counts = Counter()
    images_per_class = defaultdict(set)
    md5_map = defaultdict(list)
    dhash_map = defaultdict(list)
    corrupted_images = []
    missing_label_images = []
    invalid_bbox_rows = []
    resolutions = []
    empty_label_files = 0

    for img_path in all_images:
        rel_parts = img_path.relative_to(EXTRACT_DIR).parts
        split_name = "unknown"
        for part in rel_parts:
            if part.lower() in {"train", "val", "valid", "test"}:
                split_name = part.lower()
                break
        split_counts[split_name] += 1

        # Infer corresponding label path
        lbl_path = None
        parts_list = list(img_path.parts)
        for idx, part in enumerate(parts_list):
            if part.lower() == "images":
                candidate = Path(*parts_list[:idx], "labels", *parts_list[idx + 1 :]).with_suffix(".txt")
                if candidate.exists():
                    lbl_path = candidate
                    break
        if lbl_path is None:
            candidate = img_path.with_suffix(".txt")
            if candidate.exists():
                lbl_path = candidate

        # Read image & hashes
        raw_bytes = img_path.read_bytes()
        md5_map[hashlib.md5(raw_bytes).hexdigest()].append(str(img_path.relative_to(EXTRACT_DIR)))
        img = cv2.imread(str(img_path))
        if img is None:
            corrupted_images.append(str(img_path.relative_to(EXTRACT_DIR)))
            continue
        h, w = img.shape[:2]
        resolutions.append((w, h))
        dhash_map[compute_dhash(img)].append(str(img_path.relative_to(EXTRACT_DIR)))

        if lbl_path is None or not lbl_path.exists():
            missing_label_images.append(str(img_path.relative_to(EXTRACT_DIR)))
            continue

        lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            empty_label_files += 1
            continue

        for line_num, line in enumerate(lines, start=1):
            parts = line.split()
            if len(parts) < 5:
                invalid_bbox_rows.append((str(lbl_path.relative_to(EXTRACT_DIR)), line_num, line))
                continue
            try:
                cls_id = int(float(parts[0]))
                xc, yc, bw, bh = map(float, parts[1:5])
                if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
                    invalid_bbox_rows.append((str(lbl_path.relative_to(EXTRACT_DIR)), line_num, line))
                class_counts[cls_id] += 1
                images_per_class[cls_id].add(str(img_path.relative_to(EXTRACT_DIR)))
            except ValueError:
                invalid_bbox_rows.append((str(lbl_path.relative_to(EXTRACT_DIR)), line_num, line))

    exact_dups = {k: v for k, v in md5_map.items() if len(v) > 1}
    near_dups = {k: v for k, v in dhash_map.items() if len(v) > 1}

    widths = [r[0] for r in resolutions]
    heights = [r[1] for r in resolutions]

    summary = {
        "total_images": len(all_images),
        "total_labels": len(all_labels),
        "original_split_counts": dict(split_counts),
        "yaml_contents": yaml_contents,
        "class_instance_counts": {int(k): int(v) for k, v in sorted(class_counts.items())},
        "class_image_presence": {int(k): len(v) for k, v in sorted(images_per_class.items())},
        "corrupted_images_count": len(corrupted_images),
        "missing_label_images_count": len(missing_label_images),
        "empty_label_files_count": empty_label_files,
        "invalid_bbox_rows_count": len(invalid_bbox_rows),
        "exact_duplicate_groups": len(exact_dups),
        "near_duplicate_dhash_groups": len(near_dups),
        "resolution_stats": {
            "min_width": int(min(widths)) if widths else 0,
            "max_width": int(max(widths)) if widths else 0,
            "median_width": int(np.median(widths)) if widths else 0,
            "min_height": int(min(heights)) if heights else 0,
            "max_height": int(max(heights)) if heights else 0,
            "median_height": int(np.median(heights)) if heights else 0,
        },
        "sample_invalid_bboxes": invalid_bbox_rows[:10],
    }

    report_path = ROOT_DIR / "ml" / "reports" / "raw_inspection.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== RAW INSPECTION SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    inspect_dataset()
