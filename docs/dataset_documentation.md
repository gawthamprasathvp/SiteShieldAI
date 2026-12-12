# SiteShield AI — Dataset Documentation & Attribution

## 1. Primary Dataset: Ultralytics Construction-PPE

- **Source URL**: `https://github.com/ultralytics/assets/releases/download/v0.0.0/construction-ppe.zip`
- **Documentation**: `https://docs.ultralytics.com/datasets/detect/construction-ppe`
- **License**: Creative Commons Attribution 4.0 International (**CC BY 4.0**)
- **Total Images**: 1,000 high-resolution images (`1152`–`2048` px wide, `848`–`2048` px high)
- **Total Bounding Box Annotations**: 14,863 across 12 classes
- **Data Integrity Check** (`ml/datasets/download_and_inspect.py`):
  - Corrupted images: `0`
  - Missing label files: `0`
  - Empty label files: `0`
  - Invalid bounding boxes: `0`
  - Exact MD5 duplicate groups: `0`
  - Near-duplicate perceptual dHash groups: `0`

### Verified Class Taxonomy (`construction-ppe/data.yaml`)

| Class ID | Name | Total Annotations | Images Present |
| ---: | --- | ---: | ---: |
| 0 | `helmet` | 1,576 | 759 |
| 1 | `gloves` | 1,929 | 682 |
| 2 | `vest` | 1,816 | 801 |
| 3 | `boots` | 2,484 | 731 |
| 4 | `goggles` | 751 | 539 |
| 5 | `Person` | 2,443 | 991 |
| 6 | `no_helmet` | 813 | 428 |
| 7 | `no_goggle` | 347 | 283 |
| 8 | `no_gloves` | 1,042 | 434 |
| 9 | `no_boots` | 747 | 315 |
| 10 | `forklift` | 348 | 247 |
| 11 | `no_vest` | 567 | 384 |

> **Important Inspection Note**: In `construction-ppe/data.yaml`, `Person` (ID 5) is capitalized, `no_goggle` (ID 7) uses singular form, `forklift` is ID 10, and `no_vest` is ID 11. SiteShield AI normalizes class names at inference time (`Person` -> `person`, `no_goggle` -> `no_goggles`) without altering the underlying training label indices.

## 2. Reproducible 70 / 15 / 15 Split (`ml/datasets/prepare_splits.py`)

The raw archive ships with 800 `train` and 200 `val` images and no dedicated `test` split. To prevent evaluation leakage and create an untouched held-out test set:
- Images were grouped by 64-bit perceptual difference hash (`dHash`) prior to splitting.
- Groups were deterministically split (`seed=42`) into:
  - **Train**: 700 images (70.0%, 10,278 annotations)
  - **Validation**: 150 images (15.0%, 2,318 annotations)
  - **Test**: 150 images (15.0%, 2,267 annotations)
- The test split was strictly excluded from CNN fine-tuning, Autoencoder training/threshold calibration, and LSTM sequence training.

## 3. Additional Datasets Evaluated (Discovery & Compatibility Audit)

| Dataset | Source | License | Classes | Compatibility Decision |
| --- | --- | --- | --- | --- |
| **SHWD (Safety Helmet Wearing Dataset)** | `njvisionpower/Safety-Helmet-Wearing-Dataset` (GitHub / Google Drive) | MIT License | 2 classes: `hat`, `person` (bare head only) | **Not merged.** SHWD's `person` label denotes an unhelmeted *head*, not a full worker body, and lacks vest/gloves/boots/goggles/forklift annotations. Merging without re-annotating full bodies would corrupt `Person` localization and break worker-level torso/foot PPE association. Also distributed via Google Drive/Baidu links rather than direct automated archive download. |
| **Hard Hat Workers** | Roboflow Universe (`joseph-nelson/hard-hat-workers`) | Public Domain / CC BY 4.0 | 3 classes: `head`, `helmet`, `person` | **Not merged.** Requires Roboflow API key authentication and covers only 3 classes (missing vest, gloves, boots, goggles, and equipment). |

## 4. Known Dataset Limitations

1. **Class Imbalance**: `boots` (2,484) and `Person` (2,443) have ~7x more instances than `no_goggle` (347) and `forklift` (348).
2. **Test Set Size**: With 150 test images, minority classes such as `forklift` (40 test instances) and `no_goggle` (44 test instances) have modest statistical support.
3. **Lack of Multi-Frame Video Labels**: Construction-PPE consists of still images rather than continuous annotated CCTV video tracks. Temporal LSTM evaluation is therefore documented separately on split-isolated temporal benchmark sequences, while live video processing uses ByteTrack + a deterministic persistence rule baseline alongside the LSTM.
