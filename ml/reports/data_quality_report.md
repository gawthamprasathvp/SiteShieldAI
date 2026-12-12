# Dataset Quality & Split Report

- **Dataset**: Ultralytics Construction-PPE
- **License**: CC BY 4.0
- **Total Valid Images**: 1000
- **Unique Perceptual Hash (dHash) Groups**: 1000
- **Skipped Corrupted Images**: 0
- **Skipped Missing Label Files**: 0

## Split Summary (Group-Aware 70 / 15 / 15)

| Split | Images | Ratio | Total Annotations |
| --- | ---: | ---: | ---: |
| train | 700 | 70.0% | 10278 |
| val | 150 | 15.0% | 2318 |
| test | 150 | 15.0% | 2267 |

## Class Balance

| Class | Total Annotations | Train | Val | Test |
| --- | ---: | ---: | ---: | ---: |
| `boots` | 2484 | 1668 | 415 | 401 |
| `Person` | 2443 | 1680 | 383 | 380 |
| `gloves` | 1929 | 1324 | 335 | 270 |
| `vest` | 1816 | 1243 | 290 | 283 |
| `helmet` | 1576 | 1078 | 252 | 246 |
| `no_gloves` | 1042 | 734 | 126 | 182 |
| `no_helmet` | 813 | 581 | 112 | 120 |
| `goggles` | 751 | 524 | 118 | 109 |
| `no_boots` | 747 | 527 | 113 | 107 |
| `no_vest` | 567 | 409 | 73 | 85 |
| `forklift` | 348 | 256 | 52 | 40 |
| `no_goggle` | 347 | 254 | 49 | 44 |

## Limitations & Notes

- Class imbalance exists across rare fine-grained classes (such as `goggles`, `no_goggles`, `gloves`, `no_gloves`) compared to `person`, `helmet`, and `vest`.
- Because the test set is ~15% of the dataset, minority classes with fewer total instances have small test support and should be interpreted alongside per-class precision/recall.
- Perceptual dHash grouping was enforced prior to splitting so near-duplicate images never cross train/val/test boundaries.