# Post-Disaster Image Assessment: IQA and ICA

A lightweight, mobile-oriented pipeline that screens post-disaster photos in two steps:

1. **IQA (Image Quality Assessment):** is the photo good enough to use?
2. **ICA (Image Context Assessment):** what does the photo show (damage, coverage, occlusion, view and so on)?

This is the 6th-semester baseline of my final year project (EE405, University of Peradeniya). Known problems and the planned fixes are listed openly below.

> **Project scope:** This is a group project. This repository contains **my part only: IQA and ICA**. The segmentation and object detection parts are done by my teammates and are not included here.

---

## 1. Image Quality Assessment (IQA)

**Idea:** Score an image with seven lightweight OpenCV features and combine them into one quality score that is cheap enough to run on a phone.

| Feature | What it measures |
|---|---|
| Blur | Loss of focus |
| Brightness | Over/under-lit image |
| Noise | Sensor/grain noise |
| Contrast | Tonal range |
| Compression | JPEG artifacts |
| Sharpness | Edge detail |
| Exposure | Clipped highlights/shadows |

**Method**
- Good and bad images were built by applying synthetic distortions at four severity levels.
- Thresholds were chosen per feature using F1 score.
- Features were combined with three weighting methods: equal, correlation-based and random-forest-based.
- Compared against MATLAB's **BRISQUE, NIQE and PIQE**, using ROC curves and the Youden index.

**Baseline results (synthetic evaluation set)**

| Method | Accuracy | AUC |
|---|---|---|
| OpenCV feature scores (best weighting) | about 0.83 | about 0.84 |
| BRISQUE / NIQE / PIQE | 0.53 to 0.71 | 0.56 to 0.75 |

The OpenCV approach was also faster than the MATLAB methods. See `docs/Image_Quality_Assessment_Evaluation_Report.pdf` for the full evaluation.

## 2. Image Context Assessment (ICA)

**Idea:** Predict 10 contextual features per image so the photos can be filtered and prioritised.

| Type | Features |
|---|---|
| Yes/No (4) | Landslide, fallen tree, structural damage, garbage |
| Graded (6) | Coverage, disaster visibility, occlusion, scene context, view side, distance |

**Method**
- Transfer learning with **MobileNetV3-Small** and **ShuffleNetV2**: frozen ImageNet backbone, retrained classifier, one model per feature.
- First dataset: 550 images. Extended dataset: 792 images with a revised 0/1/2 class labeling.
- Loss function comparison (cross-entropy, class-weighted, focal), Grad-CAM, heatmaps and per-category error analysis.

**Baseline results (550 images, random split):** average accuracy 0.69 (MobileNetV3-Small) and 0.62 (ShuffleNetV2).

---

## Known limitations (v1.0)

These are known and understood. They are the main reason for the next version.

1. **IQA learned the synthetic generation process.** The "bad" images are produced by OpenCV distortions, and the quality features are computed by OpenCV too. The system can learn that "generated means bad" instead of real image quality, so the scores overstate real-world performance and the results are not yet satisfactory.
2. **ICA uses a random train/validation/test split.** Images from the same location can land in the train, validation and test sets at once. This leaks location information and makes the reported accuracy optimistic.
3. **Class imbalance** in the multi-class ICA features is not yet corrected.

## Planned improvements

- **IQA:** Capture new good and bad images manually, because covering real disaster scenes on demand is difficult. Build a *general* IQA model on that data and test it on the disaster dataset.
- **ICA:** Compare different split strategies on the existing dataset (for example location-aware splits) and report how the results change. Then analyse multi-class imbalance correction and try to improve prediction.

---

## Repository structure

```
Post-Disaster-Management/
├── iqa/
│   ├── code/       Python and MATLAB scripts (feature extraction, synthetic generation,
│   │               weighting comparison, thresholding, BRISQUE/NIQE/PIQE)
│   ├── labels/     image label files
│   └── results/    score tables, thresholds, ROC comparison
├── ica/
│   ├── code/       training, prediction, Grad-CAM, error analysis
│   ├── labels/     context labels and train/validation/test splits
│   ├── results/    metrics, loss comparison, error analysis
│   └── figures/    heatmaps and figures
└── docs/           evaluation report, dataset definition, notes
```

## What is not in this repository

- **Images** (about 10 GB, collected by our group). Only labels and results are included.
- **Trained models** (`.pth`). They are attached to the [v1.0 release](../../releases) as a zip.
- Third-party research papers.

## Tech stack

Python (OpenCV, PyTorch, torchvision, scikit-learn, pandas, matplotlib), MATLAB (BRISQUE, NIQE, PIQE).

## Roadmap

- [x] v1.0: IQA and ICA baseline (semester 6)
- [ ] v1.1: location-aware splits and class-imbalance analysis for ICA
- [ ] v2.0: general IQA trained on newly captured images, tested on the disaster dataset

## Author

**Venshgar Sivagnanam**, Department of Electrical and Electronic Engineering, University of Peradeniya.
Final year project under supervision.
