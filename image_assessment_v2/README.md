\# Image Assessment v2 — Quality (IQA) and Context (ICA)



Part of \*Post Disaster Damage Assessment with Machine Learning and Semantic Communications\* (EE405, Group 28, University of Peradeniya).



This module decides whether a disaster photo taken on a phone is good enough to use, from two views:

\- \*\*Human view:\*\* will a person see the damage clearly?

\- \*\*Machine view:\*\* will the context and segmentation models still give the right answer?



If both say no, the app asks the user to retake the photo and says why (for example, blur or darkness).



\## Why v2

The v1.0 method used fixed quality levels and thresholds that were set on the same images used for testing. Its context classifier used a random train/test split, and 118 of 119 test photos came from the same scenes as training photos. v2 replaces these with continuous quality scores, labels that do not come from the generation settings, and site-based 5-fold cross-validation.



\## Data

\- 792 photos of disaster sites taken with 4 phones (Galaxy S24 Ultra, Galaxy S25 Ultra, Redmi, POCO F1).

\- Photos are grouped into 82 site groups and split into 5 folds, so photos of the same place are never in both training and testing.

\- 11,880 synthetic images: each photo × 3 distortion types × 5 levels, from 9 types (noise, defocus blur, motion blur, brightness, darkness, contrast, JPEG, pixelation).

\- Public datasets for comparison: LIVE Challenge, KADID-10k, CrisisMMD, two Roboflow disaster sets (not included here; see their own licences).



\## Scripts

| Script | What it does | Output |

|---|---|---|

| `generate\_distortions.py` | Creates the synthetic images with fixed seeds | `synthetic/`, `synthetic\_log.csv` |

| `compute\_fr\_scores.py` | Compares each distorted image with its original using SSIM and LPIPS | `fr\_scores.csv` |

| `make\_livec\_index.py` | Index of LIVE Challenge images and scores | `livec\_index.csv` |

| `make\_public\_indexes.py` | Indexes for KADID-10k, CrisisMMD and the Roboflow sets | `\*\_index.csv` |



\## Setup

Python 3.12:

&#x20;   python -m venv .venv

&#x20;   .venv\\Scripts\\python.exe -m pip install -r requirements.txt



\## Status

\- \[x] Site-based folds

\- \[x] Synthetic distortions

\- \[x] Public dataset indexes

\- \[x] SSIM / LPIPS labels

\- \[ ] ICA retrained on site-based folds

\- \[ ] Machine-view labels

\- \[ ] Quality models, baselines and cross-dataset tests

\- \[ ] Mobile testing



\## Author

Venshgar S. — image assessment (IQA and ICA)

