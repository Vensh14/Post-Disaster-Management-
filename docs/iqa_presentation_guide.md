# Presenting the Image Quality Assessment (IQA) Study

This covers how to structure and present the synthetic-image quality
experiment: generating images with controlled distortions (blur,
brightness, contrast, compression, etc.), scoring them with OpenCV-based
feature metrics, classifying good/bad quality, and validating that against
three established no-reference IQA methods (BRISQUE, NIQE, PIQE).

---

## 1. Suggested Slide-by-Slide Structure

### Slide 1 — Title / Motivation
- One line: *"Why does image quality matter here?"* — e.g. poor-quality
  field images (blurry, over/under-exposed, compressed) directly hurt the
  downstream contextual classification (MobileNetV3/ShuffleNetV2) accuracy.
- Frame this as a **pre-filtering step**: bad images should be flagged or
  rejected before they ever reach the classifier.

### Slide 2 — Synthetic Dataset Generation
- Show a **grid of one base image degraded at multiple levels** for each
  distortion type: e.g. one row for blur (none → mild → strong), one row
  for brightness (dark → normal → overexposed), one for contrast, one for
  JPEG compression artifacts.
- Include the actual parameter used per level (e.g. Gaussian blur kernel
  size, JPEG quality factor, brightness delta) in a small table under each
  row — this shows rigor and reproducibility.
- One sentence stating how many images/levels were generated in total.

### Slide 3 — OpenCV-Based Feature Scoring
- List the specific OpenCV metric used per distortion type, e.g.:
  - Blur → variance of Laplacian (focus measure)
  - Brightness → mean pixel intensity
  - Contrast → standard deviation of pixel intensities
  - Compression → block artifact / edge-strength based measure
- Show the **formula or one-line description** for each, and the
  threshold used to call an image "good" vs "poor" quality.
- A simple flow diagram works well here: *Image → per-feature OpenCV score
  → threshold rule → Good / Poor label.*

### Slide 4 — Reference IQA Methods (BRISQUE / NIQE / PIQE)
- Brief description of each (see Section 2 below) — this is where you
  show you understand *why* these are the accepted benchmarks, not just
  that you ran them.
- One key point: these are **no-reference (blind)** methods — they score
  quality without needing the pristine/original image, which matches your
  real-world use case (a phone photo has no "clean" reference to compare
  against).

### Slide 5 — Score Comparison: OpenCV vs BRISQUE/NIQE/PIQE
- The centerpiece slide. Options, in order of visual impact:
  - **Line/scatter plot**: x-axis = distortion level (e.g. blur strength
    0→5), y-axis = quality score, one line per method (your OpenCV
    composite score, BRISQUE, NIQE, PIQE) — normalize scores to 0–1 or
    rank them so trends are visually comparable even though the raw scales
    differ (BRISQUE/NIQE/PIQE: lower = better; make sure this is stated
    clearly, and consider inverting one so all lines trend the same
    direction).
  - **Correlation table**: Pearson/Spearman correlation coefficient
    between your OpenCV score and each of BRISQUE/NIQE/PIQE, per
    distortion type. High correlation = your lightweight OpenCV method
    tracks the established benchmarks well.
- Call out the headline number: *"Our OpenCV-based score correlates with
  BRISQUE at r = 0.XX across all distortion types."*

### Slide 6 — Good/Poor Classification Agreement
- A confusion-style table: how often did your OpenCV-based good/poor
  label agree with a threshold-based label derived from BRISQUE/NIQE/PIQE?
- Report **agreement percentage** (or Cohen's kappa if you want a more
  rigorous metric) — this directly answers "does your fast method make the
  same accept/reject decision as the slow, established ones?"

### Slide 7 — Why OpenCV-Based Scoring Is Practical Here
- Speed comparison: OpenCV feature calculations are typically
  millisecond-scale; BRISQUE/NIQE/PIQE involve trained models or more
  complex statistical fitting and are slower — relevant if this needs to
  run on a mobile device in real time.
- No need for a pretrained SVR model (BRISQUE) or NSS model (NIQE) — fewer
  dependencies for on-device deployment.

### Slide 8 — Conclusion
- One-sentence summary: *"OpenCV-based per-feature scoring is a fast,
  interpretable, and reasonably accurate proxy for established
  no-reference IQA methods, suitable as a lightweight pre-filter before
  contextual classification."*
- State the main limitation honestly, e.g. it may not generalize to
  distortion types not explicitly modeled (only tested blur, brightness,
  contrast, compression).

---

## 2. Method Descriptions

### BRISQUE (Blind/Referenceless Image Spatial Quality Evaluator)
- **What it is:** A no-reference IQA model that operates in the spatial
  (pixel) domain. It fits a generalized Gaussian distribution to the
  statistics of locally normalized luminance values (Mean Subtracted
  Contrast Normalized, MSCN coefficients) and their pairwise products in
  four orientations.
- **How it works:** Extracts a feature vector from these fitted
  distribution parameters, then feeds it into a pretrained Support Vector
  Regression (SVR) model trained on human-rated distorted images to
  predict a quality score (typically 0–100, lower = better quality).
- **Advantages:**
  - No reference/clean image needed.
  - Fast relative to transform-domain methods (no wavelet/DCT transform
    required).
  - Well validated against human perceptual scores on standard datasets
    (LIVE IQA database).
- **Limitations:** Requires a pretrained model trained on specific
  distortion types; may not generalize well to distortions very different
  from its training data (e.g. synthetic/AI-generated artifacts).

### NIQE (Natural Image Quality Evaluator)
- **What it is:** A no-reference, "completely blind" IQA model — unlike
  BRISQUE, it requires **no training on human opinion scores at all**.
- **How it works:** Builds a multivariate Gaussian model of natural scene
  statistics (NSS) features from a corpus of pristine, high-quality
  natural images. A test image is scored by measuring the statistical
  distance (typically via a variant of the Mahalanobis distance) between
  its NSS features and the "natural" model — larger distance = lower
  quality.
- **Advantages:**
  - Does not need human-labelled distorted training images, only clean
    reference images to build the natural-scene model — easier to adapt to
    a new domain.
  - Distortion-agnostic to a degree, since it measures deviation from
    "naturalness" generally rather than being trained on specific
    distortion types.
- **Limitations:** Generally correlates with human perception slightly
  less strongly than BRISQUE on standard benchmarks; sensitive to the
  choice of the pristine-image corpus used to build its natural model.

### PIQE (Perception based Image Quality Evaluator)
- **What it is:** A no-reference, opinion-unaware (no training data
  needed) IQA method that works block-wise on the image.
- **How it works:** Divides the image into small blocks, classifies each
  block as low-activity, high-activity, or ("noisy"), computes local
  distortion measures on the active blocks, and aggregates them into an
  overall quality score (0–100, lower = better) plus a spatial map showing
  *where* in the image quality is poor.
- **Advantages:**
  - No training/model fitting required at all — simplest to deploy of the
    three.
  - Produces a per-block distortion map, useful if you want to show
    *where* in an image quality degrades (e.g. a blurred corner vs a
    well-focused center).
- **Limitations:** Block-based approach can be less accurate on smoothly
  varying global distortions (like uniform brightness shifts) compared to
  local texture-based distortions like blur or blockiness.

### Quick Comparison Table

| Method | Needs Human-Rated Training Data? | Needs Reference Image? | Speed | Output |
|---|---|---|---|---|
| BRISQUE | Yes (SVR trained on human scores) | No | Fast | Single score |
| NIQE | No (only pristine images to build NSS model) | No | Fast | Single score |
| PIQE | No | No | Fast, block-wise | Score + spatial distortion map |
| Your OpenCV method | No | No | Fastest (simple statistics) | Per-feature scores + good/poor label |

---

## 3. General Presentation Tips

- **Lead with images, not numbers.** A visual grid of the same photo at
  increasing blur/brightness levels communicates the problem instantly;
  save the correlation numbers for the slide right after.
- **Use consistent color coding** across all charts: e.g. always use the
  same color for "OpenCV score", another for "BRISQUE", etc., so the
  audience doesn't have to re-learn the legend on every slide.
- **State the score direction explicitly** every time you show
  BRISQUE/NIQE/PIQE numbers — lower is better for all three, which is
  counter-intuitive and worth calling out verbally.
- **One key number per slide.** Don't let a single slide try to prove
  three points; each slide should have one clear takeaway you can say out
  loud in one sentence.
- **Have 2–3 example images ready to click through live** if asked "can
  you show me an example" — judges/examiners often want to see a specific
  case, not just aggregate statistics.
- **End with the practical implication**, not just the numbers: what does
  this quality-check step let the overall system do that it couldn't do
  before (e.g. auto-reject blurry field photos before they reach the
  MobileNetV3/ShuffleNetV2 classifiers)?
