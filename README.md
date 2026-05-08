# Illumination-Robust Classical Computer Vision for Real-Time ASL Recognition: A Stage-Wise Ablation Study for Edge Deployment

**Team Particulars:**
- **Francis Mungai** (francis.mungai@coyotes.usd.edu)
- **Kwaku Amaning Oteng** (kwaku.oteng@coyotes.usd.edu)
- **William Mushambi** (william.mushambi@coyotes.usd.edu)
- **Vanessa Mukita** (vanessa.mukita@coyotes.usd.edu)
- **Samita Neupane** (samita.neupane@coyotes.usd.edu)

*Department of Computer Science, University of South Dakota*

## Project Overview

This project implements an illumination-robust classical Computer Vision pipeline for recognizing American Sign Language (ASL) fingerspelling. It evaluates five different pipeline variants (A-E) to analyze the trade-offs between preprocessing (e.g., CLAHE), segmentation techniques (e.g., Otsu thresholding), feature extraction (HOG, LBP), and dimensionality reduction (PCA) under varying lighting conditions.

## Project Structure

```
asl_pipeline/
├── config.py          # All hyperparameters — edit this first
├── dataset.py         # Data loading + illumination degradation
├── processing.py      # Preprocessing, segmentation, feature extraction, PCA
├── pipeline.py        # Five pipeline variants (A–E)
├── train.py           # SVM training with cross-validated C selection
├── evaluate.py        # Metrics, timing, confusion matrices
├── visualize.py       # All plots
├── main.py            # Runs the full ablation experiment
├── demo.py            # Live webcam demo
└── requirements.txt
```

## Setup

**1. Create a Virtual Environment**
It is recommended to use a virtual environment to manage dependencies:
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

**2. Install Dependencies**
Install all required libraries (e.g., numpy, opencv-python, scikit-learn) using:
```bash
pip install -r requirements.txt
```

**Environment Configuration & Library Versions:**
- **Python:** 3.8+ recommended
- **Libraries:** `numpy>=1.24`, `opencv-python>=4.8`, `scikit-image>=0.21`, `scikit-learn>=1.3`, `matplotlib>=3.7`, `seaborn>=0.12`, `pandas>=2.0`, `tqdm>=4.65`

**3. Download the Dataset**
Download the **Kaggle ASL Alphabet dataset**: [Link to Dataset](https://www.kaggle.com/datasets/grassknoted/asl-alphabet)

**Dataset Description:** The ASL Alphabet dataset contains 87,000 images of size 200x200 pixels. There are 29 classes, of which 26 are for the letters A-Z and 3 classes for SPACE, DELETE and NOTHING. These images are captured under various conditions. In this project, we specifically use the dataset to evaluate the robustness of our classical CV pipelines against varying illumination conditions.

Extract the downloaded dataset directly into the project root. The nested folder structure (created automatically upon extraction) should look like this:
```
kaggle_asl_dataset/
├── asl_alphabet_test/
│   └── asl_alphabet_test/
│       └── (test images)
└── asl_alphabet_train/
    └── asl_alphabet_train/
        ├── A/  (3000 images)
        ├── B/
        └── ...
```

**4. Configuration**
(Optional) Edit `config.py` to adjust file paths, the number of images per class to load, or hyperparameters (like SVM C values or HOG settings).

## Running the Experiment

The primary script for the ablation study is `main.py`. It trains the SVMs, performs evaluations, measures timing, and generates results.

> [!IMPORTANT]
> **We strongly recommend running a quick test first!** Cross-validation for SVMs can take a significant amount of time. Use the `--skip_cv` flag to verify your setup is working before running the full experiment.

```bash
# 1. Quick Test Run (Recommended First)
# Skip the cross-validation for the C parameter (defaults to C=1). Faster for debugging.
python main.py --skip_cv

# 2. Full Experiment
# Trains all 5 variants, evaluates them across conditions, and generates all plots.
python main.py

# 3. Specific Variants Only
# Run the pipeline only for selected variants (e.g., A, C, and E).
python main.py --variants A C "E (Full)"

# 4. Load Pre-trained Models
# Skip training and instead load saved models from the models/ directory for re-evaluation.
python main.py --load_models
```

## Expected Outputs and Sample Results

When the experiment script completes, it generates several artifacts in the `results/` directory that represent the pipeline's performance and trade-offs.

**Sample Results Include:**
- `summary_table.csv`           — all metrics (Accuracy, F1-score, Precision, Recall, Inference Time) across pipeline variants and illumination conditions.
- `f1_by_condition.png`         — Bar charts comparing F1-scores per variant under different lighting setups.
- `robustness_scores.png`       — illumination robustness score
- `speed_accuracy.png`          — A scatter plot demonstrating the trade-off between pipeline processing speed (FPS) and recognition accuracy.
- `timing_breakdown.png`        — per-stage timing stacked bar
- `cm_<variant>_<condition>.png` — Confusion matrices detailing class-wise prediction performance.
- `pca_variance.png`            — PCA cumulative explained variance

*Representative outputs demonstrate that Variant E (which incorporates CLAHE, Otsu, HOG+LBP, and PCA) achieves the highest robustness under degraded illumination while maintaining real-time inference speeds.*

## Generating Report Figures

To generate visualizations showing the effect of illumination and pipeline processing stages, use `generate_report_figures.py`. The figures are saved in `results/report_figures/`.

```bash
# Generate figures using 3 random sample images (default)
python generate_report_figures.py

# Use a specific number of samples
python generate_report_figures.py --n_samples 5

# Pick samples from a specific class (e.g., the letter "A")
python generate_report_figures.py --class_name A
```

## Live Demo

A real-time webcam demo using the full pipeline is available via `demo.py`. Note that you must train the models (using `main.py`) before running the demo.

```bash
# Default demo using Variant E
python demo.py --variant "E (Full)"

# Use a different variant (e.g., Variant C)
python demo.py --variant C

# Specify a different camera index if you have multiple webcams
python demo.py --variant "E (Full)" --cam 1
```

Position your hand inside the green rectangle on screen.
- Press **Q** or **Esc** to quit.
- Press **S** to save a screenshot.

## Pipeline Variants

| Variant | Preprocessing | Segmentation     | Features    | PCA |
|---------|--------------|-----------------|-------------|-----|
| A       | None         | HSV skin colour | HOG         | No  |
| B       | CLAHE        | HSV skin colour | HOG         | No  |
| C       | CLAHE        | Otsu + Closing  | HOG         | No  |
| D       | CLAHE        | Otsu + Closing  | HOG + LBP   | No  |
| E       | CLAHE        | Otsu + Closing  | HOG + LBP   | Yes |

## Key Design Decisions

- **CLAHE on LAB L-channel**: enhances local contrast without chromatic distortion
- **Otsu thresholding**: adapts threshold per frame without colour dependency
- **Morphological closing (dilation → erosion)**: repairs holes and noise in binary mask
- **HOG + LBP fusion**: HOG captures shape; LBP is invariant to monotonic illumination change
- **PCA at 95% variance**: compresses feature vector, reduces SVM inference time
- **Fixed ROI**: isolates illumination robustness as the single experimental variable
- **OVO SVM**: better than OVR for balanced 24-class problem
- **C via 5-fold CV**: prevents underfitting/overfitting the regularisation parameter
- **PCA fit on training data only**: prevents data leakage

## Reproducibility Notes

To ensure exact reproducibility of the results:
- **Random Seeds:** The project uses fixed random seeds during the train-test split and PCA fitting.
- **Cross-Validation:** The SVM regularization parameter (C) is selected via deterministic 5-fold cross-validation.
- **Data Split:** A consistent stratified 80/20 train/test split is applied across all pipeline variants to ensure fair comparisons.
- **Environment:** Please strictly adhere to the package versions listed in `requirements.txt` as changes in library versions (e.g., `scikit-learn` or `opencv-python`) may slightly alter feature extraction or classifier behavior.
