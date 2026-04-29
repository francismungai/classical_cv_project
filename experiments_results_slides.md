---
marp: true
theme: default
paginate: true
size: 16:9
header: 'Classical CV Project'
footer: 'Experiments & Results'
style: |
  section {
    font-size: 30px;
  }
  h1 {
    color: #2c3e50;
  }
  img {
    background-color: transparent;
  }
---

# Experiments and Results
## Classical Computer Vision for ASL Recognition

---

# Experimental Setup

- **Dataset**: Kaggle ASL Alphabet Dataset
- **Classes**: 24 Static Letters (Excluding J, Z, Space, Del, Nothing)
- **Train/Test Split**: 20% Stratified Split
- **Images Per Class**: Cap set at 500 images per class for balanced computational speed during evaluation.

---

# Visualizing Pipeline Stages

Visual effect of each processing step applied to an input image.

---

![height:550px center](results/report_figures/pipeline_stages.png)

---

# Illumination Degradation Conditions

We dynamically applied synthetic illumination degradation to evaluate robustness:

1. **Controlled (Baseline)**: Unmodified test images.
2. **Mild**: Global gamma shifts (over/underexposure).
3. **Severe**: Spatially uneven lighting, directional gradients, and Gaussian shadows.

---

![height:550px center](results/report_figures/illumination_conditions.png)

---

# Overall Pipeline Performance (F1 Score)

Comparison of macro F1-Scores across the five pipeline variants and lighting conditions.

![height:380px center](results/f1_by_condition.png)

---

# The Speed vs. Accuracy Trade-off

Inference speed (FPS) compared to Baseline Accuracy across pipeline variants.

![height:380px center](results/speed_accuracy.png)

---

# PCA Dimensionality Reduction

Variance retained vs. Number of Principal Components in Variant E.

![height:380px center](results/pca_variance.png)

---

# Feature Engineering: Impact of LBP

Performance comparison between Model C (HOG Only) and Model D (HOG + LBP) on the most difficult letters:

| Letter | Model C (HOG Only) | Model D (HOG + LBP) | Impact of LBP |
| :--- | :---: | :---: | :---: |
| **A** | 85.0% | 61.0% | 📉 -24.0% |
| **R** | 84.0% | 62.0% | 📉 -22.0% |
| **V** | 70.0% | 61.0% | 📉 -9.0% |

---

# Hardest vs. Easiest Letters

Classification accuracy extremes based on the Model E (Controlled) confusion matrix:

**Hardest Letters to Classify:**
- **V**: 50.0% accuracy (Primarily confused with U, W, R)
- **R**: 54.0% accuracy (Primarily confused with U, K, S)
- **A**: 46.0% accuracy (Primarily confused with B, E, D)

**Easiest Letters to Classify:**
- **C**: 95.0% accuracy
- **P**: 91.0% accuracy
- **L**: 90.0% accuracy

---

# Environmental Robustness

Robustness score measuring how well each variant retains its baseline performance under severe illumination degradation.

![height:380px center](results/robustness_scores.png)
