# config.py — All hyperparameters and paths in one place.
# Change values here; nothing else needs editing.

import os

# ── Paths ──────────────────────────────────────────────────────────────────
TRAIN_DIR       = "kaggle_asl_dataset/asl_alphabet_train/asl_alphabet_train"  # training images (class sub-folders)
TEST_DIR        = "kaggle_asl_dataset/asl_alphabet_test/asl_alphabet_test"    # Kaggle test images (flat folder)
DATA_DIR        = TRAIN_DIR                                                   # backward compat alias
OUTPUT_DIR      = "results"
MODEL_DIR       = "models"

# ── Dataset ────────────────────────────────────────────────────────────────
# J and Z require motion; excluded from static recognition
EXCLUDED_CLASSES = {"J", "Z", "space", "del", "nothing"}
IMAGE_SIZE       = (128, 128)   # All images resized to this before processing
TEST_SPLIT       = 0.20
RANDOM_SEED      = 42
IMAGES_PER_CLASS = 500          # Cap per class for speed; set None to use all

# ── Illumination Degradation ────────────────────────────────────────────────
# Mild: global gamma shift
MILD_GAMMA_RANGE   = (0.3, 0.7)    # underexposed range
MILD_GAMMA_RANGE2  = (1.5, 2.5)    # overexposed range  (sampled 50/50)

# Severe: spatial gradient + Gaussian shadows
SEVERE_GRADIENT_STRENGTH = 0.6     # max intensity reduction from gradient
SEVERE_NUM_SHADOWS       = 2       # number of shadow ellipses per image
SEVERE_SHADOW_ALPHA      = 0.7     # shadow darkness (0=black, 1=no change)

# ── CLAHE Parameters ────────────────────────────────────────────────────────
CLAHE_CLIP_LIMIT  = 2.0
CLAHE_TILE_GRID   = (8, 8)

# ── HSV Skin Segmentation (Variant A / B baseline) ─────────────────────────
HSV_LOWER = (0,  30,  80)    # (H, S, V)
HSV_UPPER = (25, 150, 255)

# ── Morphological Closing ───────────────────────────────────────────────────
MORPH_KERNEL_SIZE  = (5, 5)    # elliptical structuring element

# ── HOG Parameters ──────────────────────────────────────────────────────────
HOG_ORIENTATIONS  = 9
HOG_PIXELS_CELL   = (8, 8)
HOG_CELLS_BLOCK   = (2, 2)
HOG_BLOCK_NORM    = "L2-Hys"

# ── LBP Parameters ──────────────────────────────────────────────────────────
LBP_RADIUS        = 2
LBP_N_POINTS      = 16          # P = 8 * radius is the standard rule
LBP_METHOD        = "uniform"

# ── PCA ─────────────────────────────────────────────────────────────────────
PCA_VARIANCE_THRESHOLD = 0.95   # retain 95% of explained variance

# ── SVM ─────────────────────────────────────────────────────────────────────
SVM_C_VALUES      = [0.01, 0.05, 0.1, 0.25, 0.5, 1.0]
SVM_KERNEL        = "linear"
SVM_DECISION      = "ovo"       # one-vs-one multiclass strategy
CV_FOLDS          = 5

# ── Timing ──────────────────────────────────────────────────────────────────
TIMING_WARMUP     = 100         # frames to discard before measuring
TIMING_FRAMES     = 1000        # frames to average over

# ── ROI (for live demo only) ─────────────────────────────────────────────────
ROI_TOP_LEFT      = (100, 100)
ROI_BOTTOM_RIGHT  = (350, 350)
