# generate_report_figures.py — Produces report-ready visual comparisons.
#
# Figures generated:
#   1. Illumination conditions: original vs mild vs severe degradation
#   2. Processing pipeline stages: shows each technique's effect on images
#
# Usage:
#   python generate_report_figures.py                  # uses 3 random test images
#   python generate_report_figures.py --n_samples 5    # use 5 sample images
#   python generate_report_figures.py --class_name A   # pick a specific class

import argparse
import os
import sys
import numpy as np
import cv2
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from skimage.feature import hog, local_binary_pattern

import config
import dataset as ds
import processing as proc

# Ensure Unicode output works on Windows (box-drawing chars, arrows, etc.)
if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

OUTPUT_DIR = os.path.join(config.OUTPUT_DIR, "report_figures")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ── Helpers ──────────────────────────────────────────────────────────────────

def get_sample_images(n=3, class_name=None):
    """
    Load a few training images for demonstration.
    Returns list of (class_name, rgb_image) tuples.
    """
    data_dir = config.TRAIN_DIR
    excluded = config.EXCLUDED_CLASSES
    classes = sorted([
        d for d in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, d)) and d not in excluded
    ])

    if class_name:
        classes = [c for c in classes if c == class_name]
        if not classes:
            raise ValueError(f"Class '{class_name}' not found.")

    rng = np.random.default_rng(config.RANDOM_SEED)
    samples = []

    if class_name:
        # Pick n images from the specified class
        cls_dir = os.path.join(data_dir, class_name)
        files = sorted(os.listdir(cls_dir))
        chosen = rng.choice(files, size=min(n, len(files)), replace=False)
        for fname in chosen:
            img = cv2.imread(os.path.join(cls_dir, fname))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, config.IMAGE_SIZE)
            samples.append((class_name, img))
    else:
        # Pick 1 image from n random classes
        chosen_classes = rng.choice(classes, size=min(n, len(classes)), replace=False)
        for cls in chosen_classes:
            cls_dir = os.path.join(data_dir, cls)
            files = sorted(os.listdir(cls_dir))
            fname = rng.choice(files)
            img = cv2.imread(os.path.join(cls_dir, fname))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, config.IMAGE_SIZE)
            samples.append((cls, img))

    return samples


# ── Figure 1: Illumination Conditions ────────────────────────────────────────

def figure_illumination_conditions(samples):
    """
    Grid showing Original | Mild Degradation | Severe Degradation
    for each sample image.
    """
    n = len(samples)
    fig, axes = plt.subplots(n, 3, figsize=(12, 4 * n))
    if n == 1:
        axes = axes[np.newaxis, :]

    rng_mild   = np.random.default_rng(config.RANDOM_SEED)
    rng_severe = np.random.default_rng(config.RANDOM_SEED)

    col_titles = ["Original (Controlled)", "Mild Degradation", "Severe Degradation"]

    for i, (cls, img) in enumerate(samples):
        mild   = ds.degrade_mild(img, rng_mild)
        severe = ds.degrade_severe(img, rng_severe)

        for j, (title, im) in enumerate(zip(col_titles, [img, mild, severe])):
            axes[i, j].imshow(im)
            axes[i, j].axis("off")
            if i == 0:
                axes[i, j].set_title(title, fontsize=14, fontweight="bold")
            axes[i, j].set_ylabel(f"Class: {cls}", fontsize=12,
                                   rotation=0, labelpad=60, va="center")

    # Only show y-labels on leftmost column
    for i in range(n):
        for j in range(1, 3):
            axes[i, j].set_ylabel("")

    fig.suptitle("Illumination Degradation Conditions",
                 fontsize=16, fontweight="bold", y=1.02)
    fig.tight_layout()

    path = os.path.join(OUTPUT_DIR, "illumination_conditions.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {path}")


# ── Figure 2: Processing Pipeline Stages ─────────────────────────────────────

def figure_pipeline_stages(samples):
    """
    For each sample, show the effect of each processing technique:
      Original → Grayscale → CLAHE → HSV Mask → Otsu Mask →
      Morphological Closing → Masked Image → HOG Visualisation → LBP Map
    """
    stages = [
        "Original",
        "Grayscale",
        "CLAHE Enhanced",
        "HSV Skin Mask",
        "Otsu Mask",
        "Otsu + Closing",
        "Masked (Otsu)",
        "HOG Features",
        "LBP Map",
    ]

    n = len(samples)
    n_stages = len(stages)
    fig, axes = plt.subplots(n, n_stages, figsize=(2.5 * n_stages, 3 * n))
    if n == 1:
        axes = axes[np.newaxis, :]

    for i, (cls, img) in enumerate(samples):
        # Compute all intermediate representations
        gray_raw   = proc.to_grayscale(img)
        gray_clahe = proc.apply_clahe(img)
        mask_hsv   = proc.segment_hsv(img)
        mask_otsu_raw = cv2.threshold(
            gray_clahe, 0, 255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )[1]
        mask_otsu  = proc.segment_otsu(gray_clahe)
        masked     = proc.apply_mask(gray_clahe, mask_otsu)

        # HOG visualisation
        _, hog_img = hog(
            masked,
            orientations=config.HOG_ORIENTATIONS,
            pixels_per_cell=config.HOG_PIXELS_CELL,
            cells_per_block=config.HOG_CELLS_BLOCK,
            block_norm=config.HOG_BLOCK_NORM,
            visualize=True,
            feature_vector=True,
        )

        # LBP map
        lbp_map = local_binary_pattern(
            masked,
            P=config.LBP_N_POINTS,
            R=config.LBP_RADIUS,
            method=config.LBP_METHOD,
        )

        stage_images = [
            (img,            "color"),
            (gray_raw,       "gray"),
            (gray_clahe,     "gray"),
            (mask_hsv,       "mask"),
            (mask_otsu_raw,  "mask"),
            (mask_otsu,      "mask"),
            (masked,         "gray"),
            (hog_img,        "hog"),
            (lbp_map,        "lbp"),
        ]

        for j, ((im, kind), title) in enumerate(zip(stage_images, stages)):
            ax = axes[i, j]
            if kind == "color":
                ax.imshow(im)
            elif kind == "gray":
                ax.imshow(im, cmap="gray")
            elif kind == "mask":
                ax.imshow(im, cmap="gray", vmin=0, vmax=255)
            elif kind == "hog":
                ax.imshow(hog_img, cmap="hot")
            elif kind == "lbp":
                ax.imshow(im, cmap="viridis")
            ax.axis("off")
            if i == 0:
                ax.set_title(title, fontsize=10, fontweight="bold")

        # Row label
        axes[i, 0].set_ylabel(f"{cls}", fontsize=12,
                               rotation=0, labelpad=30, va="center")

    fig.suptitle("Processing Pipeline — Per-Stage Effect on Images",
                 fontsize=16, fontweight="bold", y=1.02)
    fig.tight_layout()

    path = os.path.join(OUTPUT_DIR, "pipeline_stages.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {path}")


# ── Figure 3: Degradation × Processing ───────────────────────────────────────

def figure_degradation_with_processing(samples):
    """
    For one sample image, show how each lighting condition looks
    after key processing stages (CLAHE, Otsu, Masked).
    Rows: controlled / mild / severe
    Cols: Original → CLAHE → Otsu Mask → Masked → HOG
    """
    cls, img = samples[0]
    rng = np.random.default_rng(config.RANDOM_SEED)
    mild   = ds.degrade_mild(img, rng)
    rng = np.random.default_rng(config.RANDOM_SEED)
    severe = ds.degrade_severe(img, rng)

    conditions = [
        ("Controlled", img),
        ("Mild",       mild),
        ("Severe",     severe),
    ]
    stage_names = ["Original", "CLAHE", "Otsu + Closing", "Masked", "HOG"]

    fig, axes = plt.subplots(3, 5, figsize=(14, 8))

    for i, (cond_name, cond_img) in enumerate(conditions):
        gray_clahe = proc.apply_clahe(cond_img)
        mask_otsu  = proc.segment_otsu(gray_clahe)
        masked     = proc.apply_mask(gray_clahe, mask_otsu)
        _, hog_img = hog(
            masked,
            orientations=config.HOG_ORIENTATIONS,
            pixels_per_cell=config.HOG_PIXELS_CELL,
            cells_per_block=config.HOG_CELLS_BLOCK,
            block_norm=config.HOG_BLOCK_NORM,
            visualize=True,
            feature_vector=True,
        )

        images = [
            (cond_img,   "color"),
            (gray_clahe, "gray"),
            (mask_otsu,  "mask"),
            (masked,     "gray"),
            (hog_img,    "hog"),
        ]

        for j, ((im, kind), sname) in enumerate(zip(images, stage_names)):
            ax = axes[i, j]
            if kind == "color":
                ax.imshow(im)
            elif kind == "gray":
                ax.imshow(im, cmap="gray")
            elif kind == "mask":
                ax.imshow(im, cmap="gray", vmin=0, vmax=255)
            elif kind == "hog":
                ax.imshow(im, cmap="hot")
            ax.axis("off")
            if i == 0:
                ax.set_title(sname, fontsize=12, fontweight="bold")

        axes[i, 0].set_ylabel(cond_name, fontsize=12, fontweight="bold",
                               rotation=0, labelpad=55, va="center")

    fig.suptitle(f"Processing Pipeline Under Different Lighting — Class '{cls}'",
                 fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()

    path = os.path.join(OUTPUT_DIR, "degradation_with_processing.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {path}")


# ── Figure 4: Individual Technique Before/After ─────────────────────────────

def figure_individual_techniques(samples):
    """
    Generates separate PNG files showing the before/after effect
    of each individual processing technique.
    """
    cls, img = samples[0]

    # --- Grayscale ---
    gray = proc.to_grayscale(img)
    _save_pair(img, gray, "Original (RGB)", "Grayscale",
               f"Grayscale Conversion — Class '{cls}'",
               "technique_grayscale.png", right_cmap="gray")

    # --- CLAHE ---
    gray_clahe = proc.apply_clahe(img)
    _save_pair(gray, gray_clahe, "Standard Grayscale", "CLAHE Enhanced",
               f"CLAHE Contrast Enhancement — Class '{cls}'",
               "technique_clahe.png", left_cmap="gray", right_cmap="gray")

    # --- HSV Skin Mask ---
    mask_hsv = proc.segment_hsv(img)
    _save_pair(img, mask_hsv, "Original (RGB)", "HSV Skin Mask",
               f"HSV Skin-Color Segmentation — Class '{cls}'",
               "technique_hsv_mask.png", right_cmap="gray")

    # --- Otsu Threshold vs Otsu + Closing ---
    mask_otsu_raw = cv2.threshold(
        gray_clahe, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )[1]
    mask_otsu_closed = proc.segment_otsu(gray_clahe)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    axes[0].imshow(gray_clahe, cmap="gray"); axes[0].set_title("CLAHE Input", fontsize=12, fontweight="bold")
    axes[1].imshow(mask_otsu_raw, cmap="gray", vmin=0, vmax=255); axes[1].set_title("Otsu Threshold", fontsize=12, fontweight="bold")
    axes[2].imshow(mask_otsu_closed, cmap="gray", vmin=0, vmax=255); axes[2].set_title("Otsu + Morph. Closing", fontsize=12, fontweight="bold")
    for ax in axes: ax.axis("off")
    fig.suptitle(f"Otsu Segmentation & Morphological Closing — Class '{cls}'",
                 fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    path = os.path.join(OUTPUT_DIR, "technique_otsu_closing.png")
    fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)
    print(f"  Saved → {path}")

    # --- Masked Image ---
    masked = proc.apply_mask(gray_clahe, mask_otsu_closed)
    _save_pair(gray_clahe, masked, "CLAHE Grayscale", "Masked (Otsu+Closing)",
               f"Foreground Masking — Class '{cls}'",
               "technique_masked.png", left_cmap="gray", right_cmap="gray")

    # --- HOG visualisation ---
    _, hog_img = hog(
        masked, orientations=config.HOG_ORIENTATIONS,
        pixels_per_cell=config.HOG_PIXELS_CELL,
        cells_per_block=config.HOG_CELLS_BLOCK,
        block_norm=config.HOG_BLOCK_NORM,
        visualize=True, feature_vector=True,
    )
    _save_pair(masked, hog_img, "Masked Image", "HOG Feature Map",
               f"HOG Feature Extraction — Class '{cls}'",
               "technique_hog.png", left_cmap="gray", right_cmap="hot")

    # --- LBP map ---
    lbp_map = local_binary_pattern(
        masked, P=config.LBP_N_POINTS,
        R=config.LBP_RADIUS, method=config.LBP_METHOD,
    )
    _save_pair(masked, lbp_map, "Masked Image", "LBP Texture Map",
               f"LBP Feature Extraction — Class '{cls}'",
               "technique_lbp.png", left_cmap="gray", right_cmap="viridis")


def _save_pair(left, right, left_title, right_title, suptitle, filename,
               left_cmap=None, right_cmap=None):
    """Helper: saves a side-by-side comparison figure."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))
    ax1.imshow(left, cmap=left_cmap); ax1.set_title(left_title, fontsize=12, fontweight="bold"); ax1.axis("off")
    ax2.imshow(right, cmap=right_cmap); ax2.set_title(right_title, fontsize=12, fontweight="bold"); ax2.axis("off")
    fig.suptitle(suptitle, fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)
    print(f"  Saved → {path}")


# ── Figure 5: Degradation vs Original Side-by-Side ──────────────────────────

def figure_degradation_comparison(samples):
    """
    For multiple sample images, shows Original vs Mild and Original vs Severe
    as separate, clean figures for the report.
    """
    rng_m = np.random.default_rng(config.RANDOM_SEED)
    rng_s = np.random.default_rng(config.RANDOM_SEED)

    n = len(samples)

    for tag, degrade_fn, rng in [("mild", ds.degrade_mild, rng_m),
                                  ("severe", ds.degrade_severe, rng_s)]:
        fig, axes = plt.subplots(n, 2, figsize=(8, 3.5 * n))
        if n == 1:
            axes = axes[np.newaxis, :]

        for i, (cls, img) in enumerate(samples):
            degraded = degrade_fn(img, rng)
            axes[i, 0].imshow(img);      axes[i, 0].axis("off")
            axes[i, 1].imshow(degraded); axes[i, 1].axis("off")
            axes[i, 0].set_ylabel(f"{cls}", fontsize=12,
                                   rotation=0, labelpad=30, va="center")
            if i == 0:
                axes[i, 0].set_title("Original", fontsize=13, fontweight="bold")
                axes[i, 1].set_title(f"{tag.capitalize()} Degradation",
                                      fontsize=13, fontweight="bold")

        fig.suptitle(f"Original vs {tag.capitalize()} Illumination Degradation",
                     fontsize=15, fontweight="bold", y=1.02)
        fig.tight_layout()
        path = os.path.join(OUTPUT_DIR, f"degradation_{tag}_vs_original.png")
        fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)
        print(f"  Saved → {path}")


# ── Figure 6: Per-Variant Pipeline Walkthrough ──────────────────────────────

def figure_variant_pipelines(samples):
    """
    One figure per variant showing the complete processing chain
    for a sample image through that specific variant's pipeline.
    """
    cls, img = samples[0]

    variant_specs = [
        ("A", "Raw → HSV Seg → HOG → SVM", [
            ("Original",   img, None),
            ("Grayscale",  proc.to_grayscale(img), "gray"),
            ("HSV Mask",   proc.segment_hsv(img), "gray"),
            ("Masked",     proc.apply_mask(proc.to_grayscale(img),
                                            proc.segment_hsv(img)), "gray"),
            ("HOG", hog(proc.apply_mask(proc.to_grayscale(img),
                                         proc.segment_hsv(img)),
                        orientations=config.HOG_ORIENTATIONS,
                        pixels_per_cell=config.HOG_PIXELS_CELL,
                        cells_per_block=config.HOG_CELLS_BLOCK,
                        block_norm=config.HOG_BLOCK_NORM,
                        visualize=True, feature_vector=True)[1], "hot"),
        ]),
    ]

    # Build B-E specs using helper
    clahe = proc.apply_clahe(img)
    mask_hsv = proc.segment_hsv(img)
    masked_b = proc.apply_mask(clahe, mask_hsv)
    mask_otsu = proc.segment_otsu(clahe)
    masked_c = proc.apply_mask(clahe, mask_otsu)

    _, hog_b = hog(masked_b, orientations=config.HOG_ORIENTATIONS,
                   pixels_per_cell=config.HOG_PIXELS_CELL,
                   cells_per_block=config.HOG_CELLS_BLOCK,
                   block_norm=config.HOG_BLOCK_NORM,
                   visualize=True, feature_vector=True)
    _, hog_c = hog(masked_c, orientations=config.HOG_ORIENTATIONS,
                   pixels_per_cell=config.HOG_PIXELS_CELL,
                   cells_per_block=config.HOG_CELLS_BLOCK,
                   block_norm=config.HOG_BLOCK_NORM,
                   visualize=True, feature_vector=True)
    lbp_map = local_binary_pattern(masked_c, P=config.LBP_N_POINTS,
                                    R=config.LBP_RADIUS, method=config.LBP_METHOD)

    variant_specs += [
        ("B", "CLAHE → HSV Seg → HOG → SVM", [
            ("Original", img, None), ("CLAHE", clahe, "gray"),
            ("HSV Mask", mask_hsv, "gray"), ("Masked", masked_b, "gray"),
            ("HOG", hog_b, "hot"),
        ]),
        ("C", "CLAHE → Otsu+Closing → HOG → SVM", [
            ("Original", img, None), ("CLAHE", clahe, "gray"),
            ("Otsu+Closing", mask_otsu, "gray"), ("Masked", masked_c, "gray"),
            ("HOG", hog_c, "hot"),
        ]),
        ("D", "CLAHE → Otsu+Closing → HOG+LBP → SVM", [
            ("Original", img, None), ("CLAHE", clahe, "gray"),
            ("Otsu+Closing", mask_otsu, "gray"), ("Masked", masked_c, "gray"),
            ("HOG", hog_c, "hot"), ("LBP", lbp_map, "viridis"),
        ]),
        ("E", "CLAHE → Otsu+Closing → HOG+LBP → PCA → SVM", [
            ("Original", img, None), ("CLAHE", clahe, "gray"),
            ("Otsu+Closing", mask_otsu, "gray"), ("Masked", masked_c, "gray"),
            ("HOG", hog_c, "hot"), ("LBP", lbp_map, "viridis"),
        ]),
    ]

    for vname, desc, stage_list in variant_specs:
        n_cols = len(stage_list)
        fig, axes = plt.subplots(1, n_cols, figsize=(3 * n_cols, 3.5))
        if n_cols == 1:
            axes = [axes]
        for j, (sname, im, cmap) in enumerate(stage_list):
            axes[j].imshow(im, cmap=cmap)
            axes[j].set_title(sname, fontsize=11, fontweight="bold")
            axes[j].axis("off")
        fig.suptitle(f"Variant {vname}: {desc} — Class '{cls}'",
                     fontsize=13, fontweight="bold", y=1.04)
        fig.tight_layout()
        path = os.path.join(OUTPUT_DIR, f"variant_{vname}_pipeline.png")
        fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)
        print(f"  Saved → {path}")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Generate report figures for the ASL pipeline."
    )
    parser.add_argument("--n_samples", type=int, default=3,
                        help="Number of sample images to use (default: 3)")
    parser.add_argument("--class_name", type=str, default=None,
                        help="Specific class to pick images from (e.g. 'A')")
    args = parser.parse_args()

    print("=" * 60)
    print("Generating report figures")
    print("=" * 60)

    samples = get_sample_images(n=args.n_samples, class_name=args.class_name)
    print(f"  Using {len(samples)} sample images: "
          f"{[s[0] for s in samples]}")

    print("\n── Figure 1: Illumination Conditions ──")
    figure_illumination_conditions(samples)

    print("\n── Figure 2: Pipeline Stages ──")
    figure_pipeline_stages(samples)

    print("\n── Figure 3: Degradation × Processing ──")
    figure_degradation_with_processing(samples)

    print("\n── Figure 4: Individual Technique Effects ──")
    figure_individual_techniques(samples)

    print("\n── Figure 5: Degradation vs Original ──")
    figure_degradation_comparison(samples)

    print("\n── Figure 6: Per-Variant Pipeline Walkthroughs ──")
    figure_variant_pipelines(samples)

    print(f"\nAll figures saved to: {os.path.abspath(OUTPUT_DIR)}")


if __name__ == "__main__":
    main()

