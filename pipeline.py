# pipeline.py — Defines the five pipeline variants as callable objects.
#
# Each variant is a PipelineVariant instance with:
#   .name        — short label for tables / plots
#   .description — one-line description
#   .extract(image_rgb) → 1-D numpy feature vector
#
# The PCA component (Variant E) is handled separately because it must be
# fit on training data; it is attached after training via .attach_pca().

import numpy as np
import processing as proc


class PipelineVariant:
    """
    Encapsulates one full pipeline variant (Stages 1–3).
    Calling .extract(image_rgb) on a single image returns a feature vector.
    Calling .batch_extract(images) on an array returns a feature matrix.
    """

    def __init__(self, name, description, extract_fn):
        self.name        = name
        self.description = description
        self._extract_fn = extract_fn
        self._pca        = None   # only attached to Variant E

    def extract(self, image_rgb):
        """
        Process one RGB image through this variant's pipeline.
        Returns a 1-D float64 numpy feature vector.
        """
        return self._extract_fn(image_rgb)

    def batch_extract(self, images, verbose=True):
        """
        Process an array of RGB images.
        Returns a 2-D float64 numpy array of shape (N, feature_dim).
        """
        from tqdm import tqdm
        iterator = tqdm(images, desc=f"  [{self.name}] extracting",
                        disable=not verbose)
        return np.array([self._extract_fn(img) for img in iterator],
                        dtype=np.float64)

    def attach_pca(self, pca_reducer):
        """Attach a fitted PCAReducer (used only by Variant E)."""
        self._pca = pca_reducer

    def apply_pca(self, X):
        """Apply PCA if attached, otherwise return X unchanged."""
        if self._pca is not None:
            return self._pca.transform(X)
        return X

    def __repr__(self):
        return f"PipelineVariant({self.name!r})"


# ── Helper: mask an image and return the cleaned grayscale crop ────────────

def _masked_gray_hsv(image_rgb):
    """Raw frame → grayscale → HSV mask → masked gray."""
    gray = proc.to_grayscale(image_rgb)
    mask = proc.segment_hsv(image_rgb)       # HSV still uses the colour image
    return proc.apply_mask(gray, mask)


def _masked_gray_otsu(image_rgb):
    """CLAHE gray → Otsu+Morphology mask → masked gray."""
    gray = proc.apply_clahe(image_rgb)
    mask = proc.segment_otsu(gray)
    return proc.apply_mask(gray, mask)


# ── Variant A — Baseline (replicates the most common prior-work pipeline) ──

def _extract_A(image_rgb):
    masked = _masked_gray_hsv(image_rgb)
    return proc.extract_hog(masked)

VARIANT_A = PipelineVariant(
    name        = "A",
    description = "Raw → HSV Segmentation → HOG → SVM",
    extract_fn  = _extract_A
)


# ── Variant B — Add CLAHE preprocessing ────────────────────────────────────

def _extract_B(image_rgb):
    # CLAHE applied, but segmentation still uses skin colour
    clahe_gray = proc.apply_clahe(image_rgb)
    mask       = proc.segment_hsv(image_rgb)   # HSV on original colour image
    masked     = proc.apply_mask(clahe_gray, mask)
    return proc.extract_hog(masked)

VARIANT_B = PipelineVariant(
    name        = "B",
    description = "CLAHE → HSV Segmentation → HOG → SVM",
    extract_fn  = _extract_B
)


# ── Variant C — Replace HSV with Otsu + Morphological Closing ──────────────

def _extract_C(image_rgb):
    masked = _masked_gray_otsu(image_rgb)
    return proc.extract_hog(masked)

VARIANT_C = PipelineVariant(
    name        = "C",
    description = "CLAHE → Otsu+Closing → HOG → SVM",
    extract_fn  = _extract_C
)


# ── Variant D — Add LBP to feature vector (no PCA) ─────────────────────────

def _extract_D(image_rgb):
    masked = _masked_gray_otsu(image_rgb)
    return proc.extract_features(masked)   # HOG + LBP concatenated

VARIANT_D = PipelineVariant(
    name        = "D",
    description = "CLAHE → Otsu+Closing → HOG+LBP → SVM",
    extract_fn  = _extract_D
)


# ── Variant E — Full proposed pipeline: add PCA ─────────────────────────────
# PCA is applied post-extraction via variant.apply_pca(X).
# The PCAReducer is fitted on training features and attached via
# variant.attach_pca(pca_reducer) inside train.py — never on test features.

def _extract_E(image_rgb):
    """Same raw extraction as D; PCA is applied externally after batching."""
    masked = _masked_gray_otsu(image_rgb)
    return proc.extract_features(masked)

VARIANT_E = PipelineVariant(
    name        = "E (Full)",
    description = "CLAHE → Otsu+Closing → HOG+LBP → PCA → SVM",
    extract_fn  = _extract_E
)


# ── Convenience list of all variants in ablation order ─────────────────────
ALL_VARIANTS = [VARIANT_A, VARIANT_B, VARIANT_C, VARIANT_D, VARIANT_E]
