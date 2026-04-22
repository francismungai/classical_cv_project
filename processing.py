# preprocessing.py — Stage 1: CLAHE illumination normalization.
# segmentation.py  — Stage 2: HSV skin segmentation vs Otsu + Morphology.
# features.py      — Stage 3: HOG, LBP, fusion, PCA.
#
# All three modules are combined in this single file for easy importing.

import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize
import config


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 1 — PREPROCESSING
# ══════════════════════════════════════════════════════════════════════════════

def apply_clahe(image_rgb):
    """
    Converts RGB → LAB, applies CLAHE to the L channel only,
    converts back to RGB, then returns a grayscale image.

    Working in LAB ensures luminance enhancement without chromatic distortion.
    The final grayscale conversion feeds all downstream stages.

    Args:
        image_rgb: (H, W, 3) uint8 RGB image.
    Returns:
        gray: (H, W) uint8 grayscale image with enhanced local contrast.
    """
    lab   = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(
        clipLimit=config.CLAHE_CLIP_LIMIT,
        tileGridSize=config.CLAHE_TILE_GRID
    )
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    rgb_enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    gray         = cv2.cvtColor(rgb_enhanced, cv2.COLOR_RGB2GRAY)
    return gray


def to_grayscale(image_rgb):
    """Direct RGB → grayscale without CLAHE (used in Variant A baseline)."""
    return cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 2 — SEGMENTATION
# ══════════════════════════════════════════════════════════════════════════════

def segment_hsv(image_rgb):
    """
    Skin-color segmentation in HSV color space.
    Used in Variants A and B (the baseline segmentation approach).

    Returns a binary mask (uint8, 0 or 255) the same H×W as the input.
    The mask marks foreground (hand) pixels as 255.
    """
    hsv  = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    lower = np.array(config.HSV_LOWER, dtype=np.uint8)
    upper = np.array(config.HSV_UPPER, dtype=np.uint8)
    mask  = cv2.inRange(hsv, lower, upper)
    return mask


def segment_otsu(gray):
    """
    Otsu global thresholding + Morphological Closing.
    Used in Variants C, D, and E.

    Otsu automatically selects the threshold that minimises weighted
    intra-class variance, recomputed fresh each frame — providing
    temporal adaptivity to changing lighting without manual tuning.
    Morphological Closing (dilation → erosion) repairs the internal
    holes and salt-and-pepper noise that Otsu leaves on webcam images.

    Args:
        gray: (H, W) uint8 grayscale image (should already be CLAHE-enhanced).
    Returns:
        mask: (H, W) uint8 binary mask (0 or 255).
    """
    # Otsu thresholding — threshold value is chosen automatically
    _, mask = cv2.threshold(
        gray, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Morphological Closing: dilation THEN erosion (this order is critical).
    # An elliptical kernel approximates the rounded shape of a hand better
    # than a rectangular one.
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        config.MORPH_KERNEL_SIZE
    )
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def apply_mask(gray, mask):
    """
    Multiplies a grayscale image by a binary mask (normalized to [0,1]).
    Returns the masked grayscale crop ready for feature extraction.
    """
    return cv2.bitwise_and(gray, gray, mask=mask)


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 3 — FEATURE EXTRACTION
# ══════════════════════════════════════════════════════════════════════════════

def extract_hog(gray):
    """
    Computes HOG descriptor on a grayscale image.

    HOG captures macro-edge geometry (finger boundaries, palm contours)
    by computing gradient orientation histograms over dense local cells.

    Returns:
        feat: 1-D float64 numpy array.
    """
    feat = hog(
        gray,
        orientations=config.HOG_ORIENTATIONS,
        pixels_per_cell=config.HOG_PIXELS_CELL,
        cells_per_block=config.HOG_CELLS_BLOCK,
        block_norm=config.HOG_BLOCK_NORM,
        visualize=False,
        feature_vector=True
    )
    return feat


def extract_lbp(gray):
    """
    Computes a uniform LBP histogram descriptor on a grayscale image.

    LBP encodes relative (not absolute) local pixel intensities, making it
    invariant to monotonic illumination transformations — any change that
    preserves the local intensity ordering leaves the descriptor unchanged.

    Uniform patterns (≤ 2 circular bit transitions) are distinct codes;
    all non-uniform patterns collapse to a single code, reducing noise
    sensitivity while keeping discriminative local structure.

    Returns:
        feat: 1-D float64 numpy array (L2-normalized histogram).
    """
    lbp  = local_binary_pattern(
        gray,
        P=config.LBP_N_POINTS,
        R=config.LBP_RADIUS,
        method=config.LBP_METHOD
    )
    # Number of uniform patterns = P + 2 (one per uniform + 1 non-uniform)
    n_bins = config.LBP_N_POINTS + 2
    hist, _ = np.histogram(lbp.ravel(),
                           bins=n_bins,
                           range=(0, n_bins),
                           density=True)
    return hist.astype(np.float64)


def extract_features(gray):
    """
    Concatenates HOG and LBP into a single L2-normalised feature vector.
    This is used in Variants D and E.
    """
    hog_feat = extract_hog(gray)
    lbp_feat = extract_lbp(gray)
    combined = np.concatenate([hog_feat, lbp_feat])
    # L2 normalise the combined vector so HOG and LBP contribute on equal footing
    return combined / (np.linalg.norm(combined) + 1e-8)


# ══════════════════════════════════════════════════════════════════════════════
# PCA WRAPPER
# ══════════════════════════════════════════════════════════════════════════════

class PCAReducer:
    """
    Thin wrapper around sklearn PCA that enforces the train-only fit rule
    and logs the number of retained components.

    Uses the randomised SVD solver to avoid the memory cost of a full SVD
    on large feature matrices.

    CRITICAL: fit() must be called only on training data.
    Calling transform() on test data is safe after fit() on train data.
    Fitting on the full dataset before splitting is data leakage.
    """

    def __init__(self, variance_threshold=config.PCA_VARIANCE_THRESHOLD):
        self.variance_threshold = variance_threshold
        self.pca                = None
        self.fitted             = False

    def fit(self, X_train):
        """Fit PCA on training features only.

        Two-pass approach:
          1. Fit with a generous cap using the fast randomised solver to
             inspect explained-variance ratios.
          2. Select the fewest components that reach the variance threshold
             and re-fit with that exact count.
        """
        n_samples, n_features = X_train.shape
        # Cap the first pass at a reasonable number of components
        max_components = min(n_samples, n_features, 300)

        pca_scan = PCA(n_components=max_components,
                       svd_solver="randomized",
                       random_state=config.RANDOM_SEED)
        pca_scan.fit(X_train)

        # Find k such that cumulative variance ≥ threshold
        cumvar = np.cumsum(pca_scan.explained_variance_ratio_)
        k = int(np.searchsorted(cumvar, self.variance_threshold) + 1)
        k = min(k, max_components)

        # Final fit with exact component count
        self.pca = PCA(n_components=k,
                       svd_solver="randomized",
                       random_state=config.RANDOM_SEED)
        self.pca.fit(X_train)
        self.fitted = True
        print(f"  PCA: {n_features}D → {k}D "
              f"({self.variance_threshold*100:.0f}% variance retained)")
        return self

    def transform(self, X):
        if not self.fitted:
            raise RuntimeError("PCAReducer must be fitted before transforming.")
        return self.pca.transform(X)

    def fit_transform(self, X_train):
        """Convenience: fit on train data and return transformed train features."""
        self.fit(X_train)
        return self.transform(X_train)

