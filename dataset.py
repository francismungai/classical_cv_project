# dataset.py — Loads the Kaggle ASL Alphabet dataset and applies
# synthetic illumination degradation for the three test conditions.

import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import config


# ── Loading ────────────────────────────────────────────────────────────────

def load_dataset(data_dir=config.TRAIN_DIR,
                 image_size=config.IMAGE_SIZE,
                 images_per_class=config.IMAGES_PER_CLASS,
                 excluded=config.EXCLUDED_CLASSES):
    """
    Walks data_dir expecting one sub-folder per class.
    Returns X (N, H, W, 3) uint8 RGB and y (N,) integer labels,
    plus a label_map dict {int: class_name}.
    """
    classes = sorted([
        d for d in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, d)) and d not in excluded
    ])

    label_map = {i: c for i, c in enumerate(classes)}
    X, y = [], []

    print(f"Loading {len(classes)} classes from {data_dir} ...")
    for label, cls in enumerate(tqdm(classes)):
        cls_dir = os.path.join(data_dir, cls)
        files   = sorted(os.listdir(cls_dir))

        if images_per_class is not None:
            rng   = np.random.default_rng(config.RANDOM_SEED + label)
            files = rng.choice(files,
                               size=min(images_per_class, len(files)),
                               replace=False).tolist()

        for fname in files:
            path = os.path.join(cls_dir, fname)
            img  = cv2.imread(path)
            if img is None:
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, image_size)
            X.append(img)
            y.append(label)

    X = np.array(X, dtype=np.uint8)
    y = np.array(y, dtype=np.int32)
    print(f"  Loaded {len(X)} images across {len(classes)} classes.")
    return X, y, label_map


def load_test_dataset(test_dir=config.TEST_DIR,
                      image_size=config.IMAGE_SIZE,
                      label_map=None,
                      excluded=config.EXCLUDED_CLASSES):
    """
    Loads the Kaggle-provided test set, which is a flat directory of files
    named like ``A_test.jpg``, ``B_test.jpg``, etc.

    Args:
        test_dir   — path to the flat test folder
        image_size — resize target
        label_map  — {int: class_name} from load_dataset(); if None the
                     class is returned as a string and y is an array of
                     class-name strings.
        excluded   — set of class names to skip

    Returns:
        X          — (N, H, W, 3) uint8 RGB
        y          — (N,) int32 labels  (requires label_map)
        filenames  — list of original file names (handy for inspection)
    """
    # Build reverse lookup  class_name -> int
    inv_map = {v: k for k, v in label_map.items()} if label_map else {}

    X, y, filenames = [], [], []

    print(f"Loading test images from {test_dir} ...")
    for fname in sorted(os.listdir(test_dir)):
        fpath = os.path.join(test_dir, fname)
        if not os.path.isfile(fpath):
            continue

        # Parse class name: "A_test.jpg" -> "A", "nothing_test.jpg" -> "nothing"
        cls = fname.rsplit("_test", 1)[0]
        if cls in excluded:
            continue

        img = cv2.imread(fpath)
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, image_size)

        if inv_map:
            if cls not in inv_map:
                continue           # class not in training set
            y.append(inv_map[cls])
        else:
            y.append(cls)

        X.append(img)
        filenames.append(fname)

    X = np.array(X, dtype=np.uint8)
    y = np.array(y, dtype=np.int32 if inv_map else object)
    print(f"  Loaded {len(X)} test images.")
    return X, y, filenames


def split_dataset(X, y,
                  test_size=config.TEST_SPLIT,
                  seed=config.RANDOM_SEED):
    """Stratified train/test split.  Returns X_train, X_test, y_train, y_test."""
    return train_test_split(X, y,
                            test_size=test_size,
                            stratify=y,
                            random_state=seed)


# ── Illumination Degradation ───────────────────────────────────────────────

def apply_gamma(image, gamma):
    """Apply gamma correction to a uint8 RGB image."""
    inv_gamma = 1.0 / gamma
    table     = np.array([
        ((i / 255.0) ** inv_gamma) * 255
        for i in range(256)
    ], dtype=np.uint8)
    return cv2.LUT(image, table)


def degrade_mild(image, rng):
    """
    Condition 2 — Mild / Global Illumination Shift.
    Randomly overexposes (gamma < 1) or underexposes (gamma > 1).
    """
    if rng.random() < 0.5:
        gamma = rng.uniform(*config.MILD_GAMMA_RANGE)     # darken
    else:
        gamma = rng.uniform(*config.MILD_GAMMA_RANGE2)    # brighten
    return apply_gamma(image, gamma)


def degrade_severe(image, rng):
    """
    Condition 3 — Severe / Spatially Uneven Lighting.
    Applies a directional gradient + localized Gaussian shadow ellipses.
    """
    img   = image.astype(np.float32)
    h, w  = img.shape[:2]

    # Directional gradient: illumination falls off from one side
    direction = rng.choice(["left", "right", "top", "bottom"])
    if direction == "left":
        gradient = np.linspace(1.0, 1.0 - config.SEVERE_GRADIENT_STRENGTH, w)
        mask     = np.tile(gradient, (h, 1))
    elif direction == "right":
        gradient = np.linspace(1.0 - config.SEVERE_GRADIENT_STRENGTH, 1.0, w)
        mask     = np.tile(gradient, (h, 1))
    elif direction == "top":
        gradient = np.linspace(1.0, 1.0 - config.SEVERE_GRADIENT_STRENGTH, h)
        mask     = np.tile(gradient, (w, 1)).T
    else:
        gradient = np.linspace(1.0 - config.SEVERE_GRADIENT_STRENGTH, 1.0, h)
        mask     = np.tile(gradient, (w, 1)).T

    img *= mask[:, :, np.newaxis]

    # Localized Gaussian shadow ellipses
    for _ in range(config.SEVERE_NUM_SHADOWS):
        cx = int(rng.uniform(w * 0.2, w * 0.8))
        cy = int(rng.uniform(h * 0.2, h * 0.8))
        ax = int(rng.uniform(w * 0.1, w * 0.3))
        ay = int(rng.uniform(h * 0.1, h * 0.3))

        shadow_mask = np.zeros((h, w), dtype=np.float32)
        cv2.ellipse(shadow_mask,
                    (cx, cy), (ax, ay),
                    angle=rng.uniform(0, 360),
                    startAngle=0, endAngle=360,
                    color=1.0, thickness=-1)

        # Gaussian-blur the shadow edge for realism
        shadow_mask = cv2.GaussianBlur(shadow_mask, (51, 51), 0)
        shadow_mask = shadow_mask * (1.0 - config.SEVERE_SHADOW_ALPHA)

        img *= (1.0 - shadow_mask[:, :, np.newaxis])

    return np.clip(img, 0, 255).astype(np.uint8)


def create_test_conditions(X_test, seed=config.RANDOM_SEED):
    """
    Returns a dict:
        {
          "controlled": X_test (unchanged),
          "mild":       X_test with mild degradation,
          "severe":     X_test with severe degradation,
        }
    All arrays have the same shape as X_test.
    """
    rng      = np.random.default_rng(seed)
    mild     = np.array([degrade_mild(img, rng)   for img in tqdm(X_test, desc="  Mild  ")])
    rng      = np.random.default_rng(seed)         # reset so severe is reproducible independently
    severe   = np.array([degrade_severe(img, rng) for img in tqdm(X_test, desc="  Severe")])

    return {
        "controlled": X_test,
        "mild":       mild,
        "severe":     severe,
    }
