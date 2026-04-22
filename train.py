# train.py — Trains one SVM per pipeline variant.
#
# For Variant E, PCA is fitted on training features before the SVM is trained,
# and the fitted PCAReducer is attached to the variant so that test-time
# feature vectors are projected correctly.

import os
import time
import pickle
import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, cross_val_score
from tqdm import tqdm

import config
import pipeline as pl
import processing as proc


def select_C(X_train, y_train, variant_name):
    """
    Selects the SVM regularisation parameter C via stratified k-fold CV.
    Searches over config.SVM_C_VALUES and returns the best C.
    """
    import multiprocessing
    print(f"  Cross-validating C for Variant {variant_name} ...")
    best_C, best_score = config.SVM_C_VALUES[0], -1.0
    cv = StratifiedKFold(n_splits=config.CV_FOLDS,
                         shuffle=True,
                         random_state=config.RANDOM_SEED)

    # Start with all cores, fall back on resource errors
    n_jobs = -1

    for C in config.SVM_C_VALUES:
        clf    = SVC(kernel=config.SVM_KERNEL,
                     C=C,
                     decision_function_shape=config.SVM_DECISION,
                     random_state=config.RANDOM_SEED)

        jobs = n_jobs
        while True:
            try:
                scores = cross_val_score(clf, X_train, y_train,
                                         cv=cv, scoring="f1_macro",
                                         n_jobs=jobs)
                break
            except OSError:
                # Reduce parallelism on resource exhaustion
                max_cores = multiprocessing.cpu_count()
                current   = max_cores if jobs == -1 else jobs
                jobs      = max(1, current // 2)
                print(f"    ⚠ Resource error — retrying with n_jobs={jobs}")
                if current == 1:
                    raise   # nothing left to try

        # Remember the working level for subsequent C values
        n_jobs = jobs

        mean   = scores.mean()
        print(f"    C={C:<6}  macro-F1={mean:.4f} ± {scores.std():.4f}")
        if mean > best_score:
            best_score, best_C = mean, C
    print(f"  → Best C = {best_C}  (CV macro-F1 = {best_score:.4f})")
    return best_C


def train_variant(variant, X_train_raw, y_train,
                  model_dir=config.MODEL_DIR,
                  skip_cv=False):
    """
    Full training routine for one pipeline variant:
      1. Extract features from raw training images.
      2. If Variant E: fit PCA on training features and transform.
      3. Select C via CV (unless skip_cv=True, which uses C=1).
      4. Fit the SVM.
      5. Save model artefacts to model_dir.

    Returns:
        clf         — fitted SVC
        X_train_feat — (possibly PCA-reduced) training features
        best_C
    """
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, f"variant_{variant.name}.pkl")

    # ── Feature extraction ──────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"Training Variant {variant.name}: {variant.description}")
    print(f"{'='*60}")

    t0 = time.perf_counter()
    X_train_feat = variant.batch_extract(X_train_raw)
    extract_time = time.perf_counter() - t0
    print(f"  Feature extraction: {extract_time:.1f}s  "
          f"| Shape: {X_train_feat.shape}")

    # ── PCA (Variant E only) ────────────────────────────────────────────────
    if variant.name == "E (Full)":
        pca = proc.PCAReducer()
        X_train_feat = pca.fit_transform(X_train_feat)
        variant.attach_pca(pca)

    # ── C selection ─────────────────────────────────────────────────────────
    if skip_cv:
        best_C = 1.0
        print(f"  Skipping CV (skip_cv=True), using C={best_C}")
    else:
        best_C = select_C(X_train_feat, y_train, variant.name)

    # ── Fit SVM ─────────────────────────────────────────────────────────────
    print(f"  Fitting SVM (kernel={config.SVM_KERNEL}, C={best_C}) ...")
    clf = SVC(kernel=config.SVM_KERNEL,
              C=best_C,
              decision_function_shape=config.SVM_DECISION,
              random_state=config.RANDOM_SEED)
    t0 = time.perf_counter()
    clf.fit(X_train_feat, y_train)
    fit_time = time.perf_counter() - t0
    print(f"  SVM fit: {fit_time:.1f}s")

    # ── Save ────────────────────────────────────────────────────────────────
    artefacts = {
        "clf":     clf,
        "variant": variant.name,
        "best_C":  best_C,
        "pca":     variant._pca,    # None for A-D, PCAReducer for E
    }
    with open(model_path, "wb") as f:
        pickle.dump(artefacts, f)
    print(f"  Saved → {model_path}")

    return clf, X_train_feat, best_C


def load_model(variant, model_dir=config.MODEL_DIR):
    """
    Loads a previously saved model for a variant.
    Re-attaches the PCA reducer if present.
    Returns the fitted SVC.
    """
    model_path = os.path.join(model_dir, f"variant_{variant.name}.pkl")
    with open(model_path, "rb") as f:
        artefacts = pickle.load(f)
    clf = artefacts["clf"]
    if artefacts["pca"] is not None:
        variant.attach_pca(artefacts["pca"])
    print(f"  Loaded model for Variant {artefacts['variant']} from {model_path}")
    return clf
