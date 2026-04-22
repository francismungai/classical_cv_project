# evaluate.py — Evaluation logic for all variants × all lighting conditions.
#
# Produces:
#   - Accuracy, Precision, Recall, macro-F1  per variant × condition
#   - Illumination Robustness Score (F1 drop: controlled → severe)
#   - Per-frame inference timing breakdown
#   - Confusion matrices (saved to results/)

import os
import time
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score, confusion_matrix)
import config


# ── Core evaluation ────────────────────────────────────────────────────────

def evaluate_variant(variant, clf, X_test_conditions, y_test, label_map):
    """
    Evaluates one trained variant across all three lighting conditions.

    Args:
        variant           — PipelineVariant instance (with PCA attached if E)
        clf               — fitted SVC
        X_test_conditions — dict {"controlled": ndarray, "mild": ..., "severe": ...}
        y_test            — ground-truth labels
        label_map         — {int: class_name}

    Returns:
        results — dict keyed by condition name, each containing metric sub-dict
        cms     — dict keyed by condition name, each a confusion matrix ndarray
    """
    results = {}
    cms     = {}
    conditions = ["controlled", "mild", "severe"]

    for cond in conditions:
        X_raw   = X_test_conditions[cond]

        # Feature extraction (timed)
        t0      = time.perf_counter()
        X_feat  = variant.batch_extract(X_raw, verbose=False)
        t_feat  = time.perf_counter() - t0

        # PCA projection (Variant E only)
        t0      = time.perf_counter()
        X_feat  = variant.apply_pca(X_feat)
        t_pca   = time.perf_counter() - t0

        # SVM inference (timed)
        t0      = time.perf_counter()
        y_pred  = clf.predict(X_feat)
        t_svm   = time.perf_counter() - t0

        n       = len(y_test)
        ms_frame = ((t_feat + t_pca + t_svm) / n) * 1000   # ms per image

        acc  = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
        rec  = recall_score(y_test, y_pred,    average="macro", zero_division=0)
        f1   = f1_score(y_test, y_pred,        average="macro", zero_division=0)
        cm   = confusion_matrix(y_test, y_pred)

        results[cond] = {
            "accuracy":    acc,
            "precision":   prec,
            "recall":      rec,
            "f1_macro":    f1,
            "ms_per_frame": ms_frame,
            "fps":          1000.0 / ms_frame if ms_frame > 0 else float("inf"),
        }
        cms[cond] = cm

        print(f"    [{cond:>10}]  Acc={acc:.4f}  F1={f1:.4f}  "
              f"{ms_frame:.2f}ms/frame  ({1000/ms_frame:.1f} FPS)")

    # Illumination Robustness Score: F1 drop from controlled to severe
    irs = results["controlled"]["f1_macro"] - results["severe"]["f1_macro"]
    results["robustness_score"] = irs
    print(f"    Robustness Score (F1 drop ctrl→severe): {irs:.4f}")

    return results, cms


# ── Timing breakdown (per-stage) ────────────────────────────────────────────

def time_pipeline_stages(variant, clf, sample_images):
    """
    Measures per-stage inference time by timing each step individually.
    Uses config.TIMING_WARMUP warm-up frames then averages over
    config.TIMING_FRAMES frames.

    Returns a dict of mean times in milliseconds:
        {
          "preprocessing_ms", "segmentation_ms", "features_ms",
          "pca_ms", "svm_ms", "total_ms", "fps"
        }
    """
    import processing as proc

    all_frames = list(sample_images) * (
        (config.TIMING_WARMUP + config.TIMING_FRAMES) // len(sample_images) + 1
    )
    frames     = all_frames[:config.TIMING_WARMUP + config.TIMING_FRAMES]

    times = {"preproc": [], "segment": [], "features": [],
             "pca": [], "svm": []}

    for i, img in enumerate(frames):
        # Stage 1: Preprocessing
        t0 = time.perf_counter()
        if variant.name in ("A",):
            gray = proc.to_grayscale(img)
        else:
            gray = proc.apply_clahe(img)
        times["preproc"].append(time.perf_counter() - t0)

        # Stage 2: Segmentation
        t0 = time.perf_counter()
        if variant.name in ("A", "B"):
            mask = proc.segment_hsv(img)
        else:
            mask = proc.segment_otsu(gray)
        masked = proc.apply_mask(gray, mask)
        times["segment"].append(time.perf_counter() - t0)

        # Stage 3: Feature extraction
        t0 = time.perf_counter()
        if variant.name in ("A", "B", "C"):
            feat = proc.extract_hog(masked)
        else:
            feat = proc.extract_features(masked)
        times["features"].append(time.perf_counter() - t0)

        # PCA projection
        t0 = time.perf_counter()
        if variant._pca is not None:
            feat = variant._pca.transform(feat.reshape(1, -1))[0]
        times["pca"].append(time.perf_counter() - t0)

        # SVM inference
        t0 = time.perf_counter()
        _ = clf.predict(feat.reshape(1, -1))
        times["svm"].append(time.perf_counter() - t0)

    # Discard warm-up frames
    def mean_ms(lst):
        return np.mean(lst[config.TIMING_WARMUP:]) * 1000

    result = {
        "preprocessing_ms": mean_ms(times["preproc"]),
        "segmentation_ms":  mean_ms(times["segment"]),
        "features_ms":      mean_ms(times["features"]),
        "pca_ms":           mean_ms(times["pca"]),
        "svm_ms":           mean_ms(times["svm"]),
    }
    result["total_ms"] = sum(result.values())
    result["fps"]      = 1000.0 / result["total_ms"]
    return result


# ── Results table ───────────────────────────────────────────────────────────

def build_results_table(all_results, timing_results):
    """
    Builds a tidy pandas DataFrame from the nested results dict.
    Columns: Variant, Condition, Accuracy, Precision, Recall,
             F1-Macro, ms/frame, FPS, Robustness-Score
    """
    rows = []
    for vname, cond_dict in all_results.items():
        irs = cond_dict.get("robustness_score", float("nan"))
        timing = timing_results.get(vname, {})
        for cond in ["controlled", "mild", "severe"]:
            m = cond_dict[cond]
            rows.append({
                "Variant":          vname,
                "Condition":        cond,
                "Accuracy":         round(m["accuracy"],  4),
                "Precision":        round(m["precision"], 4),
                "Recall":           round(m["recall"],    4),
                "F1-Macro":         round(m["f1_macro"],  4),
                "ms/frame":         round(timing.get("total_ms", m["ms_per_frame"]), 2),
                "FPS":              round(timing.get("fps", m["fps"]), 1),
                "Robustness-Score": round(irs, 4),
            })
    return pd.DataFrame(rows)


def save_results(df, all_cms, label_map,
                 output_dir=config.OUTPUT_DIR):
    """
    Saves:
      - results/summary_table.csv
      - results/confusion_<variant>_<condition>.npy  (numpy arrays)
    """
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, "summary_table.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nSaved results table → {csv_path}")

    for vname, cond_cms in all_cms.items():
        for cond, cm in cond_cms.items():
            path = os.path.join(output_dir,
                                f"confusion_{vname}_{cond}.npy")
            np.save(path, cm)
