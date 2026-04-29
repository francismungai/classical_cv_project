# main.py — Orchestrates the full ablation study experiment.
#
# What this does:
#   1. Loads the ASL dataset and creates a stratified train/test split
#      from the training data (default 80/20).
#   2. Generates the three illumination test conditions (controlled/mild/severe).
#   3. Trains one SVM per pipeline variant (A–E), with cross-validated C selection.
#   4. Evaluates every variant × every condition.
#   5. Measures per-stage inference timing.
#   6. Saves all metrics to results/summary_table.csv.
#   7. Generates all plots into results/.
#
# Note: The Kaggle-provided test set has only 1 image per class, which is too
# small for meaningful evaluation.  We use a split of the training data instead.
# The Kaggle test set can still be evaluated via --kaggle_test for reference.
#
# Usage:
#   python main.py                  # full experiment
#   python main.py --skip_cv        # skip C selection (uses C=1) for quick tests
#   python main.py --variants A C E # run only specified variants
#   python main.py --load_models    # skip training, load saved models, re-evaluate
#   python main.py --kaggle_test    # also evaluate on the tiny Kaggle test set

import argparse
import os
import sys
import time

# Ensure Unicode output works on Windows (box-drawing chars, arrows, etc.)
if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

import config
import dataset as ds
import pipeline as pl
import train as tr
import evaluate as ev
import visualize as viz

os.makedirs(config.OUTPUT_DIR, exist_ok=True)
os.makedirs(config.MODEL_DIR,  exist_ok=True)


def main(skip_cv=False, variants_to_run=None, load_models=False,
         kaggle_test=False):
    t_start = time.perf_counter()

    # ── 1. Load dataset ─────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 1: Loading dataset & splitting train/test")
    print("="*60)

    # Load the full training data, then split into train/test.
    # This replaces the Kaggle-provided test set (only 1 image per class)
    # with a proper stratified hold-out (~20% of training data).
    X_all, y_all, label_map = ds.load_dataset(
        images_per_class=None if load_models else config.IMAGES_PER_CLASS
    )
    X_train, X_test, y_train, y_test = ds.split_dataset(X_all, y_all)
    print(f"  Train: {len(X_train)} images | Test: {len(X_test)} images")
    print(f"  Classes ({len(label_map)}): {[label_map[i] for i in sorted(label_map)]}")

    if load_models:
        print(f"  Mode: load_models (skipping training)")

    # ── 2. Generate test conditions ──────────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 2: Generating illumination test conditions")
    print("="*60)
    test_conditions = ds.create_test_conditions(X_test)
    print(f"  Conditions: controlled ({len(X_test)}), "
          f"mild ({len(test_conditions['mild'])}), "
          f"severe ({len(test_conditions['severe'])})")

    # Optionally load the tiny Kaggle test set for comparison
    kaggle_conditions = None
    kaggle_y = None
    if kaggle_test:
        print("  Also loading Kaggle test set for comparison ...")
        X_kg, y_kg, _ = ds.load_test_dataset(label_map=label_map)
        kaggle_conditions = ds.create_test_conditions(X_kg)
        kaggle_y = y_kg
        print(f"  Kaggle test: {len(X_kg)} images")


    # ── 3. Select variants ───────────────────────────────────────────────────
    if variants_to_run:
        selected = [v for v in pl.ALL_VARIANTS
                    if v.name in variants_to_run]
    else:
        selected = pl.ALL_VARIANTS

    # ── 4. Train / Load + Evaluate ────────────────────────────────────────────
    print("\n" + "="*60)
    if load_models:
        print("STEP 3-4: Loading saved models and evaluating each variant")
    else:
        print("STEP 3-4: Training and evaluating each variant")
    print("="*60)

    all_results = {}
    all_cms     = {}
    all_clfs    = {}
    timing_results = {}

    for variant in selected:
        if load_models:
            clf = tr.load_model(variant)
        else:
            clf, _, best_C = tr.train_variant(
                variant, X_train, y_train, skip_cv=skip_cv
            )
        all_clfs[variant.name] = clf

        # Evaluate across conditions
        print(f"\n  Evaluating Variant {variant.name} ...")
        results, cms = ev.evaluate_variant(
            variant, clf, test_conditions, y_test, label_map
        )
        all_results[variant.name] = results
        all_cms[variant.name]     = cms

        # Per-stage timing
        print(f"  Timing Variant {variant.name} ...")
        timing = ev.time_pipeline_stages(
            variant, clf, X_test[:200]   # sample 200 images for timing
        )
        timing_results[variant.name] = timing
        print(f"  Total: {timing['total_ms']:.2f}ms/frame  "
              f"({timing['fps']:.1f} FPS)")
        for stage in ["preprocessing_ms", "segmentation_ms",
                      "features_ms", "pca_ms", "svm_ms"]:
            print(f"    {stage:<22} {timing[stage]:.3f} ms")

    # ── 4b. (Optional) Kaggle test evaluation ─────────────────────────────────
    kaggle_results = {}
    kaggle_cms = {}
    if kaggle_test and kaggle_conditions is not None:
        print("\n" + "="*60)
        print("STEP 4b: Evaluating on Kaggle test set (1 img/class)")
        print("="*60)
        for variant in selected:
            clf = all_clfs[variant.name]
            print(f"\n  Evaluating Variant {variant.name} (Kaggle test) ...")
            res, cms = ev.evaluate_variant(
                variant, clf, kaggle_conditions, kaggle_y, label_map
            )
            kaggle_results[variant.name] = res
            kaggle_cms[variant.name] = cms

    # ── 5. Build and save results table ─────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 5: Saving results")
    print("="*60)
    df = ev.build_results_table(all_results, timing_results)
    ev.save_results(df, all_cms, label_map)

    # Print summary table to console
    print("\n── Summary Table (Stratified Split) ──────────────────────────")
    print(df.to_string(index=False))

    # Save Kaggle comparison if available
    if kaggle_results:
        df_kg = ev.build_results_table(kaggle_results, timing_results)
        kg_csv = os.path.join(config.OUTPUT_DIR, "summary_table_kaggle.csv")
        df_kg.to_csv(kg_csv, index=False)
        print(f"\n── Summary Table (Kaggle Test — 1 img/class) ────────────────")
        print(df_kg.to_string(index=False))
        print(f"  Saved → {kg_csv}")

    # ── 6. Visualisations ────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 6: Generating plots")
    print("="*60)
    viz.plot_f1_by_condition(df)
    viz.plot_robustness_scores(df)
    viz.plot_speed_accuracy(df)
    viz.plot_timing_breakdown(timing_results)
    viz.plot_all_confusion_matrices(all_cms, label_map)

    # PCA variance curve (only if Variant E was run)
    e_variant = next((v for v in selected if v.name == "E (Full)"), None)
    if e_variant is not None and e_variant._pca is not None:
        viz.plot_pca_variance(e_variant._pca)

    # ── Done ─────────────────────────────────────────────────────────────────
    elapsed = time.perf_counter() - t_start
    print(f"\n{'='*60}")
    print(f"Experiment complete in {elapsed/60:.1f} minutes.")
    print(f"Results saved to: {os.path.abspath(config.OUTPUT_DIR)}")
    print("="*60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="ASL pipeline ablation study"
    )
    parser.add_argument(
        "--skip_cv", action="store_true",
        help="Skip cross-validation for C (uses C=1). Faster for debugging."
    )
    parser.add_argument(
        "--variants", nargs="+", default=None,
        help="Run only these variants, e.g. --variants A C 'E (Full)'"
    )
    parser.add_argument(
        "--load_models", action="store_true",
        help="Load saved models from models/ instead of retraining."
    )
    parser.add_argument(
        "--kaggle_test", action="store_true",
        help="Also evaluate on the Kaggle-provided test set (1 img/class)."
    )
    args = parser.parse_args()
    main(skip_cv=args.skip_cv,
         variants_to_run=args.variants,
         load_models=args.load_models,
         kaggle_test=args.kaggle_test)
