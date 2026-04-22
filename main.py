# main.py — Orchestrates the full ablation study experiment.
#
# What this does:
#   1. Loads the ASL dataset and creates a stratified train/test split.
#   2. Generates the three illumination test conditions (controlled/mild/severe).
#   3. Trains one SVM per pipeline variant (A–E), with cross-validated C selection.
#   4. Evaluates every variant × every condition.
#   5. Measures per-stage inference timing.
#   6. Saves all metrics to results/summary_table.csv.
#   7. Generates all plots into results/.
#
# Usage:
#   python main.py                  # full experiment
#   python main.py --skip_cv        # skip C selection (uses C=1) for quick tests
#   python main.py --variants A C E # run only specified variants
#   python main.py --load_models    # skip training, load saved models, re-evaluate

import argparse
import os
import time

import config
import dataset as ds
import pipeline as pl
import train as tr
import evaluate as ev
import visualize as viz

os.makedirs(config.OUTPUT_DIR, exist_ok=True)
os.makedirs(config.MODEL_DIR,  exist_ok=True)


def main(skip_cv=False, variants_to_run=None, load_models=False):
    t_start = time.perf_counter()

    # ── 1. Load dataset ─────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 1: Loading dataset")
    print("="*60)

    if load_models:
        # Only need test data when loading pre-trained models
        # Load training set just to get label_map, but with minimal images
        _, _, label_map = ds.load_dataset(images_per_class=1)
        X_test, y_test, _ = ds.load_test_dataset(label_map=label_map)
        X_train, y_train = None, None
        print(f"  Mode: load_models (skipping training)")
        print(f"  Test: {len(X_test)} images")
    else:
        X_train, y_train, label_map = ds.load_dataset()
        X_test,  y_test,  _         = ds.load_test_dataset(label_map=label_map)
        print(f"  Train: {len(X_train)} images | Test: {len(X_test)} images")
    print(f"  Classes: {[label_map[i] for i in sorted(label_map)]}")

    # ── 2. Generate test conditions ──────────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 2: Generating illumination test conditions")
    print("="*60)
    test_conditions = ds.create_test_conditions(X_test)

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

    # ── 5. Build and save results table ─────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 5: Saving results")
    print("="*60)
    df = ev.build_results_table(all_results, timing_results)
    ev.save_results(df, all_cms, label_map)

    # Print summary table to console
    print("\n── Summary Table ──────────────────────────────────────────────")
    with open(os.devnull, "w"):
        print(df.to_string(index=False))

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
    args = parser.parse_args()
    main(skip_cv=args.skip_cv,
         variants_to_run=args.variants,
         load_models=args.load_models)
