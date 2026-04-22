# visualize.py — Generates all plots and confusion matrix heatmaps.

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import config


# ── Colour scheme ───────────────────────────────────────────────────────────
VARIANT_COLORS = {
    "A":       "#e63946",
    "B":       "#f4a261",
    "C":       "#2a9d8f",
    "D":       "#457b9d",
    "E (Full)":"#1d3557",
}
CONDITIONS = ["controlled", "mild", "severe"]


# ── F1 Degradation Bar Chart ────────────────────────────────────────────────

def plot_f1_by_condition(df, output_dir=config.OUTPUT_DIR):
    """
    Grouped bar chart showing macro-F1 per variant × condition.
    Highlights how F1 degrades across lighting conditions for each variant.
    """
    variants   = df["Variant"].unique()
    x          = np.arange(len(CONDITIONS))
    width      = 0.15
    offsets    = np.linspace(-(len(variants)-1)*width/2,
                              (len(variants)-1)*width/2,
                              len(variants))

    fig, ax = plt.subplots(figsize=(10, 6))
    for offset, vname in zip(offsets, variants):
        vals = [
            df.loc[(df["Variant"] == vname) &
                   (df["Condition"] == c), "F1-Macro"].values[0]
            for c in CONDITIONS
        ]
        ax.bar(x + offset, vals, width,
               label=f"Variant {vname}",
               color=VARIANT_COLORS.get(vname, "grey"))

    ax.set_xticks(x)
    ax.set_xticklabels(["Controlled", "Mild Degradation", "Severe Degradation"])
    ax.set_ylabel("Macro F1-Score")
    ax.set_title("Macro F1-Score per Variant × Lighting Condition")
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_minor_locator(mticker.MultipleLocator(0.05))
    ax.legend(loc="lower left")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    path = os.path.join(output_dir, "f1_by_condition.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved → {path}")


# ── Robustness Score Summary ────────────────────────────────────────────────

def plot_robustness_scores(df, output_dir=config.OUTPUT_DIR):
    """
    Horizontal bar chart of the Illumination Robustness Score
    (F1 drop: controlled → severe) per variant.
    Lower is better.
    """
    variants = df["Variant"].unique()
    scores   = [
        df.loc[df["Variant"] == v, "Robustness-Score"].iloc[0]
        for v in variants
    ]
    colors   = [VARIANT_COLORS.get(v, "grey") for v in variants]

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.barh(variants, scores, color=colors)
    ax.bar_label(bars, fmt="%.4f", padding=4)
    ax.set_xlabel("F1 Drop (Controlled → Severe)  [lower = more robust]")
    ax.set_title("Illumination Robustness Score by Pipeline Variant")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()

    path = os.path.join(output_dir, "robustness_scores.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved → {path}")


# ── Speed vs Accuracy Scatter ────────────────────────────────────────────────

def plot_speed_accuracy(df, output_dir=config.OUTPUT_DIR):
    """
    Scatter plot: FPS (x) vs controlled-condition F1 (y).
    Each point is one variant.  Ideal = top-right.
    """
    fig, ax = plt.subplots(figsize=(7, 5))
    ctrl_df = df[df["Condition"] == "controlled"].copy()

    for _, row in ctrl_df.iterrows():
        vname = row["Variant"]
        ax.scatter(row["FPS"], row["F1-Macro"],
                   color=VARIANT_COLORS.get(vname, "grey"),
                   s=120, zorder=3)
        ax.annotate(f"  {vname}",
                    (row["FPS"], row["F1-Macro"]),
                    fontsize=9)

    ax.axvline(30, color="red", linestyle="--", alpha=0.6, label="30 FPS target")
    ax.set_xlabel("Frames Per Second (FPS)")
    ax.set_ylabel("Macro F1-Score (Controlled Lighting)")
    ax.set_title("Accuracy–Speed Tradeoff per Variant")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()

    path = os.path.join(output_dir, "speed_accuracy.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved → {path}")


# ── Timing Breakdown Stacked Bar ────────────────────────────────────────────

def plot_timing_breakdown(timing_results, output_dir=config.OUTPUT_DIR):
    """
    Stacked horizontal bar showing per-stage timing for each variant.
    """
    stages = ["preprocessing_ms", "segmentation_ms",
              "features_ms", "pca_ms", "svm_ms"]
    labels = ["Preprocessing", "Segmentation",
              "Feature Extraction", "PCA", "SVM"]
    palette = plt.cm.tab10.colors

    variants = list(timing_results.keys())
    data     = {s: [timing_results[v].get(s, 0) for v in variants]
                for s in stages}

    fig, ax = plt.subplots(figsize=(9, 4))
    lefts   = np.zeros(len(variants))
    for stage, label, color in zip(stages, labels, palette):
        vals = np.array(data[stage])
        ax.barh(variants, vals, left=lefts, label=label, color=color)
        lefts += vals

    ax.axvline(1000/30, color="red", linestyle="--",
               alpha=0.7, label="33ms (30 FPS)")
    ax.set_xlabel("Time per Frame (ms)")
    ax.set_title("Per-Stage Inference Timing Breakdown")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()

    path = os.path.join(output_dir, "timing_breakdown.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved → {path}")


# ── Confusion Matrices ───────────────────────────────────────────────────────

def plot_confusion_matrix(cm, label_map, variant_name, condition,
                          output_dir=config.OUTPUT_DIR):
    """Saves a seaborn heatmap of a single confusion matrix."""
    class_names = [label_map[i] for i in sorted(label_map)]
    norm_cm     = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-8)

    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(norm_cm,
                annot=True, fmt=".2f", cmap="Blues",
                xticklabels=class_names,
                yticklabels=class_names,
                linewidths=0.4,
                ax=ax, vmin=0, vmax=1)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix — Variant {variant_name} / {condition.capitalize()}")
    fig.tight_layout()

    path = os.path.join(output_dir,
                        f"cm_{variant_name}_{condition}.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  Saved → {path}")


def plot_all_confusion_matrices(all_cms, label_map,
                                output_dir=config.OUTPUT_DIR):
    """Saves confusion matrices for all variants × conditions."""
    for vname, cond_cms in all_cms.items():
        for cond, cm in cond_cms.items():
            plot_confusion_matrix(cm, label_map, vname, cond, output_dir)


# ── PCA Explained Variance Curve ────────────────────────────────────────────

def plot_pca_variance(pca_reducer, output_dir=config.OUTPUT_DIR):
    """
    Plots cumulative explained variance vs number of PCA components.
    Marks the 95% threshold and the chosen number of components.
    """
    if pca_reducer is None or not pca_reducer.fitted:
        return

    cumvar = np.cumsum(pca_reducer.pca.explained_variance_ratio_)
    k      = pca_reducer.pca.n_components_

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(range(1, len(cumvar)+1), cumvar, color="#1d3557", linewidth=2)
    ax.axhline(0.95, color="red", linestyle="--", alpha=0.7, label="95% threshold")
    ax.axvline(k,    color="green", linestyle="--", alpha=0.7,
               label=f"k={k} components")
    ax.set_xlabel("Number of Principal Components")
    ax.set_ylabel("Cumulative Explained Variance")
    ax.set_title("PCA Explained Variance (Variant E — Training Set)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()

    path = os.path.join(output_dir, "pca_variance.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved → {path}")
