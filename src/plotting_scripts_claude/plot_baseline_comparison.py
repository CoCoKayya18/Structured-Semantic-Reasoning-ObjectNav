"""
plot_baseline_comparison.py  [REVISED]
========================================
Produces TWO separate figures (SR and SPL) instead of a side-by-side subplot.
- VLFM reference line removed (not justified as a special anchor vs DAgRL+OD).
- Category labels preserved as per thesis text (Imitation Learning / RL / Modular).
- Optional: uncomment the DAgRL+OD reference line if you want a top-baseline marker.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from plot_utils import apply_global_style, finalize_plot, MODE_COLORS, get_mode_order

BASELINES = [
    {"Method": "BC",        "SR": 5.4,  "SPL": 1.9,  "Category": "Imitation Learning"},
    {"Method": "DAgger",    "SR": 10.2, "SPL": 4.7,  "Category": "Imitation Learning"},
    {"Method": "BCRL",      "SR": 8.0,  "SPL": 2.8,  "Category": "RL"},
    {"Method": "RL",        "SR": 18.6, "SPL": 7.5,  "Category": "RL"},
    {"Method": "DAgRL",     "SR": 18.3, "SPL": 7.9,  "Category": "RL"},
    {"Method": "VLFM",      "SR": 35.2, "SPL": 19.6, "Category": "Modular"},
    {"Method": "DAgRL+OD",  "SR": 37.1, "SPL": 19.9, "Category": "Modular"},
]

CATEGORY_COLORS = {
    "Imitation Learning":     "#D9D9D9",
    "RL":                     "#C5C5C5",
    "Modular":                "#ABABAB",
    "Proposed (map_only)":    MODE_COLORS["map_only"],
    "Proposed (vision_only)": MODE_COLORS["vision_only"],
    "Proposed (hybrid)":      MODE_COLORS["hybrid"],
}


def load_proposed_results(base_dir):
    results = {}
    for mode in get_mode_order():
        mode_path = os.path.join(base_dir, mode)
        if not os.path.exists(mode_path):
            continue
        all_rows = []
        for root, _, files in os.walk(mode_path):
            if "metrics.csv" in files:
                try:
                    df = pd.read_csv(os.path.join(root, "metrics.csv"))
                    all_rows.append(df)
                except Exception:
                    pass
        if all_rows:
            master = pd.concat(all_rows, ignore_index=True)
            sr_col  = next((c for c in master.columns if c.lower() == "success"), None)
            spl_col = next((c for c in master.columns if c.lower() == "spl"), None)
            sr  = master[sr_col].mean()  * 100 if sr_col  else 0.0
            spl = master[spl_col].mean() * 100 if spl_col else 0.0
            results[mode] = {"SR": round(sr, 1), "SPL": round(spl, 1)}
    return results


def make_single_chart(df, metric, xlabel, output_path, legend_patches):
    apply_global_style()
    fig, ax = plt.subplots(figsize=(8, 7))

    df_sorted = df.sort_values(metric).reset_index(drop=True)
    colors = [CATEGORY_COLORS.get(c, "#999999") for c in df_sorted["Category"]]

    ax.barh(
        df_sorted["Method"],
        df_sorted[metric],
        color=colors,
        edgecolor="white",
        linewidth=0.5,
    )

    for i, (_, row) in enumerate(df_sorted.iterrows()):
        ax.text(
            row[metric] + 0.3, i,
            f"{row[metric]:.1f}",
            va="center", fontsize=9,
        )

    ax.set_xlabel(xlabel, fontweight="semibold")
    sns.despine(ax=ax)

    legend = fig.legend(
        handles=legend_patches,
        title="Method Category",
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=3,
        frameon=True,
        fontsize=8,
    )

    # Measure the legend height in figure coordinates and reserve that space
    fig.canvas.draw()
    legend_height = legend.get_window_extent(fig.canvas.get_renderer()).height / fig.bbox.height
    plt.subplots_adjust(bottom=legend_height + 0.1)  # Add some padding above the legend

    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.savefig(os.path.splitext(output_path)[0] + ".pdf", bbox_inches="tight")
    plt.close()


def run_baseline_comparison():
    base_dir = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/baseline_comparison"
    os.makedirs(output_dir, exist_ok=True)

    proposed = load_proposed_results(base_dir)

    rows = list(BASELINES)
    label_map = {
        "hybrid":      "Proposed (hybrid)",
        "map_only":    "Proposed (map_only)",
        "vision_only": "Proposed (vision_only)",
    }
    for mode, vals in proposed.items():
        rows.append({
            "Method":   label_map.get(mode, mode),
            "SR":       vals["SR"],
            "SPL":      vals["SPL"],
            "Category": label_map.get(mode, mode),
        })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(output_dir, "baseline_comparison_data.csv"), index=False)

    legend_patches = [
        mpatches.Patch(color=c, label=cat)
        for cat, c in CATEGORY_COLORS.items()
    ]

    make_single_chart(
        df, "SR", "Success Rate (%)",
        os.path.join(output_dir, "baseline_comparison_SR.png"),
        legend_patches,
    )
    make_single_chart(
        df, "SPL", "SPL (%)",
        os.path.join(output_dir, "baseline_comparison_SPL.png"),
        legend_patches,
    )

    print(f"SR and SPL charts saved separately to {output_dir}")


if __name__ == "__main__":
    run_baseline_comparison()