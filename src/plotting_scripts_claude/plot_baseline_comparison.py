"""
plot_baseline_comparison.py  [NEW PLOT]
========================================
Visualises Table 8 from the thesis: published OVON baselines vs. the three
proposed configurations, for both SR and SPL.

This is the KEY RQ2 visualisation - currently missing from the thesis as a figure.
A horizontal bar chart is used so the method names are readable without rotation.
The VLFM baseline (35.2% SR) is marked as a reference line since it is the most 
relevant modular comparison.

The proposed system's results are filled in from the actual metrics CSV files.
Baseline numbers are hardcoded from Table 8 (already published values).
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from plot_utils import apply_global_style, finalize_plot, MODE_COLORS, get_mode_order

# ---- Hardcoded published baselines (from Table 8 / OVON benchmark paper) ----
BASELINES = [
    {"Method": "BC",        "SR": 5.4,  "SPL": 1.9,  "Category": "Imitation Learning"},
    {"Method": "DAgger",    "SR": 10.2, "SPL": 4.7,  "Category": "Imitation Learning"},
    {"Method": "BCRL",      "SR": 8.0,  "SPL": 2.8,  "Category": "RL"},
    {"Method": "RL",        "SR": 18.6, "SPL": 7.5,  "Category": "RL"},
    {"Method": "DAgRL",     "SR": 18.3, "SPL": 7.9,  "Category": "RL"},
    {"Method": "VLFM",      "SR": 35.2, "SPL": 19.6, "Category": "Modular (trained)"},
    {"Method": "DAgRL+OD",  "SR": 37.1, "SPL": 19.9, "Category": "Modular (trained)"},
]

CATEGORY_COLORS = {
    "Imitation Learning":   "#D9D9D9",   # light grey pastel
    "RL":                   "#C5C5C5",   # slightly darker grey pastel
    "Modular (trained)":    "#ABABAB",   # medium grey pastel
    "Proposed (map_only)":  MODE_COLORS["map_only"],
    "Proposed (vision_only)": MODE_COLORS["vision_only"],
    "Proposed (hybrid)":    MODE_COLORS["hybrid"],
}


def load_proposed_results(base_dir):
    """Load SR and SPL from metrics CSVs for each mode."""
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


def run_baseline_comparison():
    base_dir = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/baseline_comparison"
    os.makedirs(output_dir, exist_ok=True)

    proposed = load_proposed_results(base_dir)

    # Build unified dataframe
    rows = list(BASELINES)
    label_map = {
        "hybrid":      "Proposed (hybrid)",
        "map_only":    "Proposed (map_only)",
        "vision_only": "Proposed (vision_only)",
    }
    for mode, vals in proposed.items():
        rows.append(
            {"Method": label_map.get(mode, mode),
             "SR":  vals["SR"],
             "SPL": vals["SPL"],
             "Category": label_map.get(mode, mode)}
        )

    df = pd.DataFrame(rows)
    df = df.sort_values("SR").reset_index(drop=True)
    df.to_csv(os.path.join(output_dir, "baseline_comparison_data.csv"), index=False)

    apply_global_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 7))

    for ax, metric, xlabel in [
        (ax1, "SR",  "Success Rate (%)"),
        (ax2, "SPL", "SPL (%)"),
    ]:
        df_sorted = df.sort_values(metric).reset_index(drop=True)
        colors = [CATEGORY_COLORS.get(c, "#999999") for c in df_sorted["Category"]]

        ax.barh(
            df_sorted["Method"],
            df_sorted[metric],
            color=colors,
            edgecolor="white",
            linewidth=0.5,
        )

        # Annotate values
        for i, (_, row) in enumerate(df_sorted.iterrows()):
            ax.text(
                row[metric] + 0.3, i,
                f"{row[metric]:.1f}",
                va="center", fontsize=9,
            )

        # VLFM reference line (most relevant modular baseline)
        vlfm_val = df_sorted.loc[df_sorted["Method"] == "VLFM", metric]
        if not vlfm_val.empty:
            ax.axvline(
                vlfm_val.values[0],
                color="#E63946", linestyle="--", linewidth=1.5,
                label=f"VLFM ({vlfm_val.values[0]:.1f}%)",
            )
            ax.legend(frameon=True, fontsize=9)

        ax.set_xlabel(xlabel, fontweight="semibold")
        sns.despine(ax=ax)

    # Shared legend for categories
    legend_patches = [
        mpatches.Patch(color=c, label=cat)
        for cat, c in CATEGORY_COLORS.items()
    ]
    fig.legend(
        handles=legend_patches,
        title="Method Category",
        loc="lower right",
        bbox_to_anchor=(0.99, 0.01),
        frameon=True,
        fontsize=8,
    )

    plt.tight_layout()
    out_path = os.path.join(output_dir, "baseline_comparison.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.savefig(os.path.splitext(out_path)[0] + ".pdf", bbox_inches="tight")
    plt.close()
    print(f"Baseline comparison chart saved to {output_dir}")


if __name__ == "__main__":
    run_baseline_comparison()
