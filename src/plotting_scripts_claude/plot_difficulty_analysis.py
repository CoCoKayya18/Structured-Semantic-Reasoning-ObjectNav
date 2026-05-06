"""
plot_difficulty_analysis.py
============================
NOTE: geodesic_distance_to_centroid is EXCLUDED per author's instruction 
      (self-computed, potentially error-prone). This script uses the benchmark-
      provided 'geodesic_start_to_goal' column instead (from Habitat/OVON).
      If that column is also unavailable, the script exits cleanly with an 
      informative message and the author should use a different difficulty proxy.

FIX APPLIED: uses only benchmark-provided distance columns (not self-computed).
FIX APPLIED: shows all three modes as a line plot with n= annotations.
FIX APPLIED: bins are wider (fewer bins) because n_per_bin is small.
FIX APPLIED: consistent palette and mode order.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from plot_utils import (
    apply_global_style, GLOBAL_PLOTTING_STYLE, finalize_plot,
    get_palette, get_mode_order, MODE_COLORS,
)

# Candidate benchmark-provided column names (do NOT add self-computed centroid distance)
DISTANCE_CANDIDATES = [
    "geodesic_distance",           # standard Habitat output
    "start_geodesic_distance",
    "Start_Geodesic_Distance",
    "initial_distance",
    "Initial_Distance",
    "Geodesic_Distance",
]


def run_difficulty_pipeline():
    base_dir = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/difficulty_analysis"
    os.makedirs(output_dir, exist_ok=True)

    all_data = []
    mode_order = get_mode_order()
    dist_col_used = None

    for root, _, files in os.walk(base_dir):
        if "metrics.csv" in files:
            try:
                df = pd.read_csv(os.path.join(root, "metrics.csv"))
                if df.empty:
                    continue
                df.columns = [c.strip() for c in df.columns]
                parts = os.path.normpath(root).split(os.sep)
                vln_idx = parts.index("VLNAgent")
                mode = parts[vln_idx + 1]

                success_col = next(
                    (c for c in df.columns if c.lower() == "success"), None
                )
                dist_col = next(
                    (c for c in df.columns if c in DISTANCE_CANDIDATES), None
                )

                if success_col and dist_col:
                    dist_col_used = dist_col
                    df["Mode"] = mode
                    df["Distance"] = pd.to_numeric(df[dist_col], errors="coerce")
                    df["Success"] = pd.to_numeric(df[success_col], errors="coerce")
                    all_data.append(df[["Mode", "Distance", "Success"]].dropna())
            except Exception as e:
                print(f"  Warning: {root}: {e}")

    if not all_data:
        print(
            "No benchmark-provided geodesic distance column found in metrics.csv.\n"
            "Checked columns: " + ", ".join(DISTANCE_CANDIDATES) + "\n"
            "Skipping difficulty analysis to avoid using self-computed values.\n"
            "If you have a reliable distance column, add it to DISTANCE_CANDIDATES."
        )
        return

    master_df = pd.concat(all_data, ignore_index=True)
    master_df["Mode"] = pd.Categorical(
        master_df["Mode"], categories=mode_order, ordered=True
    )
    master_df.to_csv(os.path.join(output_dir, "difficulty_data_assimilated.csv"), index=False)

    # Wider bins since N per bin is likely small
    bins   = [0, 5, 10, 20, 50, 9999]
    labels = ["0–5 m", "5–10 m", "10–20 m", "20–50 m", "50 m+"]
    master_df["Distance_Bin"] = pd.cut(
        master_df["Distance"], bins=bins, labels=labels, include_lowest=True
    )

    summary = (
        master_df.groupby(["Mode", "Distance_Bin"])["Success"]
        .agg(mean="mean", count="count")
        .reset_index()
    )
    summary["Success_Rate"] = summary["mean"] * 100

    apply_global_style()
    fig, ax = plt.subplots(figsize=(10, 6))

    for mode in mode_order:
        sub = summary[summary["Mode"] == mode].copy()
        if sub.empty:
            continue
        ax.plot(
            sub["Distance_Bin"].astype(str),
            sub["Success_Rate"],
            marker="o",
            linewidth=2.5,
            markersize=9,
            color=MODE_COLORS[mode],
            label=mode,
        )
        for _, row in sub.iterrows():
            if not pd.isna(row["Success_Rate"]):
                ax.annotate(
                    f"n={int(row['count'])}",
                    (str(row["Distance_Bin"]), row["Success_Rate"]),
                    textcoords="offset points",
                    xytext=(0, 10),
                    ha="center",
                    fontsize=8,
                    alpha=0.8,
                )

    ax.set_ylim(-5, 105)
    ax.legend(title="Mode", frameon=True)

    finalize_plot(
        ax,
        title=f"Success Rate vs. Start Distance ({dist_col_used})",
        xlabel="Start Distance Bin",
        ylabel="Success Rate (%)",
        output_path=os.path.join(output_dir, "success_vs_difficulty.png"),
    )
    print(f"Difficulty analysis saved to {output_dir}")


if __name__ == "__main__":
    run_difficulty_pipeline()
