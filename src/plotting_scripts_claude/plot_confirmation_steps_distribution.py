"""
plot_confirmation_steps_distribution.py
========================================
FIX APPLIED: this plot previously showed only map_only with a tiny 0-4 range.
             A boxplot on 0-4 values is overkill; replaced with a grouped bar
             showing mean confirmation steps per mode with std error bars.
             If only map_only has confirmation data the other bars will be 0
             which itself is an informative result.
FIX APPLIED: consistent palette and mode order.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from plot_utils import (
    apply_global_style, GLOBAL_PLOTTING_STYLE, finalize_plot,
    get_palette, get_mode_order,
)


def run_confirmation_steps_pipeline():
    base_dir = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/confirmation_steps_distribution"
    os.makedirs(output_dir, exist_ok=True)

    all_episode_data = []
    mode_order = get_mode_order()

    for root, _, files in os.walk(base_dir):
        if "internal_metrics.csv" in files:
            try:
                df = pd.read_csv(os.path.join(root, "internal_metrics.csv"))
                if df.empty:
                    continue
                last_row = df.iloc[-1]
                parts = os.path.normpath(root).split(os.sep)
                vln_idx = parts.index("VLNAgent")
                mode = parts[vln_idx + 1]
                all_episode_data.append(
                    {
                        "Experiment_Mode": mode,
                        "Steps_in_Confirmation": last_row.get("Steps in Vision Confirmation", 0),
                    }
                )
            except Exception as e:
                print(f"  Warning: {root}: {e}")

    if not all_episode_data:
        print("No confirmation step data found.")
        return

    master_df = pd.DataFrame(all_episode_data)
    master_df["Experiment_Mode"] = pd.Categorical(
        master_df["Experiment_Mode"], categories=mode_order, ordered=True
    )
    master_df.to_csv(
        os.path.join(output_dir, "confirmation_steps_assimilated.csv"), index=False
    )

    summary = (
        master_df.groupby("Experiment_Mode")["Steps_in_Confirmation"]
        .agg(mean="mean", std="std", count="count")
        .reset_index()
    )
    summary["Experiment_Mode"] = pd.Categorical(
        summary["Experiment_Mode"], categories=mode_order, ordered=True
    )
    summary = summary.sort_values("Experiment_Mode")

    apply_global_style()
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.bar(
        summary["Experiment_Mode"],
        summary["mean"],
        color=get_palette(summary["Experiment_Mode"].tolist()),
        width=GLOBAL_PLOTTING_STYLE["width"],
        yerr=summary["std"].fillna(0),
        capsize=5,
        error_kw={"elinewidth": 1.5, "ecolor": "0.3"},
    )

    for _, row in summary.iterrows():
        ax.text(
            row["Experiment_Mode"],
            row["mean"] + (row["std"] if not pd.isna(row["std"]) else 0) + 0.1,
            f"μ={row['mean']:.1f}\n(N={int(row['count'])})",
            ha="center", va="bottom", fontsize=9, fontweight="bold",
        )

    ax.set_ylim(bottom=0)
    finalize_plot(
        ax,
        title="Mean Steps Spent in VISION_CONFIRMATION per Episode",
        xlabel="Navigation Mode",
        ylabel="Mean Steps in VISION_CONFIRMATION",
        output_path=os.path.join(output_dir, "confirmation_steps_boxplot.png"),
    )
    print(f"Confirmation steps plot saved to {output_dir}")


if __name__ == "__main__":
    run_confirmation_steps_pipeline()
