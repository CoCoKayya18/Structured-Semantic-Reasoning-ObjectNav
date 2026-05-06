"""
plot_spl_distribution.py
========================
KEPT: strip+box is the right chart type for SPL - the bimodal mass at 0 vs.
      high values for successes is the story and jitter shows it well.
FIX APPLIED: consistent palette and mode order.
FIX APPLIED: added median annotation so the reader does not have to squint.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from plot_utils import (
    apply_global_style, GLOBAL_PLOTTING_STYLE, finalize_plot,
    get_palette, get_mode_order,
)


def run_spl_pipeline():
    base_dir = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/spl_distribution"
    os.makedirs(output_dir, exist_ok=True)

    all_rows = []
    mode_order = get_mode_order()

    for mode in mode_order:
        mode_path = os.path.join(base_dir, mode)
        if not os.path.exists(mode_path):
            continue
        for root, _, files in os.walk(mode_path):
            if "metrics.csv" in files:
                try:
                    df = pd.read_csv(os.path.join(root, "metrics.csv"))
                    if "SPL" in df.columns:
                        df["Experiment_Mode"] = mode
                        all_rows.append(df[["Experiment_Mode", "SPL"]])
                except Exception as e:
                    print(f"  Warning: {root}: {e}")

    if not all_rows:
        print("No SPL data found.")
        return

    assimilated_df = pd.concat(all_rows, ignore_index=True)
    assimilated_df["Experiment_Mode"] = pd.Categorical(
        assimilated_df["Experiment_Mode"], categories=mode_order, ordered=True
    )
    assimilated_df.to_csv(os.path.join(output_dir, "spl_metrics_assimilated.csv"), index=False)

    apply_global_style()
    fig, ax = plt.subplots(figsize=(10, 6))

    sns.boxplot(
        data=assimilated_df,
        x="Experiment_Mode",
        y="SPL",
        hue="Experiment_Mode",
        palette=get_palette(mode_order),
        width=GLOBAL_PLOTTING_STYLE["width"],
        order=mode_order,
        hue_order=mode_order,
        legend=False,
        ax=ax,
    )
    sns.stripplot(
        data=assimilated_df,
        x="Experiment_Mode",
        y="SPL",
        color=".3",
        size=3,
        alpha=0.35,
        jitter=True,
        order=mode_order,
        ax=ax,
    )

    # Annotate medians
    for i, mode in enumerate(mode_order):
        med = assimilated_df.loc[assimilated_df["Experiment_Mode"] == mode, "SPL"].median()
        ax.text(i, med + 0.02, f"med={med:.2f}", ha="center", fontsize=9, color="black")

    ax.set_ylim(-0.05, 1.05)

    finalize_plot(
        ax,
        title="Path Efficiency (SPL) Distribution per Mode",
        xlabel="Navigation Configuration",
        ylabel="SPL (0–1)",
        output_path=os.path.join(output_dir, "spl_plot.png"),
    )
    print(f"SPL plot saved to {output_dir}")


if __name__ == "__main__":
    run_spl_pipeline()
