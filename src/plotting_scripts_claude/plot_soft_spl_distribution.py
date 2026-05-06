"""
plot_soft_spl_distribution.py
==============================
KEPT: violin is correct here because SoftSPL is continuous and partial-credit
      distribution shape matters.
FIX APPLIED: y-axis clipped to [0, 1] - SoftSPL cannot be negative.
             The original went to -0.2 due to KDE overflow artifact.
FIX APPLIED: consistent palette and mode order.
FIX APPLIED: added mean annotation per violin.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from plot_utils import (
    apply_global_style, GLOBAL_PLOTTING_STYLE, finalize_plot,
    get_palette, get_mode_order,
)


def run_softspl_pipeline():
    base_dir = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/softspl_distribution"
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
                    col = next((c for c in df.columns if "soft" in c.lower() and "spl" in c.lower()), None)
                    if col:
                        df["Soft_SPL"] = df[col]
                        df["Experiment_Mode"] = mode
                        all_rows.append(df[["Experiment_Mode", "Soft_SPL"]])
                except Exception as e:
                    print(f"  Warning: {root}: {e}")

    if not all_rows:
        print("No SoftSPL data found.")
        return

    assimilated_df = pd.concat(all_rows, ignore_index=True)
    # FIX: clip to valid range [0, 1]
    assimilated_df["Soft_SPL"] = assimilated_df["Soft_SPL"].clip(lower=0.0, upper=1.0)
    assimilated_df["Experiment_Mode"] = pd.Categorical(
        assimilated_df["Experiment_Mode"], categories=mode_order, ordered=True
    )
    assimilated_df.to_csv(os.path.join(output_dir, "softspl_metrics_assimilated.csv"), index=False)

    apply_global_style()
    fig, ax = plt.subplots(figsize=(10, 6))

    sns.violinplot(
        data=assimilated_df,
        x="Experiment_Mode",
        y="Soft_SPL",
        hue="Experiment_Mode",
        palette=get_palette(mode_order),
        inner="quart",
        cut=0,          # FIX: prevents KDE extending below 0
        order=mode_order,
        hue_order=mode_order,
        legend=False,
        ax=ax,
    )
    sns.stripplot(
        data=assimilated_df,
        x="Experiment_Mode",
        y="Soft_SPL",
        color=".3",
        size=2.5,
        alpha=0.25,
        jitter=True,
        order=mode_order,
        ax=ax,
    )

    # Annotate means
    for i, mode in enumerate(mode_order):
        mean_val = assimilated_df.loc[assimilated_df["Experiment_Mode"] == mode, "Soft_SPL"].mean()
        ax.text(i, mean_val + 0.03, f"μ={mean_val:.3f}", ha="center", fontsize=9)

    ax.set_ylim(-0.02, 1.05)

    finalize_plot(
        ax,
        title="Partial Progress (SoftSPL) Distribution per Mode",
        xlabel="Navigation Configuration",
        ylabel="SoftSPL (0–1)",
        output_path=os.path.join(output_dir, "softspl_plot.png"),
    )
    print(f"SoftSPL plot saved to {output_dir}")


if __name__ == "__main__":
    run_softspl_pipeline()
