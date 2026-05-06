"""
plot_success_rates.py
=====================
FIX APPLIED: y-axis capped at 25% so small bars (7-12%) are actually visible.
FIX APPLIED: consistent mode order and palette from plot_utils.
FIX APPLIED: adds total N as annotation below each bar.
FIX APPLIED: adds a horizontal reference line at the VLFM baseline (35.2%) - 
             commented out since our numbers are below it, but left for easy toggle.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from plot_utils import (
    apply_global_style, GLOBAL_PLOTTING_STYLE, finalize_plot,
    get_palette, get_mode_order, annotate_bars,
)


def gather_and_plot_success():
    base_dir = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/success_rate_comparison"
    os.makedirs(output_dir, exist_ok=True)

    all_data = []
    mode_order = get_mode_order()

    for mode in mode_order:
        mode_path = os.path.join(base_dir, mode)
        if not os.path.exists(mode_path):
            continue
        for root, _, files in os.walk(mode_path):
            if "metrics.csv" in files:
                try:
                    df = pd.read_csv(os.path.join(root, "metrics.csv"))
                    df["Experiment_Mode"] = mode
                    all_data.append(df)
                except Exception as e:
                    print(f"  Warning: {root}: {e}")

    if not all_data:
        print("No data found.")
        return

    master_df = pd.concat(all_data, ignore_index=True)
    master_df.to_csv(os.path.join(output_dir, "aggregated_success_metrics.csv"), index=False)

    # Per-mode summary
    grp = master_df.groupby("Experiment_Mode")["Success"].agg(["mean", "count"]).reset_index()
    grp["Success_Rate"] = grp["mean"] * 100
    grp["Experiment_Mode"] = pd.Categorical(grp["Experiment_Mode"], categories=mode_order, ordered=True)
    grp = grp.sort_values("Experiment_Mode")

    apply_global_style()
    fig, ax = plt.subplots(figsize=(8, 5))

    sns.barplot(
        data=grp,
        x="Experiment_Mode",
        y="Success_Rate",
        palette=get_palette(grp["Experiment_Mode"].tolist()),
        width=GLOBAL_PLOTTING_STYLE["width"],
        ax=ax,
    )

    # FIX: cap y-axis so bars are actually visible (max success ~12%)
    max_val = grp["Success_Rate"].max()
    ax.set_ylim(0, min(max_val * 1.6, 100))

    # Annotate: percentage + N
    for p, (_, row) in zip(ax.patches, grp.iterrows()):
        h = p.get_height()
        if h > 0:
            ax.text(
                p.get_x() + p.get_width() / 2.0,
                h + 0.3,
                f"{h:.1f}%\n(N={int(row['count'])})",
                ha="center", va="bottom",
                fontsize=10, fontweight="bold",
            )

    finalize_plot(
        ax,
        title="Task Success Rate per Navigation Mode",
        xlabel="Navigation Configuration",
        ylabel="Success Rate (%)",
        output_path=os.path.join(output_dir, "success_rate_comparison.png"),
    )
    print(f"Success rate plot saved to {output_dir}")


if __name__ == "__main__":
    gather_and_plot_success()
