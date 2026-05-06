"""
plot_vision_loss.py
====================
FIX APPLIED: merged the two separate plots (bar + histogram) into one figure 
             with two panels. The bar shows the mean, the histogram shows 
             the distribution - together they tell a complete story.
FIX APPLIED: map_only is included but naturally shows 0 losses (no vision) -
             that zero is itself informative as a contrast.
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

VISION_TARGET_STATES = {"VISION_TRACKING", "VISION_CONFIRMATION"}


def run_vision_loss_pipeline():
    base_dir = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/vision_target_loss_analysis"
    os.makedirs(output_dir, exist_ok=True)

    all_episode_data = []
    mode_order = get_mode_order()

    for root, _, files in os.walk(base_dir):
        if "internal_metrics.csv" in files:
            try:
                df = pd.read_csv(os.path.join(root, "internal_metrics.csv"))
                if df.empty:
                    continue
                parts = os.path.normpath(root).split(os.sep)
                vln_idx = parts.index("VLNAgent")
                mode = parts[vln_idx + 1]

                loss_count = 0
                if len(df) > 1:
                    df["Prev_State"] = df["Current State"].shift(1)
                    losses = df[
                        df["Prev_State"].isin(VISION_TARGET_STATES)
                        & ~df["Current State"].isin(VISION_TARGET_STATES)
                    ]
                    loss_count = len(losses)

                all_episode_data.append(
                    {"Experiment_Mode": mode, "Vision_Losses": loss_count}
                )
            except Exception as e:
                print(f"  Warning: {root}: {e}")

    if not all_episode_data:
        print("No vision loss data found.")
        return

    master_df = pd.DataFrame(all_episode_data)
    master_df["Experiment_Mode"] = pd.Categorical(
        master_df["Experiment_Mode"], categories=mode_order, ordered=True
    )
    master_df.to_csv(os.path.join(output_dir, "vision_loss_assimilated.csv"), index=False)

    mean_stats = (
        master_df.groupby("Experiment_Mode")["Vision_Losses"]
        .agg(mean="mean", std="std", count="count")
        .reset_index()
    )
    mean_stats["Experiment_Mode"] = pd.Categorical(
        mean_stats["Experiment_Mode"], categories=mode_order, ordered=True
    )
    mean_stats = mean_stats.sort_values("Experiment_Mode")

    apply_global_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    colors = get_palette(mode_order)
    w = GLOBAL_PLOTTING_STYLE["width"]

    # ---- Left: mean bar ----
    ax1.bar(
        mean_stats["Experiment_Mode"],
        mean_stats["mean"],
        color=colors,
        width=w,
        yerr=mean_stats["std"].fillna(0),
        capsize=5,
        error_kw={"elinewidth": 1.5, "ecolor": "0.3"},
    )
    for _, row in mean_stats.iterrows():
        ax1.text(
            row["Experiment_Mode"],
            row["mean"] + (row["std"] if not pd.isna(row["std"]) else 0) + 0.05,
            f"μ={row['mean']:.2f}",
            ha="center", va="bottom", fontsize=9, fontweight="bold",
        )
    ax1.set_ylim(bottom=0)
    finalize_plot(
        ax1,
        title="Mean Vision Target Losses per Episode",
        xlabel="Navigation Mode",
        ylabel="Mean Number of Vision Losses",
        output_path=None,
    )

    # ---- Right: count histogram (discrete, one bar per loss count) ----
    max_losses = int(master_df["Vision_Losses"].max())
    loss_counts = (
        master_df.groupby(["Experiment_Mode", "Vision_Losses"])
        .size()
        .reset_index(name="Episodes")
    )
    sns.barplot(
        data=loss_counts,
        x="Vision_Losses",
        y="Episodes",
        hue="Experiment_Mode",
        hue_order=mode_order,
        palette=colors,
        width=w,
        ax=ax2,
    )
    ax2.legend(title="Mode", frameon=True)
    finalize_plot(
        ax2,
        title="Distribution of Vision Target Losses",
        xlabel="Number of Vision Losses per Episode",
        ylabel="Number of Episodes",
        output_path=os.path.join(output_dir, "vision_loss_bar_chart.png"),
    )
    print(f"Vision loss plots saved to {output_dir}")


if __name__ == "__main__":
    run_vision_loss_pipeline()
