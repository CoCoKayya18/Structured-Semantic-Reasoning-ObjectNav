"""
plot_vision_loss_mean.py
FIX: All μ labels at same fixed height above tallest error bar.
FIX: Legend explaining μ.
FIX: map_only excluded from plot (no vision) with explicit note.
"""
import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import seaborn as sns
from plot_utils import apply_global_style, GLOBAL_PLOTTING_STYLE, finalize_plot, get_palette, get_mode_order

TEXTBOX_STYLE = dict(
    boxstyle="round,pad=0.35",
    facecolor="white",
    edgecolor="0.75",
    linewidth=0.8,
    alpha=0.9,
)

def run_vision_loss_mean():
    base_dir   = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/vision_target_loss_analysis"
    os.makedirs(output_dir, exist_ok=True)

    VISION_TARGET_STATES = {"VISION_TRACKING", "VISION_CONFIRMATION"}
    mode_order = get_mode_order()
    all_episode_data = []

    for root, _, files in os.walk(base_dir):
        if "internal_metrics.csv" in files:
            try:
                df = pd.read_csv(os.path.join(root, "internal_metrics.csv"))
                if df.empty:
                    continue
                parts   = os.path.normpath(root).split(os.sep)
                vln_idx = parts.index("VLNAgent")
                mode    = parts[vln_idx + 1]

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
        print("No vision loss data found."); return

    master_df = pd.DataFrame(all_episode_data)
    master_df["Experiment_Mode"] = pd.Categorical(
        master_df["Experiment_Mode"], categories=mode_order, ordered=True
    )
    master_df.to_csv(
        os.path.join(output_dir, "vision_loss_assimilated.csv"), index=False
    )

    # Exclude map_only — no vision states, mean is always 0
    plot_modes = [m for m in mode_order if m != "map_only"]

    mean_stats = (
        master_df[master_df["Experiment_Mode"].isin(plot_modes)]
        .groupby("Experiment_Mode", observed=True)["Vision_Losses"]
        .agg(mean="mean", std="std", count="count")
        .reset_index()
    )
    mean_stats["Experiment_Mode"] = pd.Categorical(
        mean_stats["Experiment_Mode"], categories=plot_modes, ordered=True
    )
    mean_stats = mean_stats.sort_values("Experiment_Mode")

    # Fixed label height: top of tallest error bar + margin
    # label_y = (mean_stats["mean"] + mean_stats["std"].fillna(0)).max() + 0.25
    label_y = (mean_stats["mean"] + mean_stats["std"].fillna(0)).max() + 0.4

    apply_global_style()
    palette = get_palette(mode_order)   # keep original palette so colours match other plots
    bar_colors = [palette[m] for m in mean_stats["Experiment_Mode"]]

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.bar(
        mean_stats["Experiment_Mode"],
        mean_stats["mean"],
        color=bar_colors,
        width=GLOBAL_PLOTTING_STYLE["width"],
        yerr=mean_stats["std"].fillna(0),
        capsize=5,
        error_kw={"elinewidth": 1.5, "ecolor": "0.4"},
    )

    # All labels at same height, never crossing error bar
    for _, row in mean_stats.iterrows():
        ax.text(
            row["Experiment_Mode"], label_y,
            f"μ = {row['mean']:.2f}",
            ha="center", va="bottom",
            fontsize=9, fontweight="bold",
            bbox=TEXTBOX_STYLE,
        )

    # Legend
    mu_entry = mlines.Line2D(
        [], [], color="none", marker="s",
        markerfacecolor="white", markeredgecolor="0.6",
        markersize=8, label="μ = episode mean"
    )
    ax.legend(handles=[mu_entry], loc="upper left", frameon=True, fontsize=9)

    # Note about map_only
    ax.text(
        0.99, 0.02,
        "map_only excluded:\nno vision states active",
        transform=ax.transAxes,
        ha="right", va="bottom", fontsize=8, color="0.5",
        style="italic",
    )

    ax.set_ylim(bottom=0, top=label_y + 0.6)

    finalize_plot(
        ax,
        "Mean Vision Target Losses per Episode",
        "Navigation Mode",
        "Mean Number of Vision Losses",
        output_path=os.path.join(output_dir, "vision_loss_mean.png"),
    )
    print("Vision loss mean plot saved.")

if __name__ == "__main__":
    run_vision_loss_mean()