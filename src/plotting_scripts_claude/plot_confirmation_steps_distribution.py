"""
plot_confirmation_steps_distribution.py
FIX: Textboxes moved to bottom-right outside the boxplot area.
FIX: Legend added defining med, IQR, and % of episodes.
"""
import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import seaborn as sns
from plot_utils import apply_global_style, GLOBAL_PLOTTING_STYLE, finalize_plot, get_palette, get_mode_order

def run_confirmation_steps_pipeline():
    base_dir   = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/confirmation_steps_distribution"
    os.makedirs(output_dir, exist_ok=True)

    mode_order = get_mode_order()
    all_episode_data = []

    for root, _, files in os.walk(base_dir):
        if "internal_metrics.csv" in files:
            try:
                df = pd.read_csv(os.path.join(root, "internal_metrics.csv"))
                if df.empty:
                    continue
                last_row = df.iloc[-1]
                parts    = os.path.normpath(root).split(os.sep)
                vln_idx  = parts.index("VLNAgent")
                mode     = parts[vln_idx + 1]
                all_episode_data.append({
                    "Experiment_Mode":       mode,
                    "Steps_in_Confirmation": last_row.get("Steps in Vision Confirmation", 0),
                })
            except Exception as e:
                print(f"  Warning: {root}: {e}")

    if not all_episode_data:
        print("No confirmation step data."); return

    master_df = pd.DataFrame(all_episode_data)
    master_df["Experiment_Mode"] = pd.Categorical(
        master_df["Experiment_Mode"], categories=mode_order, ordered=True
    )
    master_df.to_csv(
        os.path.join(output_dir, "confirmation_steps_assimilated.csv"), index=False
    )

    active_df = master_df[master_df["Steps_in_Confirmation"] > 0].copy()

    apply_global_style()
    palette      = get_palette(mode_order)
    palette_dict = dict(zip(mode_order, palette))

    fig, ax = plt.subplots(figsize=(8, 6))   # extra height for annotation row below

    sns.boxplot(
        data=active_df,
        x="Experiment_Mode", y="Steps_in_Confirmation",
        hue="Experiment_Mode",
        palette=palette,
        width=GLOBAL_PLOTTING_STYLE["width"] + 0.1,
        order=mode_order, hue_order=mode_order,
        legend=False,
        flierprops=dict(marker="o", markersize=3, alpha=0.4),
        linewidth=1.5, ax=ax,
    )

    # --- Collect stats for all modes ---
    stats = []
    for mode in mode_order:
        total    = len(master_df[master_df["Experiment_Mode"] == mode])
        active   = active_df[active_df["Experiment_Mode"] == mode]["Steps_in_Confirmation"]
        n_active = len(active)
        if n_active == 0:
            stats.append(None)
            continue
        stats.append({
            "pct": 100 * n_active / total,
            "med": int(active.median()),
            "q1":  int(active.quantile(0.25)),
            "q3":  int(active.quantile(0.75)),
        })

    # --- Place one textbox per mode below the plot using axes coordinates ---
    # x positions in axes coords: evenly spaced across three modes
    x_positions = [1/6, 3/6, 5/6]
    y_pos = -0.32   # below the x-axis in axes coordinates

    for x_ax, s, mode in zip(x_positions, stats, mode_order):
        if s is None:
            label = "No entries"
        else:
            label = (
                f"{s['pct']:.1f}% of episodes\n"
                f"med={s['med']}, IQR: {s['q1']}–{s['q3']}"
            )
        ax.text(
            x_ax, y_pos, label,
            transform=ax.transAxes,
            ha="center", va="top",
            fontsize=8,
            bbox=dict(boxstyle="round,pad=0.35", facecolor=palette_dict[mode],
                      edgecolor="0.75", alpha=0.4),
        )

    # --- Legend defining terms ---
    legend_entries = [
        mlines.Line2D([], [], color="none", label="med  = median steps in confirmation"),
        mlines.Line2D([], [], color="none", label="IQR  = interquartile range (Q1–Q3)"),
        mlines.Line2D([], [], color="none", label="% of episodes = share that entered state"),
    ]
    ax.legend(
        handles=legend_entries,
        loc="upper right",
        frameon=True,
        fontsize=8,
        handlelength=0,   # hide the line markers, text only
    )

    ax.set_ylim(bottom=0)

    # Reserve space at bottom for the annotation row
    plt.subplots_adjust(bottom=0.28)

    finalize_plot(
        ax,
        "Steps in VISION_CONFIRMATION\n(Episodes with ≥1 Entry Only)",
        "Navigation Mode",
        "Cumulative Steps in\nVISION_CONFIRMATION",
        output_path=os.path.join(output_dir, "confirmation_steps_boxplot.png"),
    )
    print("Confirmation steps saved.")

if __name__ == "__main__":
    run_confirmation_steps_pipeline()