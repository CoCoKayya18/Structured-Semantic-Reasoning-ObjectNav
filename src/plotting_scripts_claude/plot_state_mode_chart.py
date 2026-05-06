"""
plot_state_mode_chart.py
=========================
KEPT: stacked bar is the right chart type for showing the operational footprint.
FIX APPLIED: use a hand-picked qualitative color palette for the 6 states 
             (distinct from the mode palette which is reserved for mode identity).
FIX APPLIED: rotated x-tick labels slightly for readability.
FIX APPLIED: legend moved outside so it does not overlap bars.
FIX APPLIED: consistent mode order on x-axis.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from plot_utils import (
    apply_global_style, GLOBAL_PLOTTING_STYLE, finalize_plot,
    get_mode_order,
)

# Distinct qualitative colors for the 6 internal states
STATE_COLORS = {
    "Initialization":       "#7FC97F",
    "Map Tracking":         "#BEAED4",
    "Vision Tracking":      "#FDC086",
    "Vision Confirmation":  "#FFFF99",
    "Recovery":             "#386CB0",
    "Vision Exploration":   "#F0027F",
}

STATE_COLS = [
    "Steps in Initialization",
    "Steps in Map Tracking",
    "Steps in Vision Tracking",
    "Steps in Vision Confirmation",
    "Steps in Recovery",
    "Steps in Vision Exploration",
]
STATE_LABELS = [c.replace("Steps in ", "") for c in STATE_COLS]


def run_internal_state_pipeline():
    base_dir = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/internal_state_analysis"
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
                entry = {"Experiment_Mode": mode}
                for col in STATE_COLS:
                    entry[col] = last_row.get(col, 0)
                all_episode_data.append(entry)
            except Exception as e:
                print(f"  Warning: {root}: {e}")

    if not all_episode_data:
        print("No internal metrics found.")
        return

    master_df = pd.DataFrame(all_episode_data)
    mode_summary = master_df.groupby("Experiment_Mode")[STATE_COLS].mean()
    # Reorder rows
    mode_summary = mode_summary.reindex([m for m in mode_order if m in mode_summary.index])
    mode_summary.columns = STATE_LABELS

    # Convert to percentage
    mode_pct = mode_summary.div(mode_summary.sum(axis=1), axis=0) * 100

    apply_global_style()
    fig, ax = plt.subplots(figsize=(10, 6))

    bottom = pd.Series([0.0] * len(mode_pct), index=mode_pct.index)
    colors = [STATE_COLORS.get(s, "#AAAAAA") for s in STATE_LABELS]

    for label, color in zip(STATE_LABELS, colors):
        ax.bar(
            mode_pct.index,
            mode_pct[label],
            bottom=bottom,
            label=label,
            color=color,
            width=GLOBAL_PLOTTING_STYLE["width"],
            edgecolor="white",
            linewidth=0.8,
        )
        bottom += mode_pct[label]

    ax.set_ylim(0, 105)
    ax.legend(
        title="Navigation State",
        bbox_to_anchor=(1.01, 1),
        loc="upper left",
        frameon=True,
        fontsize=9,
    )

    finalize_plot(
        ax,
        title="Operational Footprint: Share of Steps per Navigation State",
        xlabel="Experiment Mode",
        ylabel="Percentage of Total Steps (%)",
        output_path=os.path.join(output_dir, "internal_states_stacked_bar.png"),
    )
    print(f"Internal states stacked bar saved to {output_dir}")


if __name__ == "__main__":
    run_internal_state_pipeline()
