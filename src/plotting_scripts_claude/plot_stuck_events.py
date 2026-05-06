"""
plot_stuck_events.py
====================
FIX APPLIED: replaced boxplot on near-binary data (almost all 0/1) with a
             simple percentage bar showing "% of episodes with >= 1 stuck event".
             A boxplot on this data collapses to a flat median line at 0.
FIX APPLIED: adds "% episodes with any stuck" label + raw N.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from plot_utils import (
    apply_global_style, GLOBAL_PLOTTING_STYLE, finalize_plot,
    get_palette, get_mode_order,
)


def run_stuck_events_pipeline():
    base_dir = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/stuck_events_analysis"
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
                        "Stuck_Events": last_row.get("Stuck events", 0),
                    }
                )
            except Exception as e:
                print(f"  Warning: {root}: {e}")

    if not all_episode_data:
        print("No stuck event data found.")
        return

    master_df = pd.DataFrame(all_episode_data)
    master_df.to_csv(os.path.join(output_dir, "stuck_events_assimilated.csv"), index=False)

    # Compute % episodes with >= 1 stuck event per mode
    summary = (
        master_df.groupby("Experiment_Mode")
        .apply(lambda g: pd.Series({
            "Pct_Any_Stuck": (g["Stuck_Events"] >= 1).mean() * 100,
            "Mean_Stuck":    g["Stuck_Events"].mean(),
            "N":             len(g),
        }))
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
        summary["Pct_Any_Stuck"],
        color=get_palette(summary["Experiment_Mode"].tolist()),
        width=GLOBAL_PLOTTING_STYLE["width"],
    )

    for _, row in summary.iterrows():
        ax.text(
            row["Experiment_Mode"],
            row["Pct_Any_Stuck"] + 1.0,
            f"{row['Pct_Any_Stuck']:.1f}%\n(μ={row['Mean_Stuck']:.2f}, N={int(row['N'])})",
            ha="center", va="bottom", fontsize=9, fontweight="bold",
        )

    ax.set_ylim(0, max(summary["Pct_Any_Stuck"].max() * 1.5, 20))
    finalize_plot(
        ax,
        title="Navigation Reliability: Episodes with At Least One Stuck Event",
        xlabel="Navigation Mode",
        ylabel="Episodes with ≥1 Stuck Event (%)",
        output_path=os.path.join(output_dir, "stuck_events_boxplot.png"),
    )
    print(f"Stuck events plot saved to {output_dir}")


if __name__ == "__main__":
    run_stuck_events_pipeline()
