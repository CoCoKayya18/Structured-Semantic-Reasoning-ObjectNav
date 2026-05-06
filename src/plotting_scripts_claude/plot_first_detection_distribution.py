"""
plot_first_detection_distribution.py
======================================
FIX APPLIED: replaced histogram (only ~6 episodes = near-empty) with a
             cumulative detection curve (ECDF-style). This is the standard
             "recall curve" format: x = step number, y = % of episodes where
             the goal was first detected by that step. Immediately interpretable.
FIX APPLIED: only includes vision_only and hybrid since map_only has no visual detection.
FIX APPLIED: consistent palette.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from plot_utils import (
    apply_global_style, finalize_plot, MODE_COLORS,
)

VISION_MODES = ["hybrid", "vision_only"]


def run_lvlm_detection_pipeline():
    base_dir = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/lvlm_detection_analysis"
    os.makedirs(output_dir, exist_ok=True)

    all_episode_data = []

    for root, _, files in os.walk(base_dir):
        if "internal_metrics.csv" in files:
            try:
                df = pd.read_csv(os.path.join(root, "internal_metrics.csv"))
                if df.empty:
                    continue
                parts = os.path.normpath(root).split(os.sep)
                vln_idx = parts.index("VLNAgent")
                mode = parts[vln_idx + 1]

                if mode not in VISION_MODES:
                    continue

                # First step where VISION_TRACKING is entered
                vt_rows = df[df["Current State"] == "VISION_TRACKING"]
                if vt_rows.empty:
                    continue

                first_step = int(vt_rows.iloc[0]["Current step"])
                total_steps = int(df.iloc[-1]["Current step"])
                all_episode_data.append(
                    {
                        "Experiment_Mode": mode,
                        "Detection_Step": first_step,
                        "Total_Steps": total_steps,
                    }
                )
            except Exception as e:
                print(f"  Warning: {root}: {e}")

    if not all_episode_data:
        print("No detection events found for vision modes.")
        return

    master_df = pd.DataFrame(all_episode_data)
    master_df.to_csv(
        os.path.join(output_dir, "lvlm_detection_assimilated.csv"), index=False
    )

    apply_global_style()
    fig, ax = plt.subplots(figsize=(10, 6))

    max_step = master_df["Detection_Step"].max()
    steps = np.arange(0, max_step + 10, 1)

    for mode in VISION_MODES:
        sub = master_df[master_df["Experiment_Mode"] == mode]["Detection_Step"].sort_values()
        if sub.empty:
            continue
        n = len(sub)
        # ECDF: fraction of episodes detected by step x
        ecdf_y = np.array([(sub <= s).sum() / n * 100 for s in steps])
        ax.plot(
            steps, ecdf_y,
            color=MODE_COLORS[mode],
            linewidth=2.5,
            label=mode,
        )
        ax.fill_between(steps, ecdf_y, alpha=0.1, color=MODE_COLORS[mode])

    ax.set_xlim(left=0)
    ax.set_ylim(0, 105)
    ax.axhline(50, color="0.6", linestyle="--", linewidth=1, label="50% detected")
    ax.legend(title="Mode", frameon=True)

    finalize_plot(
        ax,
        title="Cumulative Goal Detection Rate by Step (Vision Modes Only)",
        xlabel="Episode Step Number",
        ylabel="% of Episodes with Goal Detected by This Step",
        output_path=os.path.join(output_dir, "lvlm_detection_histogram.png"),
    )
    print(f"Detection ECDF saved to {output_dir}")


if __name__ == "__main__":
    run_lvlm_detection_pipeline()
