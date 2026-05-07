"""
plot_failure_proximity.py
==========================
KEPT: KDE/density of final distance-to-goal for failures is a strong diagnostic.
      It shows WHERE the agent gave up, not just that it failed.

FIX APPLIED: uses benchmark-provided DtG column only (NOT self-computed geodesic).
             The column is named 'DistanceToGoal' or similar from Habitat-Lab.
FIX APPLIED: consistent palette and mode order.
FIX APPLIED: added a vertical reference line at 1.0 m (the success threshold)
             so the reader immediately sees how many failures were "close misses".
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from plot_utils import (
    apply_global_style, finalize_plot, MODE_COLORS, get_mode_order,
)

# Only these column names are accepted (Habitat-Lab / OVON benchmark output)
DTG_CANDIDATES = [
    "DistanceToGoal",
    "Dist_to_Goal",
    "distance_to_goal",
    "Distance_To_Goal",
    "DtG",
    "dtg",
    "Final_Distance",
    "final_distance",
]

SUCCESS_THRESHOLD_M = 1.0


def run_failure_proximity_pipeline():
    base_dir = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/failure_proximity"
    os.makedirs(output_dir, exist_ok=True)

    all_rows = []
    mode_order = get_mode_order()
    dtg_col_used = None

    for mode in mode_order:
        mode_path = os.path.join(base_dir, mode)
        if not os.path.exists(mode_path):
            continue
        for root, _, files in os.walk(mode_path):
            if "metrics.csv" in files:
                try:
                    df = pd.read_csv(os.path.join(root, "metrics.csv"))
                    df.columns = [c.strip() for c in df.columns]

                    success_col = next(
                        (c for c in df.columns if c.lower() == "success"), None
                    )
                    dtg_col = next(
                        (c for c in df.columns if c in DTG_CANDIDATES), None
                    )

                    if success_col and dtg_col:
                        dtg_col_used = dtg_col
                        failures = df[df[success_col] < 0.5].copy()
                        failures["Experiment_Mode"] = mode
                        failures["DtG"] = pd.to_numeric(failures[dtg_col], errors="coerce")
                        all_rows.append(failures[["Experiment_Mode", "DtG"]].dropna())
                except Exception as e:
                    print(f"  Warning: {root}: {e}")

    if not all_rows:
        print(
            "No benchmark DtG column found in metrics.csv for failure proximity plot.\n"
            "Checked: " + ", ".join(DTG_CANDIDATES)
        )
        return

    master_df = pd.concat(all_rows, ignore_index=True)
    master_df["Experiment_Mode"] = pd.Categorical(
        master_df["Experiment_Mode"], categories=mode_order, ordered=True
    )
    master_df.to_csv(os.path.join(output_dir, "failure_proximity_assimilated.csv"), index=False)

    apply_global_style()
    fig, ax = plt.subplots(figsize=(10, 6))

    for mode in mode_order:
        sub = master_df[master_df["Experiment_Mode"] == mode]["DtG"]
        if sub.empty:
            continue
        sns.kdeplot(
            sub,
            ax=ax,
            color=MODE_COLORS[mode],
            linewidth=2.5,
            label=f"{mode} (N={len(sub)})",
            fill=True,
            alpha=0.12,
        )

    ax.axvline(
        SUCCESS_THRESHOLD_M,
        color="#E63946", linestyle="--", linewidth=1.8,
        label=f"Success threshold ({SUCCESS_THRESHOLD_M} m)",
    )
    ax.set_xlim(left=0)
    ax.legend(frameon=True)

    finalize_plot(
        ax,
        title="Final Distance to Goal at Failure (Failed Episodes Only)",
        xlabel="Final Distance to Goal (metres)",
        ylabel="Density of Failed Episodes",
        output_path=os.path.join(output_dir, "failure_proximity_histogram.png"),
    )
    print(f"Failure proximity plot saved to {output_dir}")


if __name__ == "__main__":
    run_failure_proximity_pipeline()
