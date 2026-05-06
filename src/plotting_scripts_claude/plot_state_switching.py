"""
plot_state_switching.py
========================
FIX APPLIED: added log-scale y-axis. The hybrid IQR spans 15-495 which on a
             linear axis crushes map_only and vision_only to near-zero.
             Log scale makes all three distributions legible simultaneously.
FIX APPLIED: annotates median per mode so values are readable without hover.
FIX APPLIED: consistent palette and mode order.

NOTE: The extreme hybrid variance (up to 495 switches) is a genuine finding -
      it reflects the map/vision conflict causing rapid oscillation. The log
      scale communicates this without hiding the other modes.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from plot_utils import (
    apply_global_style, GLOBAL_PLOTTING_STYLE, finalize_plot,
    get_palette, get_mode_order, set_log_y,
)


def run_volatility_pipeline():
    base_dir = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/state_switching_analysis"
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
                        "State_Switches": last_row.get("State Switches", 0),
                    }
                )
            except Exception as e:
                print(f"  Warning: {root}: {e}")

    if not all_episode_data:
        print("No state-switch data found.")
        return

    master_df = pd.DataFrame(all_episode_data)
    # Add 1 before log so zero episodes do not become -inf
    master_df["State_Switches_log1p"] = master_df["State_Switches"] + 1
    master_df["Experiment_Mode"] = pd.Categorical(
        master_df["Experiment_Mode"], categories=mode_order, ordered=True
    )
    master_df.to_csv(
        os.path.join(output_dir, "state_switches_assimilated.csv"), index=False
    )

    apply_global_style()
    fig, ax = plt.subplots(figsize=(10, 6))

    sns.boxplot(
        data=master_df,
        x="Experiment_Mode",
        y="State_Switches",
        hue="Experiment_Mode",
        palette=get_palette(mode_order),
        width=GLOBAL_PLOTTING_STYLE["width"],
        order=mode_order,
        hue_order=mode_order,
        legend=False,
        flierprops=dict(marker="o", markersize=3, alpha=0.4),
        ax=ax,
    )
    sns.stripplot(
        data=master_df,
        x="Experiment_Mode",
        y="State_Switches",
        color=".3",
        size=3,
        alpha=0.3,
        jitter=True,
        order=mode_order,
        ax=ax,
    )

    # FIX: log scale so all three modes are visible
    set_log_y(ax)
    ax.set_ylabel("Number of State Switches per Episode (log scale)", fontweight="semibold")

    # Annotate medians
    for i, mode in enumerate(mode_order):
        med = master_df.loc[master_df["Experiment_Mode"] == mode, "State_Switches"].median()
        ax.text(i, med * 1.3, f"med={int(med)}", ha="center", fontsize=9)

    finalize_plot(
        ax,
        title="Behavioral Volatility: State Transitions per Episode",
        xlabel="Navigation Mode",
        ylabel="Number of State Switches per Episode (log scale)",
        output_path=os.path.join(output_dir, "behavioral_volatility_boxplot.png"),
    )
    print(f"Volatility plot saved to {output_dir}")


if __name__ == "__main__":
    run_volatility_pipeline()
