"""
plot_vision_confirmation_entry.py
==================================
KEPT: dual-panel layout (entry frequency + cumulative steps) is informative.
FIX APPLIED: left panel changed from bar chart to lollipop (cleaner for 3 values).
FIX APPLIED: right panel keeps boxplot + strip but adds median annotation.
FIX APPLIED: left panel axis label clarified to "Avg. VISION_CONFIRMATION Entries".
FIX APPLIED: consistent palette and mode order across both panels.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from plot_utils import (
    apply_global_style, GLOBAL_PLOTTING_STYLE, finalize_plot,
    get_palette, get_mode_order,
)


def run_confirmation_analysis():
    base_dir = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/confirmation_analysis"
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

                df["_is_conf"] = df["Current State"] == "VISION_CONFIRMATION"
                df["_entry"] = df["_is_conf"] & (df["_is_conf"].shift(1, fill_value=False) == False)
                num_entries = int(df["_entry"].sum())
                total_conf_steps = int(df.iloc[-1].get("Steps in Vision Confirmation", 0))

                all_episode_data.append(
                    {
                        "Experiment_Mode": mode,
                        "Entry_Frequency": num_entries,
                        "Total_Confirmation_Steps": total_conf_steps,
                    }
                )
            except Exception as e:
                print(f"  Warning: {root}: {e}")

    if not all_episode_data:
        print("No confirmation data found.")
        return

    master_df = pd.DataFrame(all_episode_data)
    master_df["Experiment_Mode"] = pd.Categorical(
        master_df["Experiment_Mode"], categories=mode_order, ordered=True
    )
    master_df.to_csv(
        os.path.join(output_dir, "confirmation_metrics_assimilated.csv"), index=False
    )

    mean_entries = (
        master_df.groupby("Experiment_Mode")["Entry_Frequency"].mean().reset_index()
    )
    mean_entries["Experiment_Mode"] = pd.Categorical(
        mean_entries["Experiment_Mode"], categories=mode_order, ordered=True
    )
    mean_entries = mean_entries.sort_values("Experiment_Mode")

    apply_global_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    colors = get_palette(mode_order)
    w = GLOBAL_PLOTTING_STYLE["width"]

    # ---- Left: lollipop of mean entries ----
    for i, (_, row) in enumerate(mean_entries.iterrows()):
        ax1.plot([row["Experiment_Mode"], row["Experiment_Mode"]],
                 [0, row["Entry_Frequency"]], color=colors[i], linewidth=2)
        ax1.scatter(row["Experiment_Mode"], row["Entry_Frequency"],
                    color=colors[i], s=120, zorder=5)
        ax1.text(row["Experiment_Mode"], row["Entry_Frequency"] + 0.05,
                 f"{row['Entry_Frequency']:.2f}", ha="center", fontsize=10)
    ax1.set_ylim(bottom=0)
    finalize_plot(
        ax1,
        title="Avg. VISION_CONFIRMATION Entries per Episode",
        xlabel="Navigation Mode",
        ylabel="Avg. Number of State Entries",
        output_path=None,
    )

    # ---- Right: boxplot of cumulative steps in confirmation ----
    sns.boxplot(
        data=master_df,
        x="Experiment_Mode",
        y="Total_Confirmation_Steps",
        hue="Experiment_Mode",
        palette=colors,
        width=w,
        order=mode_order,
        hue_order=mode_order,
        legend=False,
        ax=ax2,
    )
    sns.stripplot(
        data=master_df,
        x="Experiment_Mode",
        y="Total_Confirmation_Steps",
        color=".3", size=3, alpha=0.35, jitter=True,
        order=mode_order, ax=ax2,
    )
    for i, mode in enumerate(mode_order):
        med = master_df.loc[
            master_df["Experiment_Mode"] == mode, "Total_Confirmation_Steps"
        ].median()
        ax2.text(i, med + 1, f"med={int(med)}", ha="center", fontsize=9)

    finalize_plot(
        ax2,
        title="Cumulative Steps in VISION_CONFIRMATION",
        xlabel="Navigation Mode",
        ylabel="Cumulative Steps",
        output_path=os.path.join(output_dir, "confirmation_behavior.png"),
    )
    print(f"Confirmation behavior saved to {output_dir}")


if __name__ == "__main__":
    run_confirmation_analysis()
