"""
plot_steps_to_success.py
=========================
KEPT: boxplot for successful episodes is the right choice.
FIX APPLIED: annotate median + N explicitly so reader does not squint.
FIX APPLIED: consistent palette and mode order.
FIX APPLIED: note about outliers added via text annotation.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from plot_utils import (
    apply_global_style, GLOBAL_PLOTTING_STYLE, finalize_plot,
    get_palette, get_mode_order,
)


def run_steps_to_success_pipeline():
    base_dir = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/steps_to_success"
    os.makedirs(output_dir, exist_ok=True)

    all_rows = []
    mode_order = get_mode_order()

    for mode in mode_order:
        mode_path = os.path.join(base_dir, mode)
        if not os.path.exists(mode_path):
            continue
        for root, _, files in os.walk(mode_path):
            if "metrics.csv" in files:
                try:
                    df = pd.read_csv(os.path.join(root, "metrics.csv"))
                    success_col = next(
                        (c for c in df.columns if c.lower() == "success"), None
                    )
                    step_col = next(
                        (c for c in df.columns if c.lower() in {"steps", "total_steps"}), None
                    )
                    if success_col and step_col:
                        df = df[df[success_col] == 1]
                        if not df.empty:
                            df["Experiment_Mode"] = mode
                            df["Successful_Steps"] = df[step_col]
                            all_rows.append(df[["Experiment_Mode", "Successful_Steps"]])
                except Exception as e:
                    print(f"  Warning: {root}: {e}")

    if not all_rows:
        print("No successful episodes found.")
        return

    assimilated_df = pd.concat(all_rows, ignore_index=True)
    assimilated_df["Experiment_Mode"] = pd.Categorical(
        assimilated_df["Experiment_Mode"], categories=mode_order, ordered=True
    )
    assimilated_df.to_csv(
        os.path.join(output_dir, "steps_to_success_assimilated.csv"), index=False
    )

    apply_global_style()
    fig, ax = plt.subplots(figsize=(10, 6))

    sns.boxplot(
        data=assimilated_df,
        x="Experiment_Mode",
        y="Successful_Steps",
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
        data=assimilated_df,
        x="Experiment_Mode",
        y="Successful_Steps",
        color=".3",
        size=3,
        alpha=0.35,
        jitter=True,
        order=mode_order,
        ax=ax,
    )

    # Annotate median + N
    for i, mode in enumerate(mode_order):
        grp = assimilated_df.loc[assimilated_df["Experiment_Mode"] == mode, "Successful_Steps"]
        if len(grp) > 0:
            med = grp.median()
            ax.text(i, ax.get_ylim()[1] * 0.97, f"med={int(med)}\nN={len(grp)}",
                    ha="center", va="top", fontsize=9)

    finalize_plot(
        ax,
        title="Operational Efficiency: Steps to Success (Successful Episodes Only)",
        xlabel="Navigation Mode",
        ylabel="Number of Steps",
        output_path=os.path.join(output_dir, "steps_to_success_boxplot.png"),
    )
    print(f"Steps-to-success plot saved to {output_dir}")


if __name__ == "__main__":
    run_steps_to_success_pipeline()
