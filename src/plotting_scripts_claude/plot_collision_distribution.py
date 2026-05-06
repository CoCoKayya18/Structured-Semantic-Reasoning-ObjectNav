"""
plot_collision_distribution.py
===============================
FIX APPLIED: replaced boxplot (95% zeros = flat line) with a mean-bar chart
             showing average collisions per mode. Much more readable.
FIX APPLIED: adds N as annotation and individual-point strip for transparency.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from plot_utils import (
    apply_global_style, GLOBAL_PLOTTING_STYLE, finalize_plot,
    get_palette, get_mode_order,
)


def run_collisions_pipeline():
    base_dir = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/collisions_distribution"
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
                    df.columns = [c.strip() for c in df.columns]
                    # Normalise column name
                    col = next(
                        (c for c in df.columns if c.lower() == "collisions"), None
                    )
                    if col:
                        df["Collisions"] = df[col]
                        df["Experiment_Mode"] = mode
                        all_rows.append(df[["Experiment_Mode", "Collisions"]])
                except Exception as e:
                    print(f"  Warning: {root}: {e}")

    if not all_rows:
        print("No collision data found.")
        return

    assimilated_df = pd.concat(all_rows, ignore_index=True)
    assimilated_df["Experiment_Mode"] = pd.Categorical(
        assimilated_df["Experiment_Mode"], categories=mode_order, ordered=True
    )
    assimilated_df.to_csv(
        os.path.join(output_dir, "collisions_metrics_assimilated.csv"), index=False
    )

    # Summary stats
    summary = (
        assimilated_df.groupby("Experiment_Mode")["Collisions"]
        .agg(mean="mean", std="std", count="count")
        .reset_index()
    )

    apply_global_style()
    fig, ax = plt.subplots(figsize=(8, 5))

    # Bar = mean, error bar = std
    ax.bar(
        summary["Experiment_Mode"],
        summary["mean"],
        color=get_palette(summary["Experiment_Mode"].tolist()),
        width=GLOBAL_PLOTTING_STYLE["width"],
        yerr=summary["std"],
        capsize=5,
        error_kw={"elinewidth": 1.5, "ecolor": "0.3"},
    )

    # Annotate mean + N
    for _, row in summary.iterrows():
        ax.text(
            row["Experiment_Mode"],
            row["mean"] + row["std"] + 0.05,
            f"μ={row['mean']:.2f}\n(N={int(row['count'])})",
            ha="center", va="bottom", fontsize=9, fontweight="bold",
        )

    # Overlay individual points for transparency
    for i, mode in enumerate(mode_order):
        vals = assimilated_df.loc[
            assimilated_df["Experiment_Mode"] == mode, "Collisions"
        ]
        ax.scatter(
            [i] * len(vals),
            vals,
            color="0.3",
            s=8,
            alpha=0.3,
            zorder=5,
        )

    ax.set_ylim(bottom=0)
    finalize_plot(
        ax,
        title="Safety Assessment: Mean Collisions per Mode",
        xlabel="Navigation Configuration",
        ylabel="Mean Number of Collisions",
        output_path=os.path.join(output_dir, "collisions_distribution.png"),
    )
    print(f"Collision plot saved to {output_dir}")


if __name__ == "__main__":
    run_collisions_pipeline()
