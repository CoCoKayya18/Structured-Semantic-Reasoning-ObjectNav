"""
plot_episode_spl_scatter.py  [NEW PLOT]
=========================================
Episode-level SPL scatter: x = episode length (steps), y = SPL,
colored by success/failure, faceted by mode.

This reveals:
  - Whether short episodes are more likely to succeed (efficiency signal)
  - Whether long episodes systematically fail (step-budget issue)
  - How the efficiency distribution differs per mode

NOTE: does NOT use geodesic distance (avoids self-computed values).
      Uses only logged episode steps and benchmark SPL.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from plot_utils import apply_global_style, finalize_plot, MODE_COLORS, get_mode_order


def run_episode_spl_scatter():
    base_dir = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/episode_spl_scatter"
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

                    success_col = next(
                        (c for c in df.columns if c.lower() == "success"), None
                    )
                    spl_col = next(
                        (c for c in df.columns if c.lower() == "spl"), None
                    )
                    step_col = next(
                        (c for c in df.columns if c.lower() in {"steps", "total_steps"}), None
                    )

                    if success_col and spl_col and step_col:
                        df["Experiment_Mode"] = mode
                        df["Success"] = pd.to_numeric(df[success_col], errors="coerce")
                        df["SPL"]     = pd.to_numeric(df[spl_col],     errors="coerce")
                        df["Steps"]   = pd.to_numeric(df[step_col],    errors="coerce")
                        all_rows.append(
                            df[["Experiment_Mode", "Success", "SPL", "Steps"]].dropna()
                        )
                except Exception as e:
                    print(f"  Warning: {root}: {e}")

    if not all_rows:
        print("No SPL/step data found for scatter plot.")
        return

    master_df = pd.concat(all_rows, ignore_index=True)
    master_df["Experiment_Mode"] = pd.Categorical(
        master_df["Experiment_Mode"], categories=mode_order, ordered=True
    )
    master_df["Outcome"] = master_df["Success"].apply(
        lambda x: "Success" if x > 0.5 else "Failure"
    )
    master_df.to_csv(
        os.path.join(output_dir, "episode_spl_scatter_data.csv"), index=False
    )

    apply_global_style()
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)

    for ax, mode in zip(axes, mode_order):
        sub = master_df[master_df["Experiment_Mode"] == mode]
        if sub.empty:
            ax.set_title(mode)
            continue

        success = sub[sub["Outcome"] == "Success"]
        failure = sub[sub["Outcome"] == "Failure"]

        ax.scatter(
            failure["Steps"], failure["SPL"],
            color="#AAAAAA", alpha=0.5, s=20, label="Failure", zorder=3,
        )
        ax.scatter(
            success["Steps"], success["SPL"],
            color=MODE_COLORS[mode], alpha=0.8, s=30, label="Success", zorder=4,
        )

        n_s = len(success)
        n_f = len(failure)
        ax.set_title(f"{mode}\nSuccess: {n_s}  Failure: {n_f}", fontsize=10)
        ax.set_xlabel("Episode Length (steps)")
        ax.set_ylim(-0.05, 1.05)

        if ax == axes[0]:
            ax.set_ylabel("SPL")
            ax.legend(loc="upper right", fontsize=8, frameon=True)

        sns.despine(ax=ax)

    plt.suptitle("Episode Length vs. SPL by Navigation Mode", fontweight="bold") \
        if False else None  # respects show_title = False

    plt.tight_layout()
    out_path = os.path.join(output_dir, "episode_spl_scatter.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.savefig(os.path.splitext(out_path)[0] + ".pdf", bbox_inches="tight")
    plt.close()
    print(f"Episode SPL scatter saved to {output_dir}")


if __name__ == "__main__":
    run_episode_spl_scatter()
