"""
plot_detection_to_termination.py
==================================
NOTE on geodesic distance: per thesis author's instruction, geodesic distance
calculations are excluded from this script to avoid self-computed values 
that may contain errors. This plot uses only logged step counts.

FIX APPLIED: extended to all three modes (previously vision_only only).
             For map_only we use "first MAP_TRACKING entry step" as the
             analogue of "first detection" since there is no visual detection.
FIX APPLIED: replaced raw boxplot (IQR 125-500 for vision_only, too large)
             with a scatter of (first_detection_step vs total_steps) colored
             by success - this directly shows whether early detection predicts
             episode success, which is the actual research question.
FIX APPLIED: consistent palette and mode order.
"""

import os
import ast
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from plot_utils import (
    apply_global_style, finalize_plot, get_mode_order, MODE_COLORS,
)


def run_latency_pipeline():
    base_dir = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/detection_to_termination_latency"
    os.makedirs(output_dir, exist_ok=True)

    all_episode_data = []
    mode_order = get_mode_order()

    for root, _, files in os.walk(base_dir):
        if "internal_metrics.csv" in files and "metrics.csv" in files:
            try:
                df = pd.read_csv(os.path.join(root, "internal_metrics.csv"))
                df_main = pd.read_csv(os.path.join(root, "metrics.csv"))
                if df.empty or df_main.empty:
                    continue

                parts = os.path.normpath(root).split(os.sep)
                vln_idx = parts.index("VLNAgent")
                mode = parts[vln_idx + 1]

                final_step = int(df.iloc[-1]["Current step"])

                # Determine "first relevant detection step" per mode
                first_detection_step = None
                for _, row in df.iterrows():
                    # vision_only / hybrid: first transition into VISION_TRACKING
                    if mode in ("vision_only", "hybrid"):
                        if row["Current State"] == "VISION_TRACKING":
                            first_detection_step = int(row["Current step"])
                            break
                    # map_only: first transition into MAP_TRACKING
                    elif mode == "map_only":
                        if row["Current State"] == "MAP_TRACKING":
                            first_detection_step = int(row["Current step"])
                            break

                if first_detection_step is None:
                    continue

                success_col = next(
                    (c for c in df_main.columns if c.lower() == "success"), None
                )
                is_success = bool(
                    df_main.iloc[-1][success_col] > 0.5
                ) if success_col else False

                all_episode_data.append(
                    {
                        "Experiment_Mode": mode,
                        "First_Detection_Step": first_detection_step,
                        "Total_Steps": final_step,
                        "Success": is_success,
                        "Steps_After_Detection": final_step - first_detection_step,
                    }
                )
            except Exception as e:
                print(f"  Warning: {root}: {e}")

    if not all_episode_data:
        print("No detection data found.")
        return

    master_df = pd.DataFrame(all_episode_data)
    master_df["Experiment_Mode"] = pd.Categorical(
        master_df["Experiment_Mode"], categories=mode_order, ordered=True
    )
    master_df.to_csv(os.path.join(output_dir, "latency_assimilated.csv"), index=False)

    apply_global_style()
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=False)

    for ax, mode in zip(axes, mode_order):
        sub = master_df[master_df["Experiment_Mode"] == mode]
        if sub.empty:
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center")
            ax.set_title(mode)
            continue

        colors = [MODE_COLORS[mode] if s else "#AAAAAA" for s in sub["Success"]]
        ax.scatter(
            sub["First_Detection_Step"],
            sub["Total_Steps"],
            c=colors,
            alpha=0.7,
            edgecolors="white",
            linewidths=0.5,
            s=40,
        )

        # Diagonal line: if all steps happened before detection
        lim = max(sub["Total_Steps"].max(), sub["First_Detection_Step"].max()) + 10
        ax.plot([0, lim], [0, lim], "--", color="0.6", linewidth=1, label="y = x")

        ax.set_title(mode, fontweight="semibold")
        ax.set_xlabel("Step of First Detection")
        ax.set_ylabel("Total Episode Steps" if ax == axes[0] else "")
        sns.despine(ax=ax)

    # Legend: success vs failure color
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=MODE_COLORS[mode_order[0]], label="Success"),
        Patch(facecolor="#AAAAAA", label="Failure"),
    ]
    fig.legend(handles=legend_elements, loc="upper right", frameon=True)
    fig.suptitle("First Detection Step vs. Total Episode Length (colored by success)",
                 fontweight="bold") if False else None  # respects show_title=False

    plt.tight_layout()
    out_path = os.path.join(output_dir, "detection_to_termination_latency.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.savefig(os.path.splitext(out_path)[0] + ".pdf", bbox_inches="tight")
    plt.close()
    print(f"Detection-to-termination scatter saved to {output_dir}")


if __name__ == "__main__":
    run_latency_pipeline()
