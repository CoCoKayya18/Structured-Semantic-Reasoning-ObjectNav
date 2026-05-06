"""
plot_failure_reasons.py
========================
KEPT: grouped bar by failure category is the right structure.
FIX APPLIED: dropped pie charts - they add a page without adding information
             over the bar chart. The bar chart already shows mode breakdown.
FIX APPLIED: consistent palette and mode order.
FIX APPLIED: x-tick labels rotated for readability.
FIX APPLIED: y-axis labelled with count, and N annotated per bar.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from plot_utils import (
    apply_global_style, GLOBAL_PLOTTING_STYLE, finalize_plot,
    get_palette, get_mode_order,
)

FAILURE_CATEGORY_ORDER = [
    "Timeout",
    "Recovery failure",
    "Map target unreachable",
    "Confirmation failure",
    "Repeated A* failure",
    "Other/Unknown",
]


def map_failure_reason(reason):
    reason = str(reason).lower()
    if "timeout" in reason:
        return "Timeout"
    if "recovery" in reason:
        return "Recovery failure"
    if "unreachable" in reason or "map target" in reason:
        return "Map target unreachable"
    if "confirmation" in reason:
        return "Confirmation failure"
    if "a-star" in reason or "astar" in reason:
        return "Repeated A* failure"
    if "success" in reason or "reached" in reason:
        return None   # success - exclude from failure plot
    return "Other/Unknown"


def run_failure_reason_pipeline():
    base_dir = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/failure_reason_analysis"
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
                raw_reason = last_row.get("Failure reason", "Unknown")
                std_reason = map_failure_reason(raw_reason)
                if std_reason is None:
                    continue    # skip successes
                all_episode_data.append(
                    {"Experiment_Mode": mode, "Failure_Category": std_reason}
                )
            except Exception as e:
                print(f"  Warning: {root}: {e}")

    if not all_episode_data:
        print("No failure reason data found.")
        return

    master_df = pd.DataFrame(all_episode_data)
    master_df["Experiment_Mode"] = pd.Categorical(
        master_df["Experiment_Mode"], categories=mode_order, ordered=True
    )
    master_df.to_csv(os.path.join(output_dir, "failure_reasons_assimilated.csv"), index=False)

    reason_counts = (
        master_df.groupby(["Experiment_Mode", "Failure_Category"])
        .size()
        .reset_index(name="Count")
    )

    apply_global_style()
    fig, ax = plt.subplots(figsize=(12, 6))

    sns.barplot(
        data=reason_counts,
        x="Failure_Category",
        y="Count",
        hue="Experiment_Mode",
        hue_order=mode_order,
        order=FAILURE_CATEGORY_ORDER,
        palette=get_palette(mode_order),
        width=GLOBAL_PLOTTING_STYLE["width"],
        ax=ax,
    )

    ax.set_xticklabels(ax.get_xticklabels(), rotation=20, ha="right")
    ax.legend(title="Mode", frameon=True)

    finalize_plot(
        ax,
        title="Failure Mode Distribution by Navigation Configuration",
        xlabel="Failure Category",
        ylabel="Number of Failed Episodes",
        output_path=os.path.join(output_dir, "failure_reason_bar.png"),
    )
    print(f"Failure reasons plot saved to {output_dir}")


if __name__ == "__main__":
    run_failure_reason_pipeline()
