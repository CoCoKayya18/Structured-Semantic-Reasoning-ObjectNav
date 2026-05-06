"""
plot_category_success.py
=========================
FIX APPLIED: shows all three modes side by side per category so the reader
             can see which categories map_only finds vs. vision_only finds.
FIX APPLIED: if a mode has 0 successes for a category, the bar is 0 height
             (that is informative, not an omission).
FIX APPLIED: consistent palette and mode order.
FIX APPLIED: x-tick labels rotated to prevent overlap.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from plot_utils import (
    apply_global_style, GLOBAL_PLOTTING_STYLE, finalize_plot,
    get_palette, get_mode_order,
)


def run_category_success_pipeline():
    base_dir = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/category_analysis"
    os.makedirs(output_dir, exist_ok=True)

    all_data = []
    mode_order = get_mode_order()

    for root, _, files in os.walk(base_dir):
        if "metrics.csv" in files:
            try:
                df = pd.read_csv(os.path.join(root, "metrics.csv"))
                if df.empty:
                    continue
                df.columns = [c.strip() for c in df.columns]
                success_col = next(
                    (c for c in df.columns if c.lower() == "success"), None
                )
                goal_col = next(
                    (c for c in df.columns
                     if "goal" in c.lower() and "object" in c.lower()),
                    None,
                )
                if success_col and goal_col:
                    parts = os.path.normpath(root).split(os.sep)
                    vln_idx = parts.index("VLNAgent")
                    mode = parts[vln_idx + 1]
                    df["Goal_Object"] = df[goal_col].astype(str).str.lower().str.strip()
                    df["Mode"] = mode
                    all_data.append(df[["Goal_Object", success_col, "Mode"]])
            except Exception as e:
                print(f"  Warning: {root}: {e}")

    if not all_data:
        print("No category data found.")
        return

    master_df = pd.concat(all_data, ignore_index=True)
    master_df.columns = [c if c != master_df.columns[1] else "Success"
                         for c in master_df.columns]

    # Use the success column name found above
    success_col_name = "Success"

    # Top 8 categories by total frequency
    top_cats = master_df["Goal_Object"].value_counts().nlargest(8).index.tolist()
    master_df = master_df[master_df["Goal_Object"].isin(top_cats)]

    # Complete the cross-product so missing mode+category shows 0
    all_combos = pd.MultiIndex.from_product(
        [mode_order, top_cats], names=["Mode", "Goal_Object"]
    )
    summary = (
        master_df.groupby(["Mode", "Goal_Object"])[success_col_name]
        .mean()
        .reindex(all_combos, fill_value=0)
        .reset_index()
    )
    summary["Success_Rate"] = summary[success_col_name] * 100
    summary["Mode"] = pd.Categorical(summary["Mode"], categories=mode_order, ordered=True)

    apply_global_style()
    fig, ax = plt.subplots(figsize=(13, 6))

    sns.barplot(
        data=summary,
        x="Goal_Object",
        y="Success_Rate",
        hue="Mode",
        hue_order=mode_order,
        palette=get_palette(mode_order),
        width=GLOBAL_PLOTTING_STYLE["width"],
        ax=ax,
    )

    ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right")
    ax.legend(title="Mode", frameon=True)
    ax.set_ylim(0, 110)

    finalize_plot(
        ax,
        title="Success Rate by Target Object Category",
        xlabel="Object Category",
        ylabel="Success Rate (%)",
        output_path=os.path.join(output_dir, "category_success_rate.png"),
    )
    print(f"Category success rate saved to {output_dir}")


if __name__ == "__main__":
    run_category_success_pipeline()
