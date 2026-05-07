"""
plot_collision_distribution.py
"""
import os
import pandas as pd
import matplotlib.pyplot as plt
from plot_utils import apply_global_style, GLOBAL_PLOTTING_STYLE, finalize_plot, get_palette, get_mode_order

TEXTBOX_STYLE = dict(
    boxstyle="round,pad=0.35",
    facecolor="white",
    edgecolor="0.75",
    linewidth=0.8,
    alpha=0.9,
)

def run_collisions_pipeline():
    base_dir   = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/collisions_distribution"
    os.makedirs(output_dir, exist_ok=True)

    mode_order = get_mode_order()
    all_rows   = []

    for mode in mode_order:
        mode_path = os.path.join(base_dir, mode)
        if not os.path.exists(mode_path):
            continue
        for root, _, files in os.walk(mode_path):
            if "metrics.csv" in files:
                try:
                    df = pd.read_csv(os.path.join(root, "metrics.csv"))
                    df.columns = [c.strip() for c in df.columns]
                    col = next((c for c in df.columns if c.lower() == "collisions"), None)
                    if col:
                        df["Collisions"]      = pd.to_numeric(df[col], errors="coerce")
                        df["Experiment_Mode"] = mode
                        all_rows.append(df[["Experiment_Mode", "Collisions"]])
                except Exception:
                    pass

    if not all_rows:
        return

    assimilated_df = pd.concat(all_rows, ignore_index=True)
    assimilated_df["Experiment_Mode"] = pd.Categorical(
        assimilated_df["Experiment_Mode"], categories=mode_order, ordered=True
    )

    csv_path = os.path.join(output_dir, "collisions_assimilated.csv")
    assimilated_df.to_csv(csv_path, index=False)

    # # Diagnostic log
    # log_lines = ["\n=== Collision episode counts ==="]
    # for mode in mode_order:
    #     sub     = assimilated_df[assimilated_df["Experiment_Mode"] == mode]["Collisions"]
    #     n_total = len(sub)
    #     n_valid = sub.notna().sum()
    #     n_nan   = sub.isna().sum()
    #     log_lines.append(
    #         f"  {mode:<14}  total rows={n_total:4d}  valid={n_valid:4d}  NaN={n_nan}"
    #     )
    # log_text = "\n".join(log_lines)
    # with open(os.path.join(output_dir, "collision_episode_counts.txt"), "w") as f:
    #     f.write(log_text)
    # print(log_text)

    summary = (assimilated_df.groupby("Experiment_Mode", observed=True)["Collisions"]
               .agg(mean="mean", std="std", count="count")
               .reset_index())
    summary["Experiment_Mode"] = pd.Categorical(
        summary["Experiment_Mode"], categories=mode_order, ordered=True
    )
    summary = summary.sort_values("Experiment_Mode")

    apply_global_style()
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.bar(
        summary["Experiment_Mode"], summary["mean"],
        color=get_palette(summary["Experiment_Mode"].tolist()),
        width=GLOBAL_PLOTTING_STYLE["width"],
        yerr=summary["std"], capsize=6,
        error_kw={"elinewidth": 1.5, "ecolor": "0.4"},
    )

    for _, row in summary.iterrows():
        top  = row["mean"] + (row["std"] if not pd.isna(row["std"]) else 0)
        label = f"μ = {row['mean']:.2f}\nN = {int(row['count'])}"
        ax.text(
            row["Experiment_Mode"], top + 0.02,
            label,
            ha="center", va="bottom",
            fontsize=9, fontweight="bold",
            bbox=TEXTBOX_STYLE,
        )

    ax.set_ylim(bottom=0)
    finalize_plot(
        ax,
        "Safety Assessment: Mean Collisions per Episode",
        "Navigation Configuration",
        "Mean Collisions per Episode",
        output_path=os.path.join(output_dir, "collisions_distribution.png"),
    )

if __name__ == "__main__":
    run_collisions_pipeline()