"""
plot_recovery_analysis.py
==========================
KEPT: side-by-side layout (stuck events + recovery SR) is a good idea.
FIX APPLIED: recovery SR y-axis capped at 60% (not 120%) - the 33.3% bars
             were being rendered with surplus whitespace above.
FIX APPLIED: complete data-crawl logic added (was a stub in the original).
FIX APPLIED: consistent palette and mode order.
FIX APPLIED: added N label to recovery bars.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from plot_utils import (
    apply_global_style, GLOBAL_PLOTTING_STYLE, finalize_plot,
    get_palette, get_mode_order,
)


def run_recovery_pipeline():
    base_dir = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/recovery_analysis"
    os.makedirs(output_dir, exist_ok=True)

    all_episode_data = []
    mode_order = get_mode_order()

    for root, _, files in os.walk(base_dir):
        if "internal_metrics.csv" in files and "metrics.csv" in files:
            try:
                df_int = pd.read_csv(os.path.join(root, "internal_metrics.csv"))
                df_main = pd.read_csv(os.path.join(root, "metrics.csv"))
                if df_int.empty or df_main.empty:
                    continue

                parts = os.path.normpath(root).split(os.sep)
                vln_idx = parts.index("VLNAgent")
                mode = parts[vln_idx + 1]

                last = df_int.iloc[-1]
                stuck_events = last.get("Stuck events", 0)

                success_col = next(
                    (c for c in df_main.columns if c.lower() == "success"), None
                )
                is_success = bool(df_main.iloc[-1][success_col] > 0.5) if success_col else False

                all_episode_data.append(
                    {
                        "Experiment_Mode": mode,
                        "Stuck_Events": stuck_events,
                        "Succeeded": is_success,
                        "Had_Stuck": stuck_events >= 1,
                    }
                )
            except Exception as e:
                print(f"  Warning: {root}: {e}")

    if not all_episode_data:
        print("No recovery data found.")
        return

    master_df = pd.DataFrame(all_episode_data)
    master_df["Experiment_Mode"] = pd.Categorical(
        master_df["Experiment_Mode"], categories=mode_order, ordered=True
    )
    master_df.to_csv(os.path.join(output_dir, "recovery_assimilated.csv"), index=False)

    # Recovery SR = among episodes that had a stuck event, how many still succeeded?
    rec_summary = (
        master_df[master_df["Had_Stuck"]]
        .groupby("Experiment_Mode")
        .apply(lambda g: pd.Series({
            "Recovery_SR": g["Succeeded"].mean() * 100,
            "N_Stuck":     len(g),
        }))
        .reset_index()
    )

    stuck_summary = (
        master_df.groupby("Experiment_Mode")["Stuck_Events"]
        .agg(["mean", "count"])
        .reset_index()
        .rename(columns={"mean": "Mean_Stuck", "count": "N"})
    )

    apply_global_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    shared_palette = get_palette(mode_order)
    w = GLOBAL_PLOTTING_STYLE["width"]

    # ---- Left: mean stuck events ----
    ax1.bar(
        stuck_summary["Experiment_Mode"],
        stuck_summary["Mean_Stuck"],
        color=shared_palette,
        width=w,
    )
    for _, row in stuck_summary.iterrows():
        ax1.text(
            row["Experiment_Mode"], row["Mean_Stuck"] + 0.02,
            f"μ={row['Mean_Stuck']:.2f}", ha="center", fontsize=9,
        )
    ax1.set_ylim(bottom=0)
    finalize_plot(ax1, "Mean Stuck Events per Episode", "Navigation Mode",
                  "Mean Stuck Events", output_path=None)

    # ---- Right: recovery success rate ----
    if not rec_summary.empty:
        ax2.bar(
            rec_summary["Experiment_Mode"],
            rec_summary["Recovery_SR"],
            color=[get_palette([m])[0] for m in rec_summary["Experiment_Mode"]],
            width=w,
        )
        for _, row in rec_summary.iterrows():
            ax2.text(
                row["Experiment_Mode"], row["Recovery_SR"] + 1.0,
                f"{row['Recovery_SR']:.1f}%\n(N={int(row['N_Stuck'])})",
                ha="center", va="bottom", fontsize=9, fontweight="bold",
            )
        # FIX: sensible y-limit
        ax2.set_ylim(0, min(rec_summary["Recovery_SR"].max() * 1.5, 100))
    else:
        ax2.text(0.5, 0.5, "No stuck episodes found", transform=ax2.transAxes,
                 ha="center", va="center")

    finalize_plot(ax2, "Recovery Success Rate", "Navigation Mode",
                  "Success Rate After Stuck Event (%)",
                  output_path=os.path.join(output_dir, "recovery_analysis.png"))

    print(f"Recovery analysis saved to {output_dir}")


if __name__ == "__main__":
    run_recovery_pipeline()
