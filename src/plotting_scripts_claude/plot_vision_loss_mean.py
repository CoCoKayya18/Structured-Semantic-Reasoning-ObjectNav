"""
FIX: Excludes map_only (map mode has no visual perception - including it is misleading).
FIX: Textbox annotation for mean values.
"""
import os
import pandas as pd
import matplotlib.pyplot as plt
from plot_utils import apply_global_style, GLOBAL_PLOTTING_STYLE, finalize_plot, get_palette, add_textbox, VISION_MODES

VISION_TARGET_STATES = {"VISION_TRACKING", "VISION_CONFIRMATION"}

def run_vision_loss_mean():
    base_dir = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/vision_loss_mean"
    os.makedirs(output_dir, exist_ok=True)
    mode_order = VISION_MODES  # only hybrid and vision_only
    all_episode_data = []

    for root, _, files in os.walk(base_dir):
        if "internal_metrics.csv" in files:
            try:
                df = pd.read_csv(os.path.join(root, "internal_metrics.csv"))
                if df.empty: continue
                parts = os.path.normpath(root).split(os.sep)
                vln_idx = parts.index("VLNAgent")
                mode = parts[vln_idx+1]
                if mode not in mode_order: continue
                loss_count = 0
                if len(df) > 1:
                    df["Prev_State"] = df["Current State"].shift(1)
                    losses = df[df["Prev_State"].isin(VISION_TARGET_STATES) &
                                ~df["Current State"].isin(VISION_TARGET_STATES)]
                    loss_count = len(losses)
                all_episode_data.append({"Experiment_Mode": mode, "Vision_Losses": loss_count})
            except Exception as e: print(f"  Warning: {root}: {e}")

    if not all_episode_data: print("No vision loss data."); return
    master_df = pd.DataFrame(all_episode_data)
    master_df["Experiment_Mode"] = pd.Categorical(master_df["Experiment_Mode"], categories=mode_order, ordered=True)
    csv_path = os.path.join(output_dir, "vision_loss_mean_assimilated.csv")
    master_df.to_csv(csv_path, index=False)
    print(f"  CSV saved: {csv_path}")

    summary = master_df.groupby("Experiment_Mode")["Vision_Losses"].agg(mean="mean", std="std", count="count").reset_index()
    summary["Experiment_Mode"] = pd.Categorical(summary["Experiment_Mode"], categories=mode_order, ordered=True)
    summary = summary.sort_values("Experiment_Mode")

    apply_global_style()
    fig, ax = plt.subplots(figsize=(7, 5))

    bars = ax.bar(summary["Experiment_Mode"], summary["mean"],
                  color=get_palette(summary["Experiment_Mode"].tolist()),
                  width=GLOBAL_PLOTTING_STYLE["width"],
                  yerr=summary["std"].fillna(0), capsize=6,
                  error_kw={"elinewidth": 1.5, "ecolor": "0.4"})

    for p, (_, row) in zip(bars, summary.iterrows()):
        top = p.get_height() + (row["std"] if not pd.isna(row["std"]) else 0) + 0.3
        add_textbox(ax, p.get_x()+p.get_width()/2, top,
                    f"μ={row['mean']:.2f}", fontsize=10, ha="center")

    ax.set_ylim(bottom=0)
    finalize_plot(ax, "Mean Vision Target Losses per Episode (Vision Modes Only)",
                  "Navigation Mode", "Mean Number of Vision Losses",
                  output_path=os.path.join(output_dir, "vision_loss_mean.png"))
    print("Vision loss mean saved.")

if __name__ == "__main__":
    run_vision_loss_mean()
