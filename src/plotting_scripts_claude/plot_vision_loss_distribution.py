"""
FIX: Excludes map_only (no vision in map mode).
FIX: x-axis capped at 15, shows only non-zero episodes.
"""
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from plot_utils import apply_global_style, GLOBAL_PLOTTING_STYLE, finalize_plot, get_palette, VISION_MODES

VISION_TARGET_STATES = {"VISION_TRACKING", "VISION_CONFIRMATION"}
X_CAP = 15

def run_vision_loss_distribution():
    base_dir = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/vision_loss_distribution"
    os.makedirs(output_dir, exist_ok=True)
    mode_order = VISION_MODES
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
    csv_path = os.path.join(output_dir, "vision_loss_distribution_assimilated.csv")
    master_df.to_csv(csv_path, index=False)
    print(f"  CSV saved: {csv_path}")

    nonzero = master_df[master_df["Vision_Losses"] > 0].copy()
    nonzero["Vision_Losses_capped"] = nonzero["Vision_Losses"].clip(upper=X_CAP)
    loss_counts = (nonzero.groupby(["Experiment_Mode","Vision_Losses_capped"], observed=True)
                   .size().reset_index(name="Episodes"))

    apply_global_style()
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=loss_counts, x="Vision_Losses_capped", y="Episodes",
                hue="Experiment_Mode", hue_order=mode_order,
                palette=get_palette(mode_order),
                width=GLOBAL_PLOTTING_STYLE["width"], ax=ax)
    ax.legend(title="Mode", frameon=True)

    finalize_plot(ax, "Distribution of Vision Target Losses (Vision Modes, Non-Zero Episodes, capped at 15)",
                  "Number of Vision Losses per Episode", "Number of Episodes",
                  output_path=os.path.join(output_dir, "vision_loss_distribution.png"))
    print("Vision loss distribution saved.")

if __name__ == "__main__":
    run_vision_loss_distribution()
