"""
FIX: Pillar (bar) chart instead of lollipop per feedback.
FIX: Label clarifies which state (VISION_CONFIRMATION).
FIX: Textbox annotations.
"""
import os
import pandas as pd
import matplotlib.pyplot as plt
from plot_utils import apply_global_style, GLOBAL_PLOTTING_STYLE, finalize_plot, get_palette, get_mode_order, add_textbox

def run_confirmation_entries():
    base_dir = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/confirmation_entries"
    os.makedirs(output_dir, exist_ok=True)
    mode_order = get_mode_order()
    all_episode_data = []

    for root, _, files in os.walk(base_dir):
        if "internal_metrics.csv" in files:
            try:
                df = pd.read_csv(os.path.join(root, "internal_metrics.csv"))
                if df.empty: continue
                parts = os.path.normpath(root).split(os.sep)
                vln_idx = parts.index("VLNAgent")
                mode = parts[vln_idx+1]
                df["_is_conf"] = df["Current State"] == "VISION_CONFIRMATION"
                df["_entry"] = df["_is_conf"] & (~df["_is_conf"].shift(1, fill_value=False))
                all_episode_data.append({"Experiment_Mode": mode,
                                         "Entry_Frequency": int(df["_entry"].sum())})
            except Exception as e: print(f"  Warning: {root}: {e}")

    if not all_episode_data: print("No confirmation entry data."); return
    master_df = pd.DataFrame(all_episode_data)
    master_df["Experiment_Mode"] = pd.Categorical(master_df["Experiment_Mode"], categories=mode_order, ordered=True)
    csv_path = os.path.join(output_dir, "confirmation_entries_assimilated.csv")
    master_df.to_csv(csv_path, index=False)
    print(f"  CSV saved: {csv_path}")

    mean_entries = master_df.groupby("Experiment_Mode", observed=True)["Entry_Frequency"].mean().reset_index()
    mean_entries["Experiment_Mode"] = pd.Categorical(mean_entries["Experiment_Mode"], categories=mode_order, ordered=True)
    mean_entries = mean_entries.sort_values("Experiment_Mode")

    apply_global_style()
    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(mean_entries["Experiment_Mode"], mean_entries["Entry_Frequency"],
                  color=get_palette(mode_order),
                  width=GLOBAL_PLOTTING_STYLE["width"])

    for p, (_, row) in zip(bars, mean_entries.iterrows()):
        add_textbox(ax, p.get_x()+p.get_width()/2,
                    p.get_height()+0.05,
                    f"{row['Entry_Frequency']:.2f}",
                    fontsize=10, ha="center")

    # ax.set_ylim(bottom=0)
    # finalize_plot(ax,
    #               "Avg. VISION_CONFIRMATION State Entries per Episode",
    #               "Navigation Mode",
    #               "Avg. Number of VISION_CONFIRMATION Entries",
    #               output_path=os.path.join(output_dir, "confirmation_entries.png"))
    
    ax.set_ylim(bottom=0)

    # Fix left-side clipping for long y-axis label
    fig.subplots_adjust(left=0.18)

    finalize_plot(ax,
        "Avg. VISION_CONFIRMATION State Entries per Episode",
        "Navigation Mode",
        "Avg. Entries into\nVISION_CONFIRMATION",   # two-line label — fits without clipping
        output_path=os.path.join(output_dir, "confirmation_entries.png"))
    
    print("Confirmation entries saved.")

if __name__ == "__main__":
    run_confirmation_entries()
