"""
plot_state_switching.py
REDESIGN: Grouped frequency bar chart instead of strip/box on log scale.
Integer count data shows clearly as a distribution of how many episodes
had each switch count. Tail (high counts) grouped into a final bin.
"""
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import seaborn as sns
from plot_utils import apply_global_style, finalize_plot, get_palette, get_mode_order, add_textbox

TAIL_THRESHOLD = 20   # counts >= this are grouped into a single "20+" bin

def run_volatility_pipeline():
    base_dir   = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/state_switching_analysis"
    os.makedirs(output_dir, exist_ok=True)

    mode_order = get_mode_order()
    all_episode_data = []

    for mode in mode_order:
        mode_path = os.path.join(base_dir, mode)
        if not os.path.exists(mode_path):
            continue
        for root, _, files in os.walk(mode_path):
            if "internal_metrics.csv" in files:
                try:
                    df = pd.read_csv(os.path.join(root, "internal_metrics.csv"))
                    if df.empty:
                        continue
                    last_row = df.iloc[-1]
                    all_episode_data.append({
                        "Experiment_Mode": mode,
                        "State_Switches":  last_row.get("State Switches", 0),
                    })
                except Exception as e:
                    print(f"  Warning: {root}: {e}")

    if not all_episode_data:
        print("No state-switch data."); return

    master_df = pd.DataFrame(all_episode_data)
    master_df["Experiment_Mode"] = pd.Categorical(
        master_df["Experiment_Mode"], categories=mode_order, ordered=True
    )
    master_df.to_csv(
        os.path.join(output_dir, "state_switches_assimilated.csv"), index=False
    )

    # --- Bin switch counts; tail → "≥20" ---
    master_df["Bin"] = master_df["State_Switches"].clip(upper=TAIL_THRESHOLD)
    bin_vals  = sorted(master_df["Bin"].unique())
    bin_labels = [str(int(b)) if b < TAIL_THRESHOLD else f"≥{TAIL_THRESHOLD}"
                  for b in bin_vals]

    # Build frequency table: % of episodes per mode per bin
    freq_rows = []
    for mode in mode_order:
        sub   = master_df[master_df["Experiment_Mode"] == mode]
        total = len(sub)
        for bv, bl in zip(bin_vals, bin_labels):
            pct = 100 * (sub["Bin"] == bv).sum() / total
            freq_rows.append({"Mode": mode, "Bin": bv, "BinLabel": bl, "Pct": pct})
    freq_df = pd.DataFrame(freq_rows)

    apply_global_style()
    # palette = get_palette(mode_order)
    palette_list = get_palette(mode_order)
    palette = dict(zip(mode_order, palette_list))
    n_modes = len(mode_order)
    n_bins  = len(bin_vals)
    bar_w   = 0.25
    x       = np.arange(n_bins)

    fig, ax = plt.subplots(figsize=(14, 5))

    for j, mode in enumerate(mode_order):
        sub    = freq_df[freq_df["Mode"] == mode].sort_values("Bin")
        offset = (j - (n_modes - 1) / 2) * bar_w
        ax.bar(
            x + offset, sub["Pct"].values,
            width=bar_w * 0.9,
            color=palette[mode],
            label=mode,
            edgecolor="white", linewidth=0.4,
        )

    # Median annotation per mode — placed above the plot area
    medians = {
        mode: int(master_df.loc[master_df["Experiment_Mode"] == mode,
                                "State_Switches"].median())
        for mode in mode_order
    }
    legend_extras = [
        mlines.Line2D([], [], color=palette[m], linewidth=4,
                      label=f"{m}  (median={medians[m]})")
        for m in mode_order
    ]
    ax.legend(handles=legend_extras, frameon=True, fontsize=9, loc="upper right")

    ax.set_xticks(x)
    ax.set_xticklabels(bin_labels, fontsize=9)
    ax.set_xlabel("Number of State Switches per Episode", fontweight="semibold")
    ax.set_ylabel("Episodes (%)", fontweight="semibold")
    sns.despine(ax=ax)

    finalize_plot(
        ax,
        "Behavioral Volatility: State Switch Distribution per Mode",
        "Number of State Switches per Episode",
        "Episodes (%)",
        output_path=os.path.join(output_dir, "behavioral_volatility_hist.png"),
    )
    print("State switching distribution plot saved.")

if __name__ == "__main__":
    run_volatility_pipeline()