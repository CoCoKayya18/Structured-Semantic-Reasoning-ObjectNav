"""
plot_stuck_events.py
FIX: All textboxes at same fixed height.
FIX: Legend defining %, μ, and N.
"""
import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
from plot_utils import apply_global_style, GLOBAL_PLOTTING_STYLE, finalize_plot, get_palette, get_mode_order, add_textbox

def run_stuck_events_pipeline():
    base_dir   = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/stuck_events_analysis"
    os.makedirs(output_dir, exist_ok=True)

    mode_order = get_mode_order()
    all_episode_data = []

    for root, _, files in os.walk(base_dir):
        if "internal_metrics.csv" in files:
            try:
                df = pd.read_csv(os.path.join(root, "internal_metrics.csv"))
                if df.empty:
                    continue
                last_row = df.iloc[-1]
                parts    = os.path.normpath(root).split(os.sep)
                vln_idx  = parts.index("VLNAgent")
                mode     = parts[vln_idx + 1]
                all_episode_data.append({
                    "Experiment_Mode": mode,
                    "Stuck_Events":    last_row.get("Stuck events", 0),
                })
            except Exception as e:
                print(f"  Warning: {root}: {e}")

    if not all_episode_data:
        print("No stuck event data found."); return

    master_df = pd.DataFrame(all_episode_data)
    master_df["Experiment_Mode"] = pd.Categorical(
        master_df["Experiment_Mode"], categories=mode_order, ordered=True
    )
    master_df.to_csv(os.path.join(output_dir, "stuck_events_assimilated.csv"), index=False)

    summary = (
        master_df.groupby("Experiment_Mode", observed=True)
        .apply(lambda g: pd.Series({
            "Pct_Any_Stuck": (g["Stuck_Events"] >= 1).mean() * 100,
            "Mean_Stuck":    g["Stuck_Events"].mean(),
            "N":             len(g),
        }))
        .reset_index()
    )
    summary["Experiment_Mode"] = pd.Categorical(
        summary["Experiment_Mode"], categories=mode_order, ordered=True
    )
    summary = summary.sort_values("Experiment_Mode")

    # Fixed label height: above the tallest bar with margin
    y_top    = max(summary["Pct_Any_Stuck"].max() * 4, 2.0)  # same as ylim top
    label_y  = summary["Pct_Any_Stuck"].max() + y_top * 0.06

    apply_global_style()
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.bar(
        summary["Experiment_Mode"], summary["Pct_Any_Stuck"],
        color=get_palette(summary["Experiment_Mode"].tolist()),
        width=GLOBAL_PLOTTING_STYLE["width"],
    )

    # All textboxes at the same fixed height
    for _, row in summary.iterrows():
        add_textbox(
            ax, row["Experiment_Mode"], label_y,
            f"{row['Pct_Any_Stuck']:.1f}%\nμ = {row['Mean_Stuck']:.3f}\nN = {int(row['N'])}",
            fontsize=9, ha="center", va="bottom",
        )

    # Legend defining the three annotation terms
    legend_entries = [
        mlines.Line2D([], [], color="none",
                      label="% = episodes with ≥1 stuck event"),
        mlines.Line2D([], [], color="none",
                      label="μ  = mean stuck events per episode"),
        mlines.Line2D([], [], color="none",
                      label="N  = total episodes evaluated"),
    ]
    ax.legend(
        handles=legend_entries,
        loc="upper right",
        bbox_to_anchor=(1.0, 1.15),
        frameon=True,
        fontsize=8,
        handlelength=0,
    )

    ax.set_ylim(0, y_top)
    finalize_plot(
        ax,
        "Episodes with At Least One Stuck Event",
        "Navigation Mode", "Episodes with ≥1 Stuck Event (%)",
        output_path=os.path.join(output_dir, "stuck_events_boxplot.png"),
    )
    print("Stuck events plot saved.")

if __name__ == "__main__":
    run_stuck_events_pipeline()