"""
plot_steps_to_success.py
REDESIGN: Violin + strip (consistent with SPL/SoftSPL plots).
FIX: Textboxes at fixed shared height. Median + N annotation.
"""
import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import seaborn as sns
from plot_utils import apply_global_style, finalize_plot, get_palette, get_mode_order, add_textbox

def run_steps_to_success_pipeline():
    base_dir   = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/steps_to_success"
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
                    df          = pd.read_csv(os.path.join(root, "metrics.csv"))
                    success_col = next((c for c in df.columns if c.lower() == "success"), None)
                    step_col    = next((c for c in df.columns if c.lower() in
                                        {"steps", "total_steps"}), None)
                    if success_col and step_col:
                        df = df[df[success_col] == 1]
                        if not df.empty:
                            df["Experiment_Mode"]  = mode
                            df["Successful_Steps"] = df[step_col]
                            all_rows.append(df[["Experiment_Mode", "Successful_Steps"]])
                except Exception as e:
                    print(f"  Warning: {root}: {e}")

    if not all_rows:
        print("No successful episodes found."); return

    assimilated_df = pd.concat(all_rows, ignore_index=True)
    assimilated_df["Experiment_Mode"] = pd.Categorical(
        assimilated_df["Experiment_Mode"], categories=mode_order, ordered=True
    )
    assimilated_df.to_csv(
        os.path.join(output_dir, "steps_to_success_assimilated.csv"), index=False
    )

    # Pre-compute stats for fixed-height labels
    stats = {
        mode: {
            "med": assimilated_df.loc[
                assimilated_df["Experiment_Mode"] == mode, "Successful_Steps"
            ].median(),
            "n": len(assimilated_df[assimilated_df["Experiment_Mode"] == mode]),
        }
        for mode in mode_order
    }
    y_max   = assimilated_df["Successful_Steps"].quantile(0.98)  # ignore extreme outliers for scale
    label_y = y_max * 1.04   # fixed height for all labels

    apply_global_style()
    palette = get_palette(mode_order)
    fig, ax = plt.subplots(figsize=(10, 6))

    sns.violinplot(
        data=assimilated_df, x="Experiment_Mode", y="Successful_Steps",
        hue="Experiment_Mode", palette=palette,
        inner="quart", cut=0, order=mode_order, hue_order=mode_order,
        legend=False, ax=ax,
    )
    sns.stripplot(
        data=assimilated_df, x="Experiment_Mode", y="Successful_Steps",
        color=".3", size=2.5, alpha=0.25, jitter=True,
        order=mode_order, ax=ax,
    )

    for i, mode in enumerate(mode_order):
        s = stats[mode]
        add_textbox(
            ax, i + 0.32, label_y,
            f"med = {int(s['med'])}\nN = {s['n']}",
            fontsize=9, ha="left", va="bottom",
        )

    # Legend
    med_entry = mlines.Line2D([], [], color="0.3", linewidth=1.2,
                               linestyle="--", label="Quartiles (inner)")
    ax.legend(handles=[med_entry], loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=True, fontsize=9)

    ax.set_ylim(0, y_max * 1.18)   # headroom for labels, clips extreme outliers cleanly

    finalize_plot(
        ax,
        "Steps to Success (Successful Episodes Only)",
        "Navigation Mode", "Number of Steps",
        output_path=os.path.join(output_dir, "steps_to_success_violin.png"),
    )
    print("Steps-to-success plot saved.")

if __name__ == "__main__":
    run_steps_to_success_pipeline()