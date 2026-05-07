import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import seaborn as sns
from plot_utils import apply_global_style, finalize_plot, get_palette, get_mode_order, add_textbox

def run_softspl_pipeline():
    base_dir   = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/softspl_distribution"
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
                    df  = pd.read_csv(os.path.join(root, "metrics.csv"))
                    col = next((c for c in df.columns if "soft" in c.lower()
                                and "spl" in c.lower()), None)
                    if col:
                        df["Soft_SPL"]        = df[col]
                        df["Experiment_Mode"] = mode
                        all_rows.append(df[["Experiment_Mode", "Soft_SPL"]])
                except Exception as e:
                    print(f"  Warning: {root}: {e}")

    if not all_rows:
        print("No SoftSPL data found."); return

    assimilated_df = pd.concat(all_rows, ignore_index=True)
    assimilated_df["Soft_SPL"] = assimilated_df["Soft_SPL"].clip(lower=0.0, upper=1.0)
    assimilated_df["Experiment_Mode"] = pd.Categorical(
        assimilated_df["Experiment_Mode"], categories=mode_order, ordered=True
    )
    assimilated_df.to_csv(
        os.path.join(output_dir, "softspl_metrics_assimilated.csv"), index=False
    )

    # Compute all means first so we can pick a single shared label height
    means = {
        mode: assimilated_df.loc[
            assimilated_df["Experiment_Mode"] == mode, "Soft_SPL"
        ].mean()
        for mode in mode_order
    }
    label_y = max(means.values()) + 0.06   # single fixed height for all labels

    apply_global_style()
    fig, ax = plt.subplots(figsize=(10, 6))

    sns.violinplot(
        data=assimilated_df, x="Experiment_Mode", y="Soft_SPL",
        hue="Experiment_Mode", palette=get_palette(mode_order),
        inner="quart", cut=0, order=mode_order, hue_order=mode_order,
        legend=False, ax=ax,
    )
    sns.stripplot(
        data=assimilated_df, x="Experiment_Mode", y="Soft_SPL",
        color=".3", size=2.5, alpha=0.25, jitter=True,
        order=mode_order, ax=ax,
    )

    # All labels at the same y
    for i, mode in enumerate(mode_order):
        add_textbox(
            ax, i + 0.32, label_y,
            f"μ = {means[mode]:.3f}",
            fontsize=9, ha="left", va="bottom",
        )

    # Legend: explain what μ and the dashed quart lines mean
    mu_entry   = mlines.Line2D([], [], color="none", marker="s",
                                markerfacecolor="white", markeredgecolor="0.6",
                                markersize=8, label="μ = episode mean")
    med_entry  = mlines.Line2D([], [], color="0.3", linewidth=1.2,
                                linestyle="--", label="Quartiles (inner)")
    ax.legend(handles=[mu_entry, med_entry], loc="upper right",
              bbox_to_anchor=(1.0, 1.15), frameon=True, fontsize=9)

    ax.set_ylim(-0.02, 1.05)
    finalize_plot(
        ax,
        "Partial Progress (SoftSPL) Distribution per Mode",
        "Navigation Configuration", "SoftSPL (0–1)",
        output_path=os.path.join(output_dir, "softspl_plot.png"),
    )
    print("SoftSPL plot saved.")

if __name__ == "__main__":
    run_softspl_pipeline()