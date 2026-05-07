"""
plot_episode_spl_scatter.py
FIX: Mode label + counts moved into in-plot textbox instead of title.
FIX: Legend shown on all three panels.
"""
import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from plot_utils import apply_global_style, finalize_plot, MODE_COLORS, get_mode_order

TEXTBOX_STYLE = dict(
    boxstyle="round,pad=0.4",
    facecolor="white",
    edgecolor="0.75",
    linewidth=0.8,
    alpha=0.9,
)

def run_episode_spl_scatter():
    base_dir   = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/episode_spl_scatter"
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
                    df.columns      = [c.strip() for c in df.columns]
                    success_col     = next((c for c in df.columns if c.lower() == "success"), None)
                    spl_col         = next((c for c in df.columns if c.lower() == "spl"), None)
                    step_col        = next((c for c in df.columns if c.lower() in {"steps", "total_steps"}), None)
                    if success_col and spl_col and step_col:
                        df["Experiment_Mode"] = mode
                        df["Success"]         = pd.to_numeric(df[success_col], errors="coerce")
                        df["SPL"]             = pd.to_numeric(df[spl_col],     errors="coerce")
                        df["Steps"]           = pd.to_numeric(df[step_col],    errors="coerce")
                        all_rows.append(df[["Experiment_Mode", "Success", "SPL", "Steps"]].dropna())
                except Exception as e:
                    print(f"  Warning: {root}: {e}")

    if not all_rows:
        print("No SPL/step data."); return

    master_df = pd.concat(all_rows, ignore_index=True)
    master_df["Experiment_Mode"] = pd.Categorical(
        master_df["Experiment_Mode"], categories=mode_order, ordered=True
    )
    master_df["Outcome"] = master_df["Success"].apply(
        lambda x: "Success" if x > 0.5 else "Failure"
    )
    master_df.to_csv(os.path.join(output_dir, "episode_spl_scatter_data.csv"), index=False)

    apply_global_style()
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)

    legend_elements = [
        mpatches.Patch(facecolor="#BBBBBB", alpha=0.6, label="Failure"),
        mpatches.Patch(facecolor="grey",    alpha=0.9, label="Success"),  # placeholder, overridden per panel
    ]

    mode_labels = {
        "hybrid":      "Hybrid",
        "map_only":    "Map-Only",
        "vision_only": "Vision-Only",
    }

    for ax, mode in zip(axes, mode_order):
        sub = master_df[master_df["Experiment_Mode"] == mode]
        if sub.empty:
            ax.set_title(mode); continue

        success = sub[sub["Outcome"] == "Success"]
        failure = sub[sub["Outcome"] == "Failure"]

        ax.scatter(failure["Steps"], failure["SPL"],
                   color="#BBBBBB", alpha=0.4, s=15, zorder=3)
        ax.scatter(success["Steps"], success["SPL"],
                   color=MODE_COLORS[mode], alpha=0.8, s=20, zorder=4)

        # In-plot textbox: mode name + counts
        info = (
            f"{mode_labels.get(mode, mode)}\n"
            f"Success: {len(success)}\n"
            f"Failure: {len(failure)}"
        )
        ax.text(
            0.97, 0.72,   # lowered from 0.97 to 0.72
            info,
            transform=ax.transAxes,
            ha="right", va="top",
            fontsize=9, fontweight="bold",
            bbox=TEXTBOX_STYLE,
        )

        # Legend per panel with correct mode colour for Success dot
        panel_legend = [
            mpatches.Patch(facecolor=MODE_COLORS[mode], alpha=0.9, label="Success"),
            mpatches.Patch(facecolor="#BBBBBB",         alpha=0.6, label="Failure"),
        ]
        
        ax.legend(
            handles=panel_legend,
            loc="upper right",
            bbox_to_anchor=(1.0, 0.98),   # top-right, sits above the textbox
            fontsize=8,
            frameon=True,
        )

        ax.set_xlabel("Episode Length (steps)")
        ax.set_ylim(-0.05, 1.05)

        if ax == axes[0]:
            ax.set_ylabel("SPL")

        sns.despine(ax=ax)

    # fig.suptitle("Episode SPL vs. Episode Length by Navigation Mode",
    #              fontweight="bold", y=1.01)

    plt.tight_layout()
    out_path = os.path.join(output_dir, "episode_spl_scatter.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.savefig(os.path.splitext(out_path)[0] + ".pdf", bbox_inches="tight")
    plt.close()
    print("Episode SPL scatter saved.")

if __name__ == "__main__":
    run_episode_spl_scatter()