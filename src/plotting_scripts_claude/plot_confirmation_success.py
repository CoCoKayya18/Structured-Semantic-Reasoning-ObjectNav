"""
plot_confirmation_success.py
=============================
Confirmation precision: among episodes that entered VISION_CONFIRMATION,
what fraction ultimately succeeded?

FIX APPLIED: annotates both the success rate AND the denominator N (number 
             of episodes that entered confirmation at all).
FIX APPLIED: consistent palette and mode order.
FIX APPLIED: y-axis capped sensibly (not 115%).
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from plot_utils import (
    apply_global_style, GLOBAL_PLOTTING_STYLE, finalize_plot,
    get_palette, get_mode_order,
)


def run_confirmation_success_pipeline():
    base_dir = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/confirmation_success"
    os.makedirs(output_dir, exist_ok=True)

    all_data = []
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

                entered_conf = (df_int["Current State"] == "VISION_CONFIRMATION").any()

                success_col = next(
                    (c for c in df_main.columns if c.lower() == "success"), None
                )
                is_success = bool(
                    df_main.iloc[-1][success_col] > 0.5
                ) if success_col else False

                all_data.append(
                    {
                        "Experiment_Mode": mode,
                        "Entered_Confirmation": entered_conf,
                        "Succeeded": is_success,
                    }
                )
            except Exception as e:
                print(f"  Warning: {root}: {e}")

    if not all_data:
        print("No confirmation success data found.")
        return

    master_df = pd.DataFrame(all_data)

    # Among episodes that entered confirmation: what % succeeded?
    conf_only = master_df[master_df["Entered_Confirmation"]]
    stats = (
        conf_only.groupby("Experiment_Mode")
        .apply(lambda g: pd.Series({
            "Success_Rate": g["Succeeded"].mean() * 100,
            "N": len(g),
        }))
        .reset_index()
    )
    stats["Experiment_Mode"] = pd.Categorical(
        stats["Experiment_Mode"], categories=mode_order, ordered=True
    )
    stats = stats.sort_values("Experiment_Mode")
    stats.to_csv(os.path.join(output_dir, "confirmation_success_summary.csv"), index=False)

    apply_global_style()
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.bar(
        stats["Experiment_Mode"],
        stats["Success_Rate"],
        color=get_palette(stats["Experiment_Mode"].tolist()),
        width=GLOBAL_PLOTTING_STYLE["width"],
    )

    for _, row in stats.iterrows():
        ax.text(
            row["Experiment_Mode"],
            row["Success_Rate"] + 1.5,
            f"{row['Success_Rate']:.1f}%\n(N={int(row['N'])})",
            ha="center", va="bottom", fontsize=10, fontweight="bold",
        )

    max_sr = stats["Success_Rate"].max() if not stats.empty else 50
    ax.set_ylim(0, min(max_sr * 1.5 + 5, 100))

    finalize_plot(
        ax,
        title="Confirmation Precision: Success Rate Given VISION_CONFIRMATION Entry",
        xlabel="Navigation Mode",
        ylabel="Success Rate Among Episodes Reaching Confirmation (%)",
        output_path=os.path.join(output_dir, "confirmation_success_rate.png"),
    )
    print(f"Confirmation success rate saved to {output_dir}")


if __name__ == "__main__":
    run_confirmation_success_pipeline()
