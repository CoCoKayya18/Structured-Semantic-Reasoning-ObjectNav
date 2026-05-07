import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from plot_utils import apply_global_style, GLOBAL_PLOTTING_STYLE, finalize_plot, get_palette, get_mode_order, add_textbox

def gather_and_plot_success():
    base_dir = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/success_rate_comparison"
    os.makedirs(output_dir, exist_ok=True)
    mode_order = get_mode_order()
    all_data = []

    for mode in mode_order:
        mode_path = os.path.join(base_dir, mode)
        if not os.path.exists(mode_path): continue
        for root, _, files in os.walk(mode_path):
            if "metrics.csv" in files:
                try:
                    df = pd.read_csv(os.path.join(root, "metrics.csv"))
                    df["Experiment_Mode"] = mode
                    all_data.append(df)
                except Exception as e: print(f"  Warning: {root}: {e}")

    if not all_data: print("No data found."); return
    master_df = pd.concat(all_data, ignore_index=True)
    csv_path = os.path.join(output_dir, "aggregated_success_metrics.csv")
    master_df.to_csv(csv_path, index=False)
    print(f"  CSV saved: {csv_path}")

    grp = master_df.groupby("Experiment_Mode")["Success"].agg(["mean","count"]).reset_index()
    grp["Success_Rate"] = grp["mean"] * 100
    grp["Experiment_Mode"] = pd.Categorical(grp["Experiment_Mode"], categories=mode_order, ordered=True)
    grp = grp.sort_values("Experiment_Mode")

    apply_global_style()
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(grp["Experiment_Mode"], grp["Success_Rate"],
                  color=get_palette(grp["Experiment_Mode"].tolist()),
                  width=GLOBAL_PLOTTING_STYLE["width"])
    max_val = grp["Success_Rate"].max()
    ax.set_ylim(0, max_val * 1.6)

    # Textbox annotations
    for p, (_, row) in zip(bars, grp.iterrows()):
        add_textbox(ax, p.get_x() + p.get_width()/2,
                    p.get_height() + max_val * 0.08,
                    f"{p.get_height():.1f}%\nN={int(row['count'])}",
                    fontsize=9, ha="center")
    
    # label_y = grp["Success_Rate"].max() + max_val * 0.08

    # for _, row in grp.iterrows():
    #     add_textbox(
    #         ax, row["Experiment_Mode"], label_y,
    #         f"{row['Success_Rate']:.1f}%\nN={int(row['count'])}",
    #         fontsize=9, ha="center", va="bottom",
    #     )

    finalize_plot(ax, "Task Success Rate per Navigation Mode",
                  "Navigation Configuration", "Success Rate (%)",
                  output_path=os.path.join(output_dir, "success_rate_comparison.png"))
    print("Success rate plot saved.")

if __name__ == "__main__":
    gather_and_plot_success()
