import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from plot_utils import apply_global_style, GLOBAL_PLOTTING_STYLE, finalize_plot, get_palette, get_mode_order, add_textbox

def run_recovery_pipeline():
    base_dir = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/recovery_analysis"
    os.makedirs(output_dir, exist_ok=True)
    mode_order = get_mode_order()
    all_episode_data = []

    for mode in mode_order:
        mode_path = os.path.join(base_dir, mode)
        if not os.path.exists(mode_path): continue
        for root, _, files in os.walk(mode_path):
            if "internal_metrics.csv" in files and "metrics.csv" in files:
                try:
                    df_int = pd.read_csv(os.path.join(root, "internal_metrics.csv"))
                    df_main = pd.read_csv(os.path.join(root, "metrics.csv"))
                    if df_int.empty or df_main.empty: continue
                    last = df_int.iloc[-1]
                    stuck_events = last.get("Stuck events", 0)
                    success_col = next((c for c in df_main.columns if c.lower()=="success"), None)
                    is_success = bool(df_main.iloc[-1][success_col] > 0.5) if success_col else False
                    all_episode_data.append({
                        "Experiment_Mode": mode,
                        "Stuck_Events": stuck_events,
                        "Succeeded": is_success,
                        "Had_Stuck": stuck_events >= 1,
                    })
                except Exception as e: print(f"  Warning: {root}: {e}")

    if not all_episode_data: print("No recovery data."); return
    master_df = pd.DataFrame(all_episode_data)
    master_df["Experiment_Mode"] = pd.Categorical(master_df["Experiment_Mode"], categories=mode_order, ordered=True)
    csv_path = os.path.join(output_dir, "recovery_assimilated.csv")
    master_df.to_csv(csv_path, index=False)
    print(f"  CSV saved: {csv_path}")

    stuck_summary = (master_df.groupby("Experiment_Mode")["Stuck_Events"]
                     .agg(mean="mean", count="count").reset_index())
    rec_summary = (master_df[master_df["Had_Stuck"]]
                   .groupby("Experiment_Mode")
                   .apply(lambda g: pd.Series({"Recovery_SR": g["Succeeded"].mean()*100, "N_Stuck": len(g)}))
                   .reset_index())

    apply_global_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    colors = get_palette(mode_order)
    w = GLOBAL_PLOTTING_STYLE["width"]

    bars1 = ax1.bar(stuck_summary["Experiment_Mode"], stuck_summary["mean"],
                    color=colors, width=w)
    for p, (_, row) in zip(bars1, stuck_summary.iterrows()):
        add_textbox(ax1, p.get_x()+p.get_width()/2, p.get_height()+0.001,
                    f"μ={row['mean']:.3f}", fontsize=9, ha="center")
    ax1.set_ylim(bottom=0)
    finalize_plot(ax1, "Mean Stuck Events per Episode", "Navigation Mode",
                  "Mean Stuck Events", output_path=None)

    if not rec_summary.empty:
        bar_colors = [get_palette([m])[0] for m in rec_summary["Experiment_Mode"]]
        bars2 = ax2.bar(rec_summary["Experiment_Mode"], rec_summary["Recovery_SR"],
                        color=bar_colors, width=w)
        for p, (_, row) in zip(bars2, rec_summary.iterrows()):
            add_textbox(ax2, p.get_x()+p.get_width()/2, p.get_height()+1.0,
                        f"{row['Recovery_SR']:.1f}%\nN={int(row['N_Stuck'])}",
                        fontsize=9, ha="center")
        ax2.set_ylim(0, min(rec_summary["Recovery_SR"].max()*1.5+5, 100))
    finalize_plot(ax2, "Recovery Success Rate", "Navigation Mode",
                  "Success Rate After Stuck Event (%)",
                  output_path=os.path.join(output_dir, "recovery_analysis.png"))
    print("Recovery analysis saved.")

if __name__ == "__main__":
    run_recovery_pipeline()
