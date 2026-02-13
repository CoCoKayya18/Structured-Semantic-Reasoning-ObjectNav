import os
import pandas as pd
import matplotlib.pyplot as plt
import subprocess
import sys
# Import your global style manager
from plot_utils import apply_global_style, GLOBAL_PLOTTING_STYLE, finalize_plot, get_palette

# Auto-install seaborn if missing
try:
    import seaborn as sns
except ImportError:
    print("🎨 Seaborn not found. Installing for visualization...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "seaborn"])
    import seaborn as sns

def run_stuck_events_pipeline():
    # 1. PATHS
    base_dir = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/stuck_events_analysis"
    os.makedirs(output_dir, exist_ok=True)
    
    # 2. DATA ASSIMILATION
    all_episode_data = []
    print("📂 Starting Data Assimilation for Stuck Events...")
    
    if not os.path.exists(base_dir):
        print(f"❌ Error: Base directory {base_dir} not found.")
        return

    # Walk to find all internal_metrics.csv files
    for root, dirs, files in os.walk(base_dir):
        if "internal_metrics.csv" in files:
            csv_path = os.path.join(root, "internal_metrics.csv")
            try:
                df = pd.read_csv(csv_path)
                if df.empty: continue
                
                # 'Stuck events' is cumulative, so we take the value from the last step
                last_row = df.iloc[-1]
                
                # Determine mode and episode from the folder path
                parts = os.path.normpath(root).split(os.sep)
                vln_idx = parts.index('VLNAgent')
                mode = parts[vln_idx + 1]
                episode_label = parts[vln_idx + 3] if len(parts) > vln_idx + 3 else "Unknown"
                
                all_episode_data.append({
                    'Experiment_Mode': mode,
                    'Episode_ID': episode_label,
                    'Stuck_Events': last_row.get('Stuck events', 0)
                })

            except Exception as e:
                print(f" ⚠️ Skipping {csv_path}: {e}")

    if not all_episode_data:
        print("❌ No stuck event data found.")
        return

    # 3. SAVE MASTER CSV
    master_df = pd.DataFrame(all_episode_data)
    data_copy_path = os.path.join(output_dir, "stuck_events_assimilated.csv")
    master_df.to_csv(data_copy_path, index=False)

    # 4. PLOTTING WITH GLOBAL STYLE
    # Apply global theme (font scale, grid, etc.)
    apply_global_style()
    plt.figure(figsize=(10, 6))
    
    # Using the global width to slim down the boxes
    ax = sns.boxplot(
        data=master_df, 
        x='Experiment_Mode', 
        y='Stuck_Events', 
        hue='Experiment_Mode',
        palette=get_palette(), # Consistent colors (Hybrid/Map/Vision)
        width=GLOBAL_PLOTTING_STYLE["width"],
        legend=False
    )
    
    # Overlay individual data points for distribution density
    sns.stripplot(
        data=master_df, 
        x='Experiment_Mode', 
        y='Stuck_Events', 
        color=".25", 
        size=4, 
        alpha=0.4,
        jitter=True
    )

    # 5. FINALIZE AND SAVE
    # finalize_plot handles title visibility based on show_title in plot_utils.py
    finalize_plot(
        ax,
        title="Navigation Reliability: Stuck Events per Episode",
        xlabel="Navigation Mode",
        ylabel="Number of Stuck Events",
        output_path=os.path.join(output_dir, "stuck_events_boxplot.png")
    )
    
    # Save PDF version for high-res inclusion in LaTeX
    # plt.savefig(os.path.join(output_dir, "stuck_events_boxplot.pdf"), bbox_inches='tight')
    
    print(f"📊 Stuck events boxplot generated at: {output_dir}")

if __name__ == "__main__":
    run_stuck_events_pipeline()