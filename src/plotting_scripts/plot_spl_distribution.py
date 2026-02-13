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
    subprocess.check_call([sys.executable, "-m", "pip", "install", "seaborn"])
    import seaborn as sns

def run_spl_pipeline():
    # 1. PATHS
    base_dir = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/spl_distribution"
    os.makedirs(output_dir, exist_ok=True)
    
    # 2. DATA ASSIMILATION
    all_rows = []
    print("📂 Starting Data Assimilation for SPL...")
    
    if not os.path.exists(base_dir):
        print(f"❌ Error: Base directory {base_dir} not found.")
        return

    # Dynamically find all mode folders (vision_only, map_only, hybrid)
    mode_folders = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
    
    for mode in mode_folders:
        mode_path = os.path.join(base_dir, mode)
        for root, _, files in os.walk(mode_path):
            if "metrics.csv" in files:
                csv_path = os.path.join(root, "metrics.csv")
                try:
                    df = pd.read_csv(csv_path)
                    if 'SPL' in df.columns:
                        df['Experiment_Mode'] = mode
                        all_rows.append(df[['Experiment_Mode', 'SPL']])
                except Exception as e:
                    print(f" ⚠️ Skipping {csv_path}: {e}")

    if not all_rows:
        print("❌ No SPL data found.")
        return

    # 3. SAVE MASTER CSV
    assimilated_df = pd.concat(all_rows, ignore_index=True)
    data_copy_path = os.path.join(output_dir, "spl_metrics_assimilated.csv")
    assimilated_df.to_csv(data_copy_path, index=False)

    # 4. PLOTTING WITH GLOBAL STYLE
    apply_global_style()
    plt.figure(figsize=(10, 6))
    
    # Using the global width to "slim down" the fat boxes
    ax = sns.boxplot(
        data=assimilated_df, 
        x='Experiment_Mode', 
        y='SPL', 
        hue='Experiment_Mode',
        palette=get_palette(), # Syncs colors for Hybrid/Map/Vision
        width=GLOBAL_PLOTTING_STYLE["width"],
        legend=False
    )
    
    # Strip plot for individual episode density
    sns.stripplot(
        data=assimilated_df, 
        x='Experiment_Mode', 
        y='SPL', 
        color=".25", 
        size=4, 
        alpha=0.4,
        jitter=True
    )

    # 5. FINALIZE AND SAVE
    # finalize_plot handles title visibility based on show_title in plot_utils.py
    finalize_plot(
        ax, 
        title="Path Efficiency (SPL) Distribution per Mode", 
        xlabel="Navigation Configuration", 
        ylabel="SPL (0-1)", 
        output_path=os.path.join(output_dir, "spl_plot.png")
    )
    
    # Save PDF version for LaTeX
    # plt.savefig(os.path.join(output_dir, "spl_plot.pdf"), bbox_inches='tight')
    
    print(f"📊 SPL Plot generated at: {output_dir}")

if __name__ == "__main__":
    run_spl_pipeline()