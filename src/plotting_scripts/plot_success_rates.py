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

def gather_and_plot_success():
    # 1. PATHS
    base_dir = "/workspace/data/VLNAgent"
    modes = ["vision_only", "map_only", "hybrid"] 
    output_dir = "/workspace/data/plots_for_thesis/success_rate_comparison"
    os.makedirs(output_dir, exist_ok=True)
    
    all_data = []

    # 2. GATHERING DATA
    print("🔍 Searching for experiment metrics...")
    for mode in modes:
        mode_path = os.path.join(base_dir, mode)
        if not os.path.exists(mode_path):
            continue
            
        scene_folders = [f for f in os.listdir(mode_path) if os.path.isdir(os.path.join(mode_path, f))]
        
        for scene in scene_folders:
            metrics_file = os.path.join(mode_path, scene, "metrics.csv")
            
            if os.path.exists(metrics_file):
                try:
                    df = pd.read_csv(metrics_file)
                    df['Experiment_Mode'] = mode
                    all_data.append(df)
                except Exception as e:
                    print(f"⚠️ Error reading {metrics_file}: {e}")

    if not all_data:
        print("❌ No data found.")
        return

    # 3. CREATE MASTER CSV
    master_df = pd.concat(all_data, ignore_index=True)
    static_csv_path = os.path.join(output_dir, "aggregated_success_metrics.csv")
    master_df.to_csv(static_csv_path, index=False)

    # 4. PROCESSING FOR PLOT
    success_stats = master_df.groupby('Experiment_Mode')['Success'].mean().reset_index()
    success_stats['Success'] *= 100 

    # 5. PLOTTING WITH GLOBAL STYLE
    # Apply global theme (font scale, grid, context)
    apply_global_style()
    plt.figure(figsize=(10, 6))
    
    # Use global width to slim down the bars and shared palette for mode consistency
    ax = sns.barplot(
        data=success_stats, 
        x='Experiment_Mode', 
        y='Success', 
        palette=get_palette(), # Syncs colors for Hybrid/Map/Vision
        width=GLOBAL_PLOTTING_STYLE["width"]
    )

    # Add percentage labels
    for p in ax.patches:
        if p.get_height() > 0:
            ax.annotate(f'{p.get_height():.1f}%', 
                        (p.get_x() + p.get_width() / 2., p.get_height()), 
                        ha='center', va='center', 
                        xytext=(0, 9), 
                        textcoords='offset points',
                        fontweight='bold',
                        fontsize=10)

    plt.ylim(0, 115) # Leave room for labels

    # 6. FINALIZE AND SAVE
    # finalize_plot handles title visibility based on show_title in plot_utils.py
    finalize_plot(
        ax, 
        title="Task Success Rate per Navigation Mode", 
        xlabel="Agent Configuration", 
        ylabel="Success Rate (%)", 
        output_path=os.path.join(output_dir, "success_rate_comparison.png")
    )
    
    # Save PDF version for high-res inclusion in your paper
    # plt.savefig(os.path.join(output_dir, "success_rate_comparison.pdf"), bbox_inches='tight')
    
    print(f"📊 Success Rate Plot generated at: {output_dir}")

if __name__ == "__main__":
    gather_and_plot_success()