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

def run_collisions_pipeline():
    # 1. PATHS
    base_dir = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/collisions_distribution"
    os.makedirs(output_dir, exist_ok=True)
    
    # 2. DATA ASSIMILATION (The "Crawl")
    all_rows = []
    print("📂 Starting Data Assimilation for Collision Analysis...")
    
    if not os.path.exists(base_dir):
        print(f"❌ Error: Base directory {base_dir} not found.")
        return

    mode_folders = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
    
    for mode in mode_folders:
        mode_path = os.path.join(base_dir, mode)
        for root, _, files in os.walk(mode_path):
            if "metrics.csv" in files:
                csv_path = os.path.join(root, "metrics.csv")
                try:
                    df = pd.read_csv(csv_path)
                    if 'Collisions' not in df.columns and 'collisions' in df.columns:
                        df.rename(columns={'collisions': 'Collisions'}, inplace=True)
                    
                    if 'Collisions' in df.columns:
                        df['Experiment_Mode'] = mode 
                        all_rows.append(df)
                except Exception as e:
                    print(f" ⚠️ Skipping {csv_path}: {e}")

    if not all_rows:
        print("❌ Assimilation failed: No collision data found.")
        return

    # 3. SAVE MASTER CSV
    assimilated_df = pd.concat(all_rows, ignore_index=True)
    data_copy_path = os.path.join(output_dir, "collisions_metrics_assimilated.csv")
    assimilated_df.to_csv(data_copy_path, index=False)

    # 4. PLOTTING WITH GLOBAL STYLE
    apply_global_style()
    plt.figure(figsize=(10, 6))
    
    # Use global width to "slim down" the fat boxes
    ax = sns.boxplot(
        data=assimilated_df, 
        x='Experiment_Mode', 
        y='Collisions', 
        hue='Experiment_Mode',
        palette=get_palette(), # Syncs colors across all scripts
        width=GLOBAL_PLOTTING_STYLE["width"],
        legend=False
    )
    
    # Strip plot for individual points
    sns.stripplot(
        data=assimilated_df, 
        x='Experiment_Mode', 
        y='Collisions', 
        color=".25", 
        size=4, 
        alpha=0.4,
        jitter=True
    )

    # 5. FINALIZE AND SAVE
    # Respects the global 'show_title' toggle
    finalize_plot(
        ax,
        title="Safety Assessment: Collision Frequency per Mode",
        xlabel="Navigation Configuration",
        ylabel="Number of Collisions",
        output_path=os.path.join(output_dir, "collisions_distribution.png")
    )
    
    # Additional PDF save for thesis high-res requirements
    # plt.savefig(os.path.join(output_dir, "collisions_distribution.pdf"), bbox_inches='tight')
    
    print(f"📊 Distribution plot generated at: {output_dir}")

if __name__ == "__main__":
    run_collisions_pipeline()