import os
import pandas as pd
import matplotlib.pyplot as plt
import subprocess
import sys
# Import your new cozy style manager
from plot_utils import apply_global_style, GLOBAL_PLOTTING_STYLE, finalize_plot, get_palette

# Auto-install seaborn if missing
try:
    import seaborn as sns
except ImportError:
    print("🎨 Seaborn not found. Installing for visualization...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "seaborn"])
    import seaborn as sns

def run_confirmation_steps_pipeline():
    # 1. PATHS
    base_dir = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/confirmation_steps_distribution"
    os.makedirs(output_dir, exist_ok=True)
    
    # 2. DATA ASSIMILATION
    all_episode_data = []
    print("📂 Starting Data Assimilation for Steps in Vision Confirmation...")
    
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
                
                # 'Steps in Vision Confirmation' is cumulative in your log
                last_row = df.iloc[-1]
                
                # Determine mode and episode from the folder path
                parts = os.path.normpath(root).split(os.sep)
                vln_idx = parts.index('VLNAgent')
                mode = parts[vln_idx + 1]
                episode_label = parts[vln_idx + 3] if len(parts) > vln_idx + 3 else "Unknown"
                
                all_episode_data.append({
                    'Experiment_Mode': mode,
                    'Episode_ID': episode_label,
                    'Steps_in_Confirmation': last_row.get('Steps in Vision Confirmation', 0)
                })

            except Exception as e:
                print(f" ⚠️ Skipping {csv_path}: {e}")

    if not all_episode_data:
        print("❌ No confirmation step data found.")
        return

    # 3. SAVE MASTER CSV
    master_df = pd.DataFrame(all_episode_data)
    data_copy_path = os.path.join(output_dir, "confirmation_steps_assimilated.csv")
    master_df.to_csv(data_copy_path, index=False)

    # 4. PLOTTING WITH GLOBAL STYLE
    apply_global_style()
    plt.figure(figsize=(10, 6))
    
    # The 'width' from GLOBAL_PLOTTING_STYLE slims down the boxes
    ax = sns.boxplot(
        data=master_df, 
        x='Experiment_Mode', 
        y='Steps_in_Confirmation', 
        hue='Experiment_Mode',
        palette=get_palette(), # Syncs colors (Hybrid/Map/Vision)
        width=GLOBAL_PLOTTING_STYLE["width"],
        legend=False
    )
    
    # Strip plot for individual density
    sns.stripplot(
        data=master_df, 
        x='Experiment_Mode', 
        y='Steps_in_Confirmation', 
        color=".25", 
        size=4, 
        alpha=0.4,
        jitter=True
    )

    # 5. FINALIZE AND SAVE
    # Automatically handles the 'show_title' toggle from your central config
    finalize_plot(
        ax, 
        title="Verification Effort: Steps Spent in Vision Confirmation", 
        xlabel="Navigation Mode", 
        ylabel="Number of Steps", 
        output_path=os.path.join(output_dir, "confirmation_steps_boxplot.png")
    )
    
    # High-res PDF save
    # plt.savefig(os.path.join(output_dir, "confirmation_steps_boxplot.pdf"), bbox_inches='tight')
    
    print(f"📊 Confirmation steps boxplot generated at: {output_dir}")

if __name__ == "__main__":
    run_confirmation_steps_pipeline()