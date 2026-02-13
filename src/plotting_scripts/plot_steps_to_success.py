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

def run_steps_to_success_pipeline():
    # 1. PATHS
    base_dir = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/steps_to_success"
    os.makedirs(output_dir, exist_ok=True)
    
    # 2. DATA ASSIMILATION
    all_rows = []
    print("📂 Starting Data Assimilation for Steps-to-Success (SUCCESS ONLY)...")
    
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
                    
                    # FILTER: SUCCESSFUL EPISODES ONLY
                    success_col = next((c for c in ['success', 'Success'] if c in df.columns), None)
                    if success_col:
                        df = df[df[success_col] == 1]
                    
                    if df.empty:
                        continue

                    # Extract Step count
                    step_col = next((c for c in ['steps', 'Steps', 'total_steps'] if c in df.columns), None)
                    
                    if step_col:
                        df['Experiment_Mode'] = mode
                        df['Successful_Steps'] = df[step_col]
                        all_rows.append(df[['Experiment_Mode', 'Successful_Steps']])
                except Exception as e:
                    print(f" ⚠️ Skipping {csv_path}: {e}")

    if not all_rows:
        print("❌ No successful episodes found.")
        return

    # 3. SAVE MASTER CSV
    assimilated_df = pd.concat(all_rows, ignore_index=True)
    data_copy_path = os.path.join(output_dir, "steps_to_success_assimilated.csv")
    assimilated_df.to_csv(data_copy_path, index=False)

    # 4. PLOTTING WITH GLOBAL STYLE
    apply_global_style()
    plt.figure(figsize=(10, 6))
    
    # Use global width to slim down the boxes
    ax = sns.boxplot(
        data=assimilated_df, 
        x='Experiment_Mode', 
        y='Successful_Steps', 
        hue='Experiment_Mode',
        palette=get_palette(), # Syncs colors (Hybrid/Map/Vision)
        width=GLOBAL_PLOTTING_STYLE["width"],
        legend=False
    )
    
    # Strip plot for individual run distribution
    sns.stripplot(
        data=assimilated_df, 
        x='Experiment_Mode', 
        y='Successful_Steps', 
        color=".25", 
        size=4, 
        alpha=0.4,
        jitter=True
    )

    # 5. FINALIZE AND SAVE
    # finalize_plot handles title visibility based on show_title in plot_utils.py
    finalize_plot(
        ax,
        title="Operational Efficiency: Steps to Success (Successful Runs Only)",
        xlabel="Navigation Mode",
        ylabel="Number of Steps",
        output_path=os.path.join(output_dir, "steps_to_success_boxplot.png")
    )
    
    # Save PDF version for high-res inclusion
    # plt.savefig(os.path.join(output_dir, "steps_to_success_boxplot.pdf"), bbox_inches='tight')
    
    print(f"📊 Steps-to-Success Plot generated at: {output_dir}")

if __name__ == "__main__":
    run_steps_to_success_pipeline()