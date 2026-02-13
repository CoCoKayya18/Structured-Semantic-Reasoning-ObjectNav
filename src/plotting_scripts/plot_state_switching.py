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

def run_volatility_pipeline():
    # 1. PATHS
    base_dir = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/state_switching_analysis"
    os.makedirs(output_dir, exist_ok=True)
    
    # 2. DATA ASSIMILATION
    all_episode_data = []
    print("📂 Starting Data Assimilation for Behavioral Volatility...")
    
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
                
                # 'State Switches' is cumulative in your log
                last_row = df.iloc[-1]
                
                # Determine mode and episode from the folder path
                parts = os.path.normpath(root).split(os.sep)
                vln_idx = parts.index('VLNAgent')
                mode = parts[vln_idx + 1]
                episode_label = parts[vln_idx + 3] if len(parts) > vln_idx + 3 else "Unknown"
                
                all_episode_data.append({
                    'Experiment_Mode': mode,
                    'Episode_ID': episode_label,
                    'State_Switches': last_row.get('State Switches', 0)
                })

            except Exception as e:
                print(f" ⚠️ Skipping {csv_path}: {e}")

    if not all_episode_data:
        print("❌ No volatility data found.")
        return

    # 3. SAVE MASTER CSV
    master_df = pd.DataFrame(all_episode_data)
    data_copy_path = os.path.join(output_dir, "state_switches_assimilated.csv")
    master_df.to_csv(data_copy_path, index=False)

    # 4. PLOTTING WITH GLOBAL STYLE
    # Apply global theme (font scale, grid, etc.)
    apply_global_style()
    plt.figure(figsize=(10, 6))
    
    # Using the global width to slim down the boxes
    ax = sns.boxplot(
        data=master_df, 
        x='Experiment_Mode', 
        y='State_Switches', 
        hue='Experiment_Mode',
        palette=get_palette(), # Consistent colors (Hybrid/Map/Vision)
        width=GLOBAL_PLOTTING_STYLE["width"],
        legend=False
    )
    
    # Overlay individual data points for distribution density
    sns.stripplot(
        data=master_df, 
        x='Experiment_Mode', 
        y='State_Switches', 
        color=".25", 
        size=4, 
        alpha=0.4,
        jitter=True
    )

    # 5. FINALIZE AND SAVE
    # finalize_plot handles title visibility based on show_title in plot_utils.py
    finalize_plot(
        ax,
        title="Behavioral Volatility: Frequency of State Transitions",
        xlabel="Navigation Mode",
        ylabel="Number of State Switches per Episode",
        output_path=os.path.join(output_dir, "behavioral_volatility_boxplot.png")
    )
    
    # Save PDF version for LaTeX
    # plt.savefig(os.path.join(output_dir, "behavioral_volatility_boxplot.pdf"), bbox_inches='tight')
    
    print(f"📊 Volatility boxplot generated at: {output_dir}")

if __name__ == "__main__":
    run_volatility_pipeline()