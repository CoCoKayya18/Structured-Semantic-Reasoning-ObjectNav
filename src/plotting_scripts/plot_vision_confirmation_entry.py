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

def run_confirmation_analysis():
    # 1. PATHS
    base_dir = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/confirmation_analysis"
    os.makedirs(output_dir, exist_ok=True)
    
    # 2. DATA ASSIMILATION
    all_episode_data = []
    print("📂 Analyzing Vision Confirmation Behavior...")
    
    for root, _, files in os.walk(base_dir):
        if "internal_metrics.csv" in files:
            csv_path = os.path.join(root, "internal_metrics.csv")
            try:
                df = pd.read_csv(csv_path)
                if df.empty: continue
                
                parts = os.path.normpath(root).split(os.sep)
                vln_idx = parts.index('VLNAgent')
                mode = parts[vln_idx + 1]
                
                # Entry Frequency: Detect transitions into VISION_CONFIRMATION
                df['state_transition'] = (df['Current State'] == 'VISION_CONFIRMATION') & (df['Current State'].shift(1) != 'VISION_CONFIRMATION')
                num_entries = df['state_transition'].sum()
                
                # Dwell Time: Final cumulative count
                total_conf_steps = df.iloc[-1].get('Steps in Vision Confirmation', 0)
                
                all_episode_data.append({
                    'Experiment_Mode': mode,
                    'Entry_Frequency': num_entries,
                    'Total_Confirmation_Steps': total_conf_steps
                })
            except Exception as e:
                print(f" ⚠️ Skipping {csv_path}: {e}")

    if not all_episode_data:
        print("❌ No confirmation data found.")
        return

    # 3. SAVE MASTER CSV
    master_df = pd.DataFrame(all_episode_data)
    master_df.to_csv(os.path.join(output_dir, "confirmation_metrics_assimilated.csv"), index=False)

    # 4. PLOTTING WITH GLOBAL STYLE
    apply_global_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    shared_palette = get_palette()
    shared_width = GLOBAL_PLOTTING_STYLE["width"]

    # Chart 1: Average Entries (Bar Chart)
    sns.barplot(
        data=master_df, x='Experiment_Mode', y='Entry_Frequency', 
        hue='Experiment_Mode', palette=shared_palette, ax=ax1, 
        legend=False, width=shared_width
    )

    # Chart 2: Steps per Episode (Boxplot)
    sns.boxplot(
        data=master_df, x='Experiment_Mode', y='Total_Confirmation_Steps', 
        hue='Experiment_Mode', palette=shared_palette, ax=ax2, 
        legend=False, width=shared_width
    )
    # Overlay jittered points for the boxplot only
    sns.stripplot(data=master_df, x='Experiment_Mode', y='Total_Confirmation_Steps', color=".25", size=4, alpha=0.4, ax=ax2, jitter=True)

    # 5. FINALIZE INDIVIDUAL PLOTS
    # Apply standard labels and title-toggling logic to both sub-axes
    finalize_plot(ax1, "Average Confirmation Entries", "Navigation Mode", "Number of State Entries", output_path=None)
    
    # Second call saves the entire figure
    finalize_plot(ax2, "Total Steps in Confirmation", "Navigation Mode", "Cumulative Steps", 
                  output_path=os.path.join(output_dir, "confirmation_behavior.png"))
    
    # Save PDF version for LaTeX
    # plt.savefig(os.path.join(output_dir, "confirmation_behavior.pdf"), bbox_inches='tight')
    
    print(f"📊 Confirmation analysis generated at: {output_dir}")

if __name__ == "__main__":
    run_confirmation_analysis()