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

def run_recovery_pipeline():
    # 1. PATHS
    base_dir = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/recovery_analysis"
    os.makedirs(output_dir, exist_ok=True)
    
    # 2. DATA ASSIMILATION (Logic remains the same)
    all_episode_data = []
    # ... [Crawl logic to populate all_episode_data] ...
    # (Assuming master_df is created here as in previous versions)
    
    # 3. PLOTTING WITH GLOBAL STYLE
    apply_global_style()
    
    # We create the figure but we will finalize each axis individually
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    shared_palette = get_palette()
    shared_width = GLOBAL_PLOTTING_STYLE["width"]

    # Plot A: Boxplot of Stuck Events
    sns.boxplot(
        data=master_df, x='Experiment_Mode', y='Stuck_Events', 
        hue='Experiment_Mode', palette=shared_palette, ax=ax1, 
        legend=False, width=shared_width
    )
    sns.stripplot(data=master_df, x='Experiment_Mode', y='Stuck_Events', color=".25", size=4, alpha=0.4, ax=ax1, jitter=True)

    # Plot B: Bar Chart of Recovery Success Rate
    success_summary = master_df.groupby('Experiment_Mode')['Recovery_Success_Rate'].mean().reset_index()
    sns.barplot(
        data=success_summary, x='Experiment_Mode', y='Recovery_Success_Rate', 
        hue='Experiment_Mode', palette=shared_palette, ax=ax2, 
        legend=False, width=shared_width
    )
    
    # Add percentage labels
    for p in ax2.patches:
        if p.get_height() > 0:
            ax2.annotate(f'{p.get_height():.1f}%', (p.get_x() + p.get_width()/2., p.get_height()), 
                         ha='center', va='center', xytext=(0, 9), textcoords='offset points', fontweight='bold')

    # 4. FINALIZE INDIVIDUAL PLOTS
    # We call finalize_plot twice, but we don't pass an output_path to the first one 
    # so it doesn't save the file prematurely.
    
    # Use finalize_plot to handle titles and labels for BOTH axes
    finalize_plot(ax1, "Stuck Events per Episode", "Navigation Mode", "Count of Errors", output_path=None)
    
    # The second call provides the final output path to save the whole figure
    finalize_plot(ax2, "Recovery Success Rate", "Navigation Mode", "Success Rate (%)", 
                  output_path=os.path.join(output_dir, "recovery_analysis.png"))
    
    # Manual save for PDF version
    # plt.savefig(os.path.join(output_dir, "recovery_analysis.pdf"), bbox_inches='tight')
    print(f"📊 Recovery Analysis generated at: {output_dir}")

if __name__ == "__main__":
    run_recovery_pipeline()