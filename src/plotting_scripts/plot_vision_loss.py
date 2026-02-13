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

def run_vision_loss_pipeline():
    # 1. PATHS
    base_dir = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/vision_target_loss_analysis"
    os.makedirs(output_dir, exist_ok=True)
    
    # 2. DATA ASSIMILATION
    all_episode_data = []
    print("📂 Analyzing Vision Target Loss events...")
    
    vision_target_states = ['VISION_TRACKING', 'VISION_CONFIRMATION']

    for root, _, files in os.walk(base_dir):
        if "internal_metrics.csv" in files:
            csv_path = os.path.join(root, "internal_metrics.csv")
            try:
                df = pd.read_csv(csv_path)
                if df.empty: continue
                
                parts = os.path.normpath(root).split(os.sep)
                vln_idx = parts.index('VLNAgent')
                mode = parts[vln_idx + 1]
                episode_label = parts[vln_idx + 3] if len(parts) > vln_idx + 3 else "Unknown"

                loss_count = 0
                if len(df) > 1:
                    df['Prev_State'] = df['Current State'].shift(1)
                    losses = df[
                        (df['Prev_State'].isin(vision_target_states)) & 
                        (~df['Current State'].isin(vision_target_states))
                    ]
                    loss_count = len(losses)
                
                all_episode_data.append({
                    'Experiment_Mode': mode,
                    'Episode_ID': episode_label,
                    'Vision_Target_Losses': loss_count
                })
            except Exception as e:
                print(f" ⚠️ Skipping {csv_path}: {e}")

    if not all_episode_data:
        print("❌ No data found.")
        return

    # 3. SAVE MASTER CSV
    master_df = pd.DataFrame(all_episode_data)
    master_df.to_csv(os.path.join(output_dir, "vision_loss_assimilated.csv"), index=False)

    # 4. PLOTTING WITH GLOBAL STYLE
    apply_global_style()
    shared_palette = get_palette()
    shared_width = GLOBAL_PLOTTING_STYLE["width"]

    # Chart 1: Bar Chart (Averages)
    plt.figure(figsize=(10, 6))
    mode_stats = master_df.groupby('Experiment_Mode')['Vision_Target_Losses'].mean().reset_index()
    
    ax_bar = sns.barplot(
        data=mode_stats, 
        x='Experiment_Mode', 
        y='Vision_Target_Losses', 
        palette=shared_palette,
        width=shared_width
    )
    
    for p in ax_bar.patches:
        if p.get_height() > 0:
            ax_bar.annotate(f'{p.get_height():.2f}', (p.get_x() + p.get_width()/2., p.get_height()), 
                         ha='center', va='center', xytext=(0, 9), textcoords='offset points', fontweight='bold')

    finalize_plot(
        ax_bar, 
        title="Perceptual Instability: Vision Target Losses per Episode", 
        xlabel="Navigation Configuration", 
        ylabel="Avg. Number of Losses per Episode", 
        output_path=os.path.join(output_dir, "vision_loss_bar_chart.png")
    )
    plt.savefig(os.path.join(output_dir, "vision_loss_bar_chart.pdf"), bbox_inches='tight')

    # Chart 2: Histogram (Distribution)
    plt.figure(figsize=(10, 6))
    # Using multiple="dodge" with shared_width to keep bars slim
    ax_hist = sns.histplot(
        data=master_df, 
        x='Vision_Target_Losses', 
        hue='Experiment_Mode', 
        multiple="dodge", 
        discrete=True, 
        palette=shared_palette, 
        shrink=shared_width * 2 # Standardizes histogram bar thickness
    )
    
    finalize_plot(
        ax_hist, 
        title="Frequency Distribution of Vision Target Losses", 
        xlabel="Number of Losses", 
        ylabel="Count of Episodes", 
        output_path=os.path.join(output_dir, "vision_loss_histogram.png")
    )
    
    print(f"📊 Vision loss plots generated at: {output_dir}")

if __name__ == "__main__":
    run_vision_loss_pipeline()