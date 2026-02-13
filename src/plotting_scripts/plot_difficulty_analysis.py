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

def run_difficulty_pipeline():
    # 1. PATHS
    base_dir = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/difficulty_analysis"
    os.makedirs(output_dir, exist_ok=True)
    
    # 2. DATA ASSIMILATION
    all_data = []
    print("📂 Analyzing success vs task difficulty...")
    
    for root, _, files in os.walk(base_dir):
        if "metrics.csv" in files:
            try:
                df = pd.read_csv(os.path.join(root, "metrics.csv"))
                if df.empty: continue
                
                parts = os.path.normpath(root).split(os.sep)
                vln_idx = parts.index('VLNAgent')
                mode = parts[vln_idx + 1]
                
                df.columns = [c.strip() for c in df.columns]
                success_col = next((c for c in df.columns if c.lower() == 'success'), None)
                diff_col = next((c for c in df.columns if 'geodesic' in c.lower() and 'distance' in c.lower() and 'centroid' in c.lower()), None)

                if success_col and diff_col:
                    df['Mode'] = mode
                    df[success_col] = pd.to_numeric(df[success_col], errors='coerce')
                    df[diff_col] = pd.to_numeric(df[diff_col], errors='coerce')
                    all_data.append(df[[diff_col, success_col, 'Mode']])
            except Exception as e:
                print(f" ⚠️ Skipping {root}: {e}")

    if not all_data: return

    master_df = pd.concat(all_data).dropna()

    # 3. BINNING (Grouping by Distance)
    bins = [0, 5, 10, 15, 20, 30, 100]
    labels = ['0-5m', '5-10m', '10-15m', '15-20m', '20-30m', '30m+']
    master_df['Difficulty_Bin'] = pd.cut(master_df[diff_col], bins=bins, labels=labels, include_lowest=True)

    # 4. CALCULATE BINNED SUCCESS RATE
    summary = master_df.groupby(['Mode', 'Difficulty_Bin'])[success_col].agg(['mean', 'count']).reset_index()
    summary['Success_Rate'] = summary['mean'] * 100

    # 5. SAVE DATA COPY
    master_df.to_csv(os.path.join(output_dir, "difficulty_data_assimilated.csv"), index=False)

    # 6. PLOTTING WITH GLOBAL STYLE
    apply_global_style()
    plt.figure(figsize=(10, 6))
    
    # Lineplot using the shared palette for color consistency
    ax = sns.lineplot(
        data=summary, 
        x='Difficulty_Bin', 
        y='Success_Rate', 
        hue='Mode', 
        marker='o', 
        linewidth=2.5, 
        markersize=9,
        palette=get_palette()
    )

    # Annotate sample sizes (respecting the global font scale)
    for i, row in summary.iterrows():
        if not pd.isna(row['Success_Rate']):
            plt.annotate(f"n={int(row['count'])}", 
                         (row['Difficulty_Bin'], row['Success_Rate']), 
                         textcoords="offset points", 
                         xytext=(0, 12), 
                         ha='center', 
                         fontsize=9, 
                         alpha=0.7)

    plt.ylim(-5, 115) # Leave room for 'n=' labels at the top

    # 7. FINALIZE AND SAVE
    # finalize_plot handles the title visibility based on GLOBAL_PLOTTING_STYLE["show_title"]
    finalize_plot(
        ax, 
        title="Task Scalability: Success Rate vs. Initial Geodesic Distance", 
        xlabel="Start Distance (meters)", 
        ylabel="Success Rate (%)", 
        output_path=os.path.join(output_dir, "success_vs_difficulty.png")
    )
    
    # Save high-res PDF
    # plt.savefig(os.path.join(output_dir, "success_vs_difficulty.pdf"), bbox_inches='tight')
    
    print(f"📊 Difficulty Plot generated at: {output_dir}")

if __name__ == "__main__":
    run_difficulty_pipeline()