import os
import pandas as pd
import matplotlib.pyplot as plt
import subprocess
import sys
# Import your new cozy style manager
from plot_utils import apply_global_style, GLOBAL_PLOTTING_STYLE, finalize_plot, get_palette

try:
    import seaborn as sns
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "seaborn"])
    import seaborn as sns

def run_category_success_pipeline():
    # 1. PATHS
    base_dir = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/category_analysis"
    os.makedirs(output_dir, exist_ok=True)
    
    # 2. DATA ASSIMILATION
    all_data = []
    print("📂 Analyzing success rates by target category...")
    
    for root, _, files in os.walk(base_dir):
        if "metrics.csv" in files:
            try:
                df = pd.read_csv(os.path.join(root, "metrics.csv"))
                if df.empty: continue
                
                df.columns = [c.strip() for c in df.columns]
                success_col = next((c for c in df.columns if c.lower() == 'success'), None)
                goal_col = next((c for c in df.columns if 'goal' in c.lower() and 'object' in c.lower()), 'Goal_Object')

                if success_col and goal_col in df.columns:
                    # Determine Mode for labeling
                    parts = os.path.normpath(root).split(os.sep)
                    vln_idx = parts.index('VLNAgent')
                    mode = parts[vln_idx + 1]
                    
                    df[goal_col] = df[goal_col].astype(str).str.lower().str.strip()
                    df['Mode'] = mode
                    all_data.append(df[[goal_col, success_col, 'Mode']])
            except Exception as e:
                print(f" ⚠️ Skipping {root}: {e}")

    if not all_data:
        print("❌ No data found.")
        return

    master_df = pd.concat(all_data)

    # 3. GROUPING TOP CATEGORIES
    top_categories = master_df['Goal_Object'].value_counts().nlargest(8).index.tolist()
    master_df['Category_Group'] = master_df['Goal_Object'].apply(lambda x: x if x in top_categories else 'other')

    # 4. CALCULATE SUCCESS RATE
    summary = master_df.groupby(['Mode', 'Category_Group'])[success_col].mean().reset_index()
    summary[success_col] = summary[success_col] * 100 

    # 5. PLOTTING WITH GLOBAL STYLE
    # Apply the global theme (font scale, whitegrid, etc.)
    apply_global_style()
    
    # Use the shared palette to ensure 'Hybrid' is the same color everywhere
    current_palette = get_palette()

    # The 'width' from GLOBAL_PLOTTING_STYLE slims the bars
    ax = sns.barplot(
        data=summary, 
        x='Category_Group', 
        y=success_col, 
        hue='Mode',
        palette=current_palette,
        width=GLOBAL_PLOTTING_STYLE["width"]
    )

    # Add value labels (keeping your logic but matching font scale)
    for p in ax.patches:
        if p.get_height() > 0:
            ax.annotate(f'{p.get_height():.0f}%', 
                        (p.get_x() + p.get_width() / 2., p.get_height()), 
                        ha='center', va='center', xytext=(0, 7), 
                        textcoords='offset points', fontsize=10)

    plt.ylim(0, 115) # Room for labels
    plt.xticks(rotation=30)
    plt.legend(title="Mode", frameon=True)

    # 6. FINALIZE AND SAVE
    # This respects the 'show_title' toggle and standardizes labels
    finalize_plot(
        ax, 
        title="Semantic Success: Success Rate by Target Category", 
        xlabel="Object Category", 
        ylabel="Success Rate (%)", 
        output_path=os.path.join(output_dir, "category_success_rate.png")
    )
    
    print(f"📊 Category Success Plot generated at: {output_dir}")

if __name__ == "__main__":
    run_category_success_pipeline()