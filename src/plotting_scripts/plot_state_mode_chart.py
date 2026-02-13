import os
import pandas as pd
import matplotlib.pyplot as plt
import subprocess
import sys
# Import your shared style manager
from plot_utils import apply_global_style, GLOBAL_PLOTTING_STYLE, finalize_plot, get_palette

# Auto-install seaborn if missing
try:
    import seaborn as sns
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "seaborn"])
    import seaborn as sns

def run_internal_state_pipeline():
    # 1. PATHS
    base_dir = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/internal_state_analysis"
    os.makedirs(output_dir, exist_ok=True)
    
    # 2. DATA ASSIMILATION
    all_episode_data = []
    print("📂 Starting Data Assimilation for Internal State Metrics...")
    
    state_cols = [
        'Steps in Initialization', 'Steps in Map Tracking', 
        'Steps in Vision Tracking', 'Steps in Vision Confirmation', 
        'Steps in Recovery', 'Steps in Vision Exploration'
    ]

    for root, _, files in os.walk(base_dir):
        if "internal_metrics.csv" in files:
            csv_path = os.path.join(root, "internal_metrics.csv")
            try:
                df = pd.read_csv(csv_path)
                if df.empty: continue
                last_row = df.iloc[-1]
                
                parts = os.path.normpath(root).split(os.sep)
                vln_idx = parts.index('VLNAgent')
                mode = parts[vln_idx + 1]
                episode_label = parts[vln_idx + 3] if len(parts) > vln_idx + 3 else "Unknown"
                
                episode_entry = {'Experiment_Mode': mode, 'Episode_ID': episode_label}
                for col in state_cols:
                    episode_entry[col] = last_row.get(col, 0)
                
                all_episode_data.append(episode_entry)
            except Exception as e:
                print(f" ⚠️ Skipping {csv_path}: {e}")

    if not all_episode_data:
        print("❌ No internal metrics found.")
        return

    # 3. PROCESSING
    master_df = pd.DataFrame(all_episode_data)
    mode_summary = master_df.groupby('Experiment_Mode')[state_cols].mean()
    # Convert to percentages for the stacked bar
    mode_summary_pct = mode_summary.div(mode_summary.sum(axis=1), axis=0) * 100
    mode_summary_pct.columns = [c.replace('Steps in ', '') for c in mode_summary_pct.columns]

    # 4. PLOTTING WITH GLOBAL STYLE
    apply_global_style()
    
    # We use the standard pandas plot but apply our shared width and colormap
    ax = mode_summary_pct.plot(
        kind='bar', 
        stacked=True, 
        figsize=(10, 7), 
        # Using a distinct qualitative map for states, while bars follow GLOBAL_PLOTTING_STYLE["width"]
        colormap='viridis',
        edgecolor='white',
        width=GLOBAL_PLOTTING_STYLE["width"] 
    )

    # 5. FINALIZE AND SAVE
    # finalize_plot handles title visibility and axis labels
    finalize_plot(
        ax,
        title="Operational Footprint: Share of Steps per Navigation State",
        xlabel="Experiment Mode",
        ylabel="Percentage of Total Steps (%)",
        output_path=os.path.join(output_dir, "internal_states_stacked_bar.png")
    )
    
    # Save PDF for high-res LaTeX
    # plt.savefig(os.path.join(output_dir, "internal_states_stacked_bar.pdf"), bbox_inches='tight')
    
    print(f"📊 Summary stacked bar chart generated at: {output_dir}")

if __name__ == "__main__":
    run_internal_state_pipeline()