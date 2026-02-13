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

def map_failure_reason(reason):
    """Standardizes raw failure reasons into the requested categories."""
    reason = str(reason).lower()
    if 'timeout' in reason: return 'Timeout'
    elif 'recovery' in reason: return 'Recovery failure'
    elif 'confirmation' in reason: return 'Confirmation failure'
    elif 'unreachable' in reason or 'map target' in reason: return 'Map target unreachable'
    elif 'a-star' in reason or 'astar' in reason: return 'Repeated A* failure'
    elif 'success' in reason or 'reached' in reason: return 'Success'
    else: return 'Other/Unknown'

def run_failure_reason_pipeline():
    # 1. PATHS
    base_dir = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/failure_reason_analysis"
    os.makedirs(output_dir, exist_ok=True)
    
    # 2. DATA ASSIMILATION
    all_episode_data = []
    print("📂 Starting Data Assimilation for Failure Reasons...")
    
    if not os.path.exists(base_dir):
        print(f"❌ Error: Base directory {base_dir} not found.")
        return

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
                
                raw_reason = last_row.get('Failure reason', 'Unknown')
                std_reason = map_failure_reason(raw_reason)
                
                all_episode_data.append({
                    'Experiment_Mode': mode,
                    'Episode_ID': episode_label,
                    'Standardized_Reason': std_reason
                })
            except Exception as e:
                print(f" ⚠️ Skipping {csv_path}: {e}")

    if not all_episode_data:
        print("❌ No failure reason data found.")
        return

    # 3. PROCESSING
    master_df = pd.DataFrame(all_episode_data)
    failure_df = master_df[master_df['Standardized_Reason'] != 'Success'].copy()
    
    if failure_df.empty:
        print("ℹ️ Note: No failed episodes found.")
        return

    # Group counts for the bar chart
    reason_counts = failure_df.groupby(['Experiment_Mode', 'Standardized_Reason']).size().reset_index(name='Count')

    # 4. PLOTTING BAR CHART
    apply_global_style()
    plt.figure(figsize=(12, 7))
    
    # Using the global width to slim down the bars
    ax = sns.barplot(
        data=reason_counts, 
        x='Standardized_Reason', 
        y='Count', 
        hue='Experiment_Mode',
        palette=get_palette(), # Syncs colors (Hybrid/Map/Vision)
        width=GLOBAL_PLOTTING_STYLE["width"]
    )

    plt.xticks(rotation=20)
    plt.legend(title="Experiment Mode", frameon=True)

    # Use finalize_plot for the bar chart to handle PNG/PDF saving and title toggling
    finalize_plot(
        ax, 
        title="Failure Reason Distribution: Comparison by Mode", 
        xlabel="Failure Category", 
        ylabel="Number of Failed Episodes", 
        output_path=os.path.join(output_dir, "failure_reason_bar.png")
    )

    # 5. PIE CHARTS (One per Mode)
    modes = failure_df['Experiment_Mode'].unique()
    for mode in modes:
        mode_data = failure_df[failure_df['Experiment_Mode'] == mode]
        counts = mode_data['Standardized_Reason'].value_counts()
        
        # Create new figure for each pie chart
        fig, ax_pie = plt.subplots(figsize=(8, 8))
        
        ax_pie.pie(
            counts, 
            labels=counts.index, 
            autopct='%1.1f%%', 
            startangle=140, 
            colors=sns.color_palette("Set3"), 
            wedgeprops={'edgecolor': 'w', 'linewidth': 1}
        )
        
        # We also use finalize_plot here to get the same PNG+PDF output for every pie
        finalize_plot(
            ax_pie, 
            title=f"Failure Breakdown: {mode}", 
            xlabel="", 
            ylabel="", 
            output_path=os.path.join(output_dir, f"failure_pie_{mode}.png")
        )

    print(f"📊 Failure analysis plots generated at: {output_dir}")

if __name__ == "__main__":
    run_failure_reason_pipeline()