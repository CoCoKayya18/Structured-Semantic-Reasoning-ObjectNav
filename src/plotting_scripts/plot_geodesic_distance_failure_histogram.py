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

def run_geodesic_distance_pipeline():
    # 1. PATHS
    base_dir = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/geodesic_distance_failures"
    os.makedirs(output_dir, exist_ok=True)
    
    # 2. DATA ASSIMILATION
    all_rows = []
    print("📂 Starting Data Assimilation for FAILURE Proximity...")
    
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
                    
                    # Filter for FAILURES ONLY [Success == 0]
                    success_col = next((c for c in df.columns if c.lower() == 'success'), None)
                    if success_col:
                        df = df[df[success_col] == 0]
                    
                    if df.empty:
                        continue

                    # Extract Distance
                    target_col = next((c for c in ['Dist_to_Goal', 'Distance_to_Goal'] if c in df.columns), None)
                    
                    if target_col:
                        df['Experiment_Mode'] = mode
                        df['Failure_Dist'] = df[target_col]
                        all_rows.append(df[['Experiment_Mode', 'Failure_Dist']])
                except Exception as e:
                    print(f" ⚠️ Skipping {csv_path}: {e}")

    if not all_rows:
        print("❌ No failure data found.")
        return

    # 3. SAVE MASTER CSV
    assimilated_df = pd.concat(all_rows, ignore_index=True)
    data_copy_path = os.path.join(output_dir, "failure_distances_assimilated.csv")
    assimilated_df.to_csv(data_copy_path, index=False)

    # 4. PLOTTING WITH GLOBAL STYLE
    # Apply global theme (font scale, grid, context)
    apply_global_style()
    plt.figure(figsize=(10, 6))
    
    # Histogram using the shared palette for mode consistency
    ax = sns.histplot(
        data=assimilated_df,
        x='Failure_Dist',
        hue='Experiment_Mode',
        kde=True,
        element="step",
        palette=get_palette(), # Syncs colors for Hybrid/Map/Vision
        alpha=0.4,
        bins=25,
        common_norm=False 
    )

    # 5. FINALIZE AND SAVE
    # finalize_plot handles title visibility based on show_title in plot_utils.py
    finalize_plot(
        ax,
        title="Proximity of Failed Episodes: How close did we get?",
        xlabel="Final Distance to Goal (meters) - FAILURES ONLY",
        ylabel="Density of Failures",
        output_path=os.path.join(output_dir, "failure_proximity_histogram.png")
    )
    
    # Save high-res PDF
    # plt.savefig(os.path.join(output_dir, "failure_proximity_histogram.pdf"), bbox_inches='tight')
    
    print(f"📊 Failure Proximity Histogram generated at: {output_dir}")

if __name__ == "__main__":
    run_geodesic_distance_pipeline()