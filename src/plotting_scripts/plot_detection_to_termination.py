import os
import pandas as pd
import matplotlib.pyplot as plt
import subprocess
import sys
import ast
# Import your global style manager
from plot_utils import apply_global_style, GLOBAL_PLOTTING_STYLE, finalize_plot, get_palette

# Auto-install seaborn if missing
try:
    import seaborn as sns
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "seaborn"])
    import seaborn as sns

def run_latency_pipeline():
    # 1. PATHS
    base_dir = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/detection_to_termination_latency"
    os.makedirs(output_dir, exist_ok=True)
    
    # 2. DATA ASSIMILATION
    all_episode_data = []
    print("📂 Calculating latency from first LVLM detection to termination...")
    
    for root, _, files in os.walk(base_dir):
        if "internal_metrics.csv" in files:
            csv_path = os.path.join(root, "internal_metrics.csv")
            try:
                df = pd.read_csv(csv_path)
                if df.empty: continue
                
                # Metadata
                parts = os.path.normpath(root).split(os.sep)
                vln_idx = parts.index('VLNAgent')
                mode = parts[vln_idx + 1]
                episode_label = parts[vln_idx + 3] if len(parts) > vln_idx + 3 else "Unknown"

                # 3. IDENTIFY FIRST DETECTION AND FINAL STEP
                first_detection_step = None
                final_step = df.iloc[-1]['Current step']
                
                for idx, row in df.iterrows():
                    try:
                        triggers = ast.literal_eval(row['State switch triggers'])
                    except:
                        triggers = []
                    
                    # Detection criteria: LVLM state transition or trigger
                    if row['Current State'] == 'VISION_TRACKING' or any('target' in str(t).lower() for t in triggers):
                        first_detection_step = row['Current step']
                        break
                
                # 4. CALCULATE LATENCY
                if first_detection_step is not None:
                    latency = final_step - first_detection_step
                    all_episode_data.append({
                        'Experiment_Mode': mode,
                        'Episode_ID': episode_label,
                        'Detection_Step': first_detection_step,
                        'Final_Step': final_step,
                        'Latency_Steps': latency
                    })
            except Exception as e:
                print(f" ⚠️ Skipping {csv_path}: {e}")

    if not all_episode_data:
        print("❌ No detections found to calculate latency.")
        return

    # 5. SAVE DATA COPY
    master_df = pd.DataFrame(all_episode_data)
    master_df.to_csv(os.path.join(output_dir, "latency_assimilated.csv"), index=False)

    # 6. PLOTTING WITH GLOBAL STYLE
    # Apply global theme (font scale, grid, context)
    apply_global_style()
    plt.figure(figsize=(10, 6))
    
    # Using the global width to slim down the boxplots
    ax = sns.boxplot(
        data=master_df,
        x='Experiment_Mode',
        y='Latency_Steps',
        hue='Experiment_Mode',
        palette=get_palette(), # Syncs colors for Hybrid/Map/Vision
        width=GLOBAL_PLOTTING_STYLE["width"],
        legend=False
    )
    
    # Strip plot for individual points
    sns.stripplot(
        data=master_df,
        x='Experiment_Mode',
        y='Latency_Steps',
        color=".25",
        size=4,
        alpha=0.4,
        jitter=True
    )

    # 7. FINALIZE AND SAVE
    # finalize_plot handles title visibility based on show_title in plot_utils.py
    finalize_plot(
        ax,
        title="Perceptual Latency: Steps from First Detection to Termination",
        xlabel="Navigation Mode",
        ylabel="Steps Taken after First Sight",
        output_path=os.path.join(output_dir, "detection_to_termination_latency.png")
    )
    
    # Save PDF version for LaTeX
    # plt.savefig(os.path.join(output_dir, "detection_to_termination_latency.pdf"), bbox_inches='tight')
    
    print(f"📊 Latency Plot generated at: {output_dir}")

if __name__ == "__main__":
    run_latency_pipeline()