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

def run_lvlm_detection_pipeline():
    # 1. PATHS
    base_dir = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/lvlm_detection_analysis"
    os.makedirs(output_dir, exist_ok=True)
    
    # 2. DATA ASSIMILATION
    all_episode_data = []
    print("📂 Analyzing first LVLM visual detection steps...")
    
    for root, _, files in os.walk(base_dir):
        if "internal_metrics.csv" in files:
            csv_path = os.path.join(root, "internal_metrics.csv")
            try:
                df = pd.read_csv(csv_path)
                if df.empty: continue
                
                # Metadata extraction
                parts = os.path.normpath(root).split(os.sep)
                vln_idx = parts.index('VLNAgent')
                mode = parts[vln_idx + 1]
                episode_label = parts[vln_idx + 3] if len(parts) > vln_idx + 3 else "Unknown"

                # 3. IDENTIFY FIRST VISUAL DETECTION
                detection_step = None
                for idx, row in df.iterrows():
                    try:
                        triggers = ast.literal_eval(row['State switch triggers'])
                    except:
                        triggers = []
                    
                    # Detection criteria: Transitioned to Vision Tracking or Target Found trigger
                    if row['Current State'] == 'VISION_TRACKING' or any('target' in str(t).lower() for t in triggers):
                        detection_step = row['Current step']
                        break
                
                if detection_step is not None:
                    all_episode_data.append({
                        'Experiment_Mode': mode,
                        'Episode_ID': episode_label,
                        'LVLM_Detection_Step': detection_step
                    })
            except Exception as e:
                print(f" ⚠️ Skipping {csv_path}: {e}")

    if not all_episode_data:
        print("❌ No LVLM visual detections found.")
        return

    # 4. SAVE DATA COPY
    master_df = pd.DataFrame(all_episode_data)
    master_df.to_csv(os.path.join(output_dir, "lvlm_detection_assimilated.csv"), index=False)

    # 5. PLOTTING WITH GLOBAL STYLE
    # Apply global font scale and theme
    apply_global_style()
    plt.figure(figsize=(12, 7))
    
    # Histogram with KDE using the shared palette
    ax = sns.histplot(
        data=master_df,
        x='LVLM_Detection_Step',
        hue='Experiment_Mode',
        kde=True,
        element="step",
        palette=get_palette(), # Syncs colors across your 19 scripts
        alpha=0.4
    )

    # 6. FINALIZE AND SAVE
    # finalize_plot handles the title visibility toggle from plot_utils.py
    finalize_plot(
        ax, 
        title="LVLM Visual Perception: Step of First Goal Detection", 
        xlabel="Step Number (When Goal entered RGB View)", 
        ylabel="Episode Count", 
        output_path=os.path.join(output_dir, "lvlm_detection_histogram.png")
    )
    
    # High-res PDF for LaTeX
    # plt.savefig(os.path.join(output_dir, "lvlm_detection_histogram.pdf"), bbox_inches='tight')
    
    print(f"📊 LVLM Detection Plot generated at: {output_dir}")

if __name__ == "__main__":
    run_lvlm_detection_pipeline()