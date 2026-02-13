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

def run_confirmation_success_pipeline():
    # 1. PATHS
    base_dir = "/workspace/data/VLNAgent"
    output_dir = "/workspace/data/plots_for_thesis/confirmation_success"
    os.makedirs(output_dir, exist_ok=True)
    
    # 2. DATA ASSIMILATION
    all_data = []
    print("📂 Analyzing Confirmation-to-Success conversion rates...")
    
    for root, _, files in os.walk(base_dir):
        if "internal_metrics.csv" in files and "metrics.csv" in files:
            try:
                df_internal = pd.read_csv(os.path.join(root, "internal_metrics.csv"))
                df_main = pd.read_csv(os.path.join(root, "metrics.csv"))
                
                if df_internal.empty or df_main.empty: continue
                
                # Determine Mode
                parts = os.path.normpath(root).split(os.sep)
                vln_idx = parts.index('VLNAgent')
                mode = parts[vln_idx + 1]
                
                # Logic: Did it EVER enter confirmation?
                df_internal['is_conf'] = df_internal['Current State'] == 'VISION_CONFIRMATION'
                df_internal['conf_entry'] = (df_internal['is_conf']) & (df_internal['is_conf'].shift(1) != True)
                total_entries = df_internal['conf_entry'].sum()
                
                success_key = next((c for c in df_main.columns if c.lower() == 'success'), None)
                is_success = df_main.iloc[-1][success_key] > 0.9 if success_key else False
                
                all_data.append({
                    'Experiment_Mode': mode,
                    'Entries': total_entries,
                    'Succeeded': is_success
                })
            except Exception as e:
                print(f" ⚠️ Skipping {root}: {e}")

    if not all_data:
        print("❌ No data found with both internal and main metrics.")
        return

    # 3. PROCESSING
    master_df = pd.DataFrame(all_data)
    stats = []
    for mode in master_df['Experiment_Mode'].unique():
        mode_df = master_df[master_df['Experiment_Mode'] == mode]
        total_entries = mode_df['Entries'].sum()
        total_successes = mode_df['Succeeded'].sum()
        
        rate = (total_successes / total_entries * 100) if total_entries > 0 else 0
        stats.append({'Mode': mode, 'Success_Rate': rate, 'Total_Entries': total_entries})

    summary_df = pd.DataFrame(stats)
    summary_df.to_csv(os.path.join(output_dir, "confirmation_success_summary.csv"), index=False)

    # 4. PLOTTING WITH GLOBAL STYLE
    apply_global_style()
    plt.figure(figsize=(10, 6))
    
    # Using the global width and shared palette for visual consistency
    ax = sns.barplot(
        data=summary_df, 
        x='Mode', 
        y='Success_Rate', 
        palette=get_palette(),
        width=GLOBAL_PLOTTING_STYLE["width"]
    )
    
    # Add percentage labels
    for p in ax.patches:
        if p.get_height() > 0:
            ax.annotate(f'{p.get_height():.1f}%', 
                        (p.get_x() + p.get_width() / 2., p.get_height()), 
                        ha='center', va='center', xytext=(0, 9), 
                        textcoords='offset points', fontweight='bold',
                        fontsize=10)

    plt.ylim(0, 115) # Leave room for labels

    # 5. FINALIZE AND SAVE
    # finalize_plot handles title visibility based on show_title in plot_utils.py
    finalize_plot(
        ax, 
        title="Confirmation Precision: Entry-to-Success Conversion Rate", 
        xlabel="Navigation Mode", 
        ylabel="Success Rate per State Entry (%)", 
        output_path=os.path.join(output_dir, "confirmation_success_rate.png")
    )
    
    # Save high-res PDF
    # plt.savefig(os.path.join(output_dir, "confirmation_success_rate.pdf"), bbox_inches='tight')
    
    print(f"📊 Confirmation Success Rate generated at: {output_dir}")

if __name__ == "__main__":
    run_confirmation_success_pipeline()