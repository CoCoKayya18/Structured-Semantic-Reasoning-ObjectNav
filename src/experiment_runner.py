import os
import yaml
import shutil
import subprocess
import sys
import time
import argparse

# --- ARGUMENT PARSER FOR PARALLEL RUNS ---
parser = argparse.ArgumentParser()
parser.add_argument("--instance", choices=["A", "B", "C"], required=True, 
                    help="A: Map+Vision Serialized, B: Hybrid Priority, C: All")
args = parser.parse_args()

# --- CONFIGURATION ---
# We use a specific config path for each instance to avoid race conditions
CONFIG_PATH = f"/workspace/configs/habitat_ovon_config_{args.instance}.yaml"
TEMPLATE_CONFIG = "/workspace/configs/habitat_ovon_config.yaml"
BACKUP_PATH = f"/workspace/configs/habitat_ovon_config_{args.instance}.yaml.bak"
MAIN_SCRIPT = "src/main.py"

# Split workloads based on your 24GB VRAM strategy
if args.instance == "A":
    EXPERIMENTS = {
        "map_only": {"use_vision": False, "use_semantic_map": True, "desc": "🗺️ Map Only"},
        "vision_only": {"use_vision": True, "use_semantic_map": False, "desc": "📷 Vision Only"}
    }
elif args.instance == "B":
    EXPERIMENTS = {
        "hybrid": {"use_vision": True, "use_semantic_map": True, "desc": "🧠 Hybrid (Vision + Map)"}
    }
elif args.instance == "C":
    EXPERIMENTS = {
        # "map_only": {"use_vision": False, "use_semantic_map": True, "desc": "🗺️ Map Only"},
        "vision_only": {"use_vision": True, "use_semantic_map": False, "desc": "📷 Vision Only"}
        # "hybrid": {"use_vision": True, "use_semantic_map": True, "desc": "🧠 Hybrid (Vision + Map)"}
    }

plotting_scripts = [
    "src/plotting_scripts/plot_success_rates.py", "src/plotting_scripts/plot_spl_distribution.py",
    "src/plotting_scripts/plot_soft_spl_distribution.py", "src/plotting_scripts/plot_collision_distribution.py",
    "src/plotting_scripts/plot_geodesic_distance_failure_histogram.py", "src/plotting_scripts/plot_steps_to_success.py",
    "src/plotting_scripts/plot_state_mode_chart.py", "src/plotting_scripts/plot_state_switching.py",
    "src/plotting_scripts/plot_recovery_analysis.py", "src/plotting_scripts/plot_failure_reasons.py",
    "src/plotting_scripts/plot_stuck_events.py", "src/plotting_scripts/plot_vision_confirmation_entry.py",
    "src/plotting_scripts/plot_confirmation_success.py", "src/plotting_scripts/plot_confirmation_steps_distribution.py",
    "src/plotting_scripts/plot_first_detection_distribution.py", "src/plotting_scripts/plot_detection_to_termination.py",
    "src/plotting_scripts/plot_vision_loss.py", "src/plotting_scripts/plot_category_success.py",
    "src/plotting_scripts/plot_difficulty_analysis.py"
]

def load_yaml(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)

def save_yaml(data, path):
    with open(path, 'w') as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)

def run_experiments():
    start_all = time.time() 
    print(f"📦 Instance {args.instance}: Backing up config template...")
    
    if not os.path.exists(TEMPLATE_CONFIG):
        print(f"❌ Error: Template config not found at {TEMPLATE_CONFIG}")
        return
    
    # Create the instance-specific config from the template
    shutil.copy2(TEMPLATE_CONFIG, CONFIG_PATH)
    shutil.copy2(CONFIG_PATH, BACKUP_PATH)

    try:
        base_config = load_yaml(BACKUP_PATH)
        base_path = base_config['agent'].get('base_data_path', base_config['agent']['data_path'])
        os.makedirs(base_path, exist_ok=True)

        for idx, (mode_name, params) in enumerate(EXPERIMENTS.items(), 1):
            mode_start = time.time()
            elapsed_h = (time.time() - start_all) / 3600
            
            print(f"\n{'#'*75}")
            print(f"⏱️  INSTANCE {args.instance} | ELAPSED: {elapsed_h:.2f}h")
            print(f"🚀 RUNNING {idx}/{len(EXPERIMENTS)}: {mode_name.upper()}")
            print(f"ℹ️  Configuration: {params['desc']}")
            print(f"{'#'*75}\n")

            current_config = base_config.copy()
            current_config['agent']['use_vision'] = params['use_vision']
            current_config['agent']['use_semantic_map'] = params['use_semantic_map']
            
            # THE SPEED UP: Disable Video/HUD
            current_config['agent']['render_video'] = False 
            
            output_dir = os.path.join(base_path, mode_name)
            current_config['agent']['data_path'] = output_dir
            os.makedirs(output_dir, exist_ok=True)
            
            save_yaml(current_config, CONFIG_PATH)

            try:
                # IMPORTANT: Pass the custom config path to main.py
                subprocess.run([sys.executable, MAIN_SCRIPT, "--config", CONFIG_PATH], check=True)
                
                mode_duration = (time.time() - mode_start) / 60
                print(f"✅ Success: {mode_name} completed in {mode_duration:.2f} mins.")
                
            except subprocess.CalledProcessError as e:
                print(f"⚠️  WARNING: {mode_name} CRASHED. Skipping to next...")
                continue 
                
            except KeyboardInterrupt:
                print("\n🛑 Manual Stop: Exiting.")
                break
            
        print(f"\n🏁 INSTANCE {args.instance} FINISHED. TOTAL TIME: {(time.time()-start_all)/3600:.2f}h")
        
        # Only run plotting on the Priority Run (Instance B) to avoid file conflicts
        if args.instance == "B":
            print("\n📈 Running Plotting Scripts...")
            for script in plotting_scripts:
                try:
                    subprocess.run([sys.executable, script], check=True)
                except Exception:
                    print(f"📉 Plotting Failed for {script}")

    finally:
        if os.path.exists(BACKUP_PATH):
            os.remove(CONFIG_PATH)
            os.remove(BACKUP_PATH)
            print("✨ Environment cleaned.")

if __name__ == "__main__":
    run_experiments()