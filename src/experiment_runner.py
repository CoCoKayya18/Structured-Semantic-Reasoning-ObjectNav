import os
import yaml
import shutil
import subprocess
import sys
import time

# --- CONFIGURATION ---
# Path to your config file (Must match what is in main.py)
CONFIG_PATH = "/workspace/configs/habitat_ovon_config.yaml"
BACKUP_PATH = "/workspace/configs/habitat_ovon_config.yaml.bak"

# Path to the script you want to run
MAIN_SCRIPT = "src/main.py"

# Experiment Definitions
EXPERIMENTS = {
    "vision_only": {
        "use_vision": True,
        "use_semantic_map": False,
        "desc": "📷 Vision Only"
    },
    "map_only": {
        "use_vision": False,
        "use_semantic_map": True,
        "desc": "🗺️ Map Only"
    },
    "hybrid": {
        "use_vision": True,
        "use_semantic_map": True,
        "desc": "🧠 Hybrid (Vision + Map)"
    }
}

def load_yaml(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)

def save_yaml(data, path):
    with open(path, 'w') as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)

def run_experiments():
    print(f"📦 Backing up config to {BACKUP_PATH}...")
    if not os.path.exists(CONFIG_PATH):
        print(f"❌ Error: Config not found at {CONFIG_PATH}")
        return
    
    # Create backup
    shutil.copy2(CONFIG_PATH, BACKUP_PATH)

    try:
        # Load the base config structure once
        base_config = load_yaml(BACKUP_PATH)
        
        # clear the base path
        base_path = base_config['agent'].get('base_data_path', base_config['agent']['data_path'])
        if os.path.exists(base_path):
            shutil.rmtree(base_path)
        os.makedirs(base_path, exist_ok=True)

        for mode_name, params in EXPERIMENTS.items():
            print(f"\n{'='*60}")
            print(f"🚀 STARTING EXPERIMENT: {mode_name.upper()}")
            print(f"ℹ️  {params['desc']}")
            print(f"{'='*60}")

            # 1. Modify Configuration
            current_config = base_config.copy()
            
            # Ensure 'agent' key exists
            if 'agent' not in current_config:
                current_config['agent'] = {}

            # Set Toggles
            current_config['agent']['use_vision'] = params['use_vision']
            current_config['agent']['use_semantic_map'] = params['use_semantic_map']
            
            # Set Output Path (So results go to separate folders)
            # This prevents overwriting the previous experiment
            base_path = current_config['agent'].get('base_data_path', current_config['agent']['data_path'])

            # Store it back once so we have a 'clean' reference for the next mode switch
            current_config['agent']['base_data_path'] = base_path

            # 2. Construct the clean output directory
            output_dir = os.path.join(base_path, mode_name)

            # 3. Update the config for the current execution
            current_config['agent']['data_path'] = output_dir

            print(f"Switching mode to: {mode_name}")
            print(f"Current Path: {current_config['agent']['data_path']}")
            
            # if path doesnt exist, create it
            os.makedirs(output_dir, exist_ok=True)
            
            print(f"📝 Updating config: vision={params['use_vision']}, map={params['use_semantic_map']}")
            print(f"📂 Output set to: {output_dir}")
            
            # Write modified config to the live path `main.py` reads
            save_yaml(current_config, CONFIG_PATH)

            # 2. Run main.py
            start_time = time.time()
            try:
                # We use sys.executable to ensure we use the same python interpreter
                subprocess.run([sys.executable, MAIN_SCRIPT], check=True)
            except subprocess.CalledProcessError as e:
                print(f"❌ Experiment '{mode_name}' FAILED with exit code {e.returncode}")
                # Optional: continue to next experiment? 
                # continue 
                break
            except KeyboardInterrupt:
                print("\n🛑 Pipeline interrupted by user.")
                break
            
            duration = (time.time() - start_time) / 60
            print(f"✅ Experiment '{mode_name}' finished in {duration:.2f} mins.")

    finally:
        # 3. Restore Backup (Runs even if code crashes)
        print(f"\n🧹 Restoring original configuration from {BACKUP_PATH}...")
        if os.path.exists(BACKUP_PATH):
            shutil.copy2(BACKUP_PATH, CONFIG_PATH)
            os.remove(BACKUP_PATH)
            print("✨ Config restored. Safe to run manually again.")
        else:
            print("⚠️ Warning: Backup file missing! Config might be stuck in modified state.")

if __name__ == "__main__":
    # Ensure pyyaml is installed
    try:
        import yaml
    except ImportError:
        print("Installing PyYAML...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "pyyaml"])
        import yaml

    run_experiments()