import os
import shutil
import subprocess
import sys

# --- CONFIGURATION ---
STEPS_PER_SCENE = 2000       
SINGLE_SCENE_ONLY = False  # Set to True to only process a single scene for testing   
# ---------------------

# UPDATED PATH: workspace/data/dualmap/output/maps
OUTPUT_MAPS_DIR = "data/dualmap/output/maps"
SCANNET_EXPORTED_DIR = "data/scannet/exported"
PYTHON = sys.executable

def clean_dir(path):
    """Deletes and recreates a directory."""
    if os.path.exists(path):
        print(f"🧹 Cleaning: {path}")
        try:
            shutil.rmtree(path)
        except Exception as e:
            print(f"⚠️  Warning: Could not fully delete {path}: {e}")
    
    os.makedirs(path, exist_ok=True)
    print(f"✅ Created empty: {path}")

def run_command(script, args=[]):
    """Runs a python script and waits for it to finish."""
    cmd = [PYTHON, script] + args
    print(f"\n" + "="*50)
    print(f"🚀 RUNNING: {script}")
    print(f"   Args: {args}")
    print("="*50 + "\n")
    
    try:
        if not os.path.exists(script):
            print(f"❌ Script not found: {script}")
            # Fallback check for export_map location
            if "export_map.py" in script and os.path.exists("src/export_map.py"):
                 script = "src/export_map.py"
                 cmd = [PYTHON, script] + args
                 print(f"   -> Found at {script}")
            else:
                 sys.exit(1)
            
        ret = subprocess.call(cmd)
        if ret != 0:
            print(f"\n❌ Error: {script} failed with exit code {ret}")
            sys.exit(ret)
        print(f"\n✅ Finished: {script}")
        
    except KeyboardInterrupt:
        print("\n🛑 Pipeline interrupted by user.")
        sys.exit(130)

def main():
    print("==========================================")
    print("      IMAGE TO DUALMAP PIPELINE")
    print("==========================================")
    
    # 1. Clear Directories
    # clean_dir(OUTPUT_MAPS_DIR)
    # clean_dir(SCANNET_EXPORTED_DIR)
    
    # 2. Generate Images
    gen_args = ["--steps", str(STEPS_PER_SCENE)]
    if SINGLE_SCENE_ONLY:
        gen_args.append("--single-scene")
        
    # run_command("src/dualmap_scripts/image_generator.py", gen_args)
    # run_command("src/dualmap_scripts/image_generator_debugging.py", gen_args)
    
    # 3. Run Mapping
    run_command("src/dualmap_scripts/dualmap_mapping.py")
    
    # 4. Export Map
    run_command("src/dualmap_scripts/export_map.py")
    
    # # 4.1 Check VLN Readyness
    # run_command("src/dualmap_scripts/check_vln_readyness.py")
    
    # 5. Build Agent Map
    run_command("src/dualmap_scripts/build_agent_map.py")
    
    
    print("\n✨ PIPELINE COMPLETE ✨")
    print(f"Check {OUTPUT_MAPS_DIR} for results.")

if __name__ == "__main__":
    main()