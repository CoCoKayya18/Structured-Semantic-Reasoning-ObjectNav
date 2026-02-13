import os
import shutil
import subprocess
import sys
import argparse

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
    parser = argparse.ArgumentParser(description="Run DualMap Pipeline")
    parser.add_argument("--scenes", nargs='*', help="List of scenes to process.")
    parser.add_argument("--steps", type=int, default=5000, help="Steps per scene")
    args = parser.parse_args()
    
    SCANNET_EXPORTED_DIR = "/workspace/data/scannet/exported"

    if args.scenes:
        target_scenes = args.scenes
    else:
        if os.path.exists(SCANNET_EXPORTED_DIR):
            # Only grab names of actual directories
            target_scenes = [
                f for f in os.listdir(SCANNET_EXPORTED_DIR) 
                if os.path.isdir(os.path.join(SCANNET_EXPORTED_DIR, f))
            ]
            target_scenes.sort()
        else:
            print(f"❌ Error: Path not found: {SCANNET_EXPORTED_DIR}")
            sys.exit(1)

    print(f"📂 Found {len(target_scenes)} scenes to process.")
    
    steps = str(args.steps)

    for scene_id in target_scenes:
        print(f"\n💎 PROCESSING SCENE: {scene_id} 💎")
        
        # 1. Generate images for THIS scene
        # run_command("src/dualmap_scripts/image_generator.py", ["--scenes", scene_id, "--steps", steps])
        
        # 2. RUN MAPPING for THIS scene
        # When this finishes, the process dies and RAM is 100% released
        run_command("src/dualmap_scripts/dualmap_mapping.py", ["--scenes", scene_id])
    
    # 3. Export Map for THIS scene
    run_command("src/dualmap_scripts/export_map.py")
    
    # 4. Build Agent Map for THIS scene
    run_command("src/dualmap_scripts/build_agent_map.py")

    print("\n✨ ALL SCENES COMPLETE ✨")

if __name__ == "__main__":
    main()