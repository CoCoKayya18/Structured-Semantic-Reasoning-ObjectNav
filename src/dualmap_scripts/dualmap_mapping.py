import os
import resource

# --- CRITICAL PERFORMANCE FIX: LIMIT THREADS & MEMORY ---
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"
os.environ["VECLIB_MAXIMUM_THREADS"] = "8"
os.environ["NUMEXPR_NUM_THREADS"] = "8"
os.environ["MALLOC_TRIM_THRESHOLD_"] = "0"
# -----------------------------------------------

import sys
import ast
import logging
import glob
import gc
import ctypes
import urllib.request
from omegaconf import OmegaConf
from tqdm import tqdm

# --- MEMORY SAFETY FUSE ---
def set_memory_limit(max_gb):
    try:
        max_bytes = max_gb * 1024 * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (max_bytes, max_bytes))
        print(f"[Runner] 🛡️ RAM Usage Cap set to {max_gb} GB")
    except Exception as e:
        print(f"[Runner] ⚠️ Could not set RAM limit: {e}")

set_memory_limit(30)  # Set max RAM to 30 GB

print(f"[Runner] 🚀 Script Started (Corrected Intrinsics: 320.0).")

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# --- HELPER: Create Dummy Configs ---
def ensure_dummy_configs():
    os.makedirs("configs", exist_ok=True)
    
    with open("configs/dummy_dataset.yaml", "w") as f:
        f.write("# Dummy Dataset Config\n")
        f.write("dataset_name: scannet\n")
        # CRITICAL FIX: f = 320.0 for 640x480 90 deg
        f.write("camera_params:\n")
        f.write("  image_height: 480\n")
        f.write("  image_width: 640\n")
        f.write("  fx: 320.0\n") 
        f.write("  fy: 320.0\n")
        f.write("  cx: 320.0\n")
        f.write("  cy: 240.0\n")
        f.write("  png_depth_scale: 5000.0\n")
    
    if not os.path.exists("configs/logging.yaml"):
        with open("configs/logging.yaml", "w") as f:
            f.write("version: 1\n")
            f.write("disable_existing_loggers: False\n")
    
    if not os.path.exists("configs/dummy_gt.yaml"):
        with open("configs/dummy_gt.yaml", "w") as f:
            f.write("# Dummy GT\n")

ensure_dummy_configs()

# --- HELPER: Validate Model Path ---
def ensure_model_exists(model_path):
    if not model_path: return
    if not os.path.isabs(model_path): model_path = os.path.abspath(model_path)
    
    if not os.path.exists(model_path):
        print(f"[Runner] ⬇️ Model missing at {model_path}. Attempting download...")
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        try:
            url = "https://github.com/ultralytics/assets/releases/download/v8.2.0/FastSAM-x.pt"
            print(f"[Runner]    Downloading from {url}...")
            urllib.request.urlretrieve(url, model_path)
            print("[Runner] ✅ Download complete.")
        except Exception as e:
            print(f"[Runner] ❌ Failed to download model: {e}")
            sys.exit(1)

# --- MAIN LOGIC ---

# # 1. APPLY PATCHES FIRST
# try:
#     import dualmap_patches
#     dualmap_patches.apply_patches()
# except ImportError as e:
#     print(f"[Runner] ❌ Failed to import patches: {e}")
#     sys.exit(1)

# 2. Setup DualMap Imports
try:
    sys.path.append("/opt/DualMap")
    from dualmap.core import Dualmap
    from utils.dataset import dataset_initialization
    from utils.time_utils import timing_context
    from utils.types import DataInput
    print("[Runner] ✅ Core Components Imported Successfully.")
except ImportError as e:
    print(f"[Runner] ❌ Failed to import Core: {e}")
    sys.exit(1)

# 3. Runner Class
class Runner:
    def __init__(self, cfg):
        self.cfg = cfg

        logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
        
        if self.cfg.use_fastsam:
            if hasattr(self.cfg, 'sam') and hasattr(self.cfg.sam, 'model_path'):
                ensure_model_exists(self.cfg.sam.model_path)
        
        self.dualmap = Dualmap(self.cfg) # Pass modified config
        self.dataset = dataset_initialization(self.cfg)
        
    def run(self):
        print(f"[Runner] 🎬 Starting processing for {len(self.dataset)} frames...")
        
        for image_idx in tqdm(range(len(self.dataset)), desc="Processing"):
            time_stamp = self.dataset.time_stamps[image_idx]
            curr_pose = self.dataset.poses[image_idx].cpu().numpy()

            if self.cfg.use_stride:
                is_keyframe = True
                kf_idx = image_idx
            else:
                is_keyframe = self.dualmap.check_keyframe(time_stamp, curr_pose)
                kf_idx = self.dualmap.get_keyframe_idx()

            if not is_keyframe:
                continue

            color, color_name = self.dataset.get_color(image_idx)
            depth = self.dataset.get_depth(image_idx)
            intrinsics = self.dataset.get_intrinsics(image_idx)

            curr_data = DataInput(
                idx=kf_idx, color=color, depth=depth, color_name=color_name,
                intrinsics=intrinsics, pose=curr_pose,
            )

            with timing_context("Time Per Frame", self.dualmap):
                if self.cfg.use_parallel:
                    self.dualmap.parallel_process(curr_data)
                else:
                    self.dualmap.sequential_process(curr_data)

            del curr_data, color, depth
            
            # Frequent GC for Turbo Mode
            if image_idx % 2 == 0:
                gc.collect()
                try: ctypes.CDLL("libc.so.6").malloc_trim(0)
                except: pass

        if self.cfg.use_end_process:
            print("[Runner] 🧹 Finalizing Map (Global Refinement)...")
            self.dualmap.end_process()
            print("[Runner] ✅ Done.")

def main():
    print("--- STARTING NATIVE DUALMAP RUNNER ---")
    
    data_root = os.path.abspath("data/scannet/exported")
    print(f"[Runner] Searching for data in: {data_root}")
    
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenes", nargs='+', help="List of scenes to process")
    args = parser.parse_args()

    data_root = os.path.abspath("data/scannet/exported")
    
    # If you provide specific scenes, use those. Otherwise, find all.
    if args.scenes:
        scenes = [os.path.join(data_root, s) for s in args.scenes]
    else:
        scenes = [d for d in glob.glob(os.path.join(data_root, "*")) if os.path.isdir(d)]
    
    # scenes = [d for d in glob.glob(os.path.join(data_root, "*")) if os.path.isdir(d)]
    
    if not scenes:
        print(f"❌ No scenes found in {data_root}")
        return

    config_path = os.path.abspath("configs/dualmap_native_scannet.yaml")
    if not os.path.exists(config_path):
        print(f"❌ Config file not found: {config_path}")
        return

    # Load Base Config once
    base_cfg_original = OmegaConf.load(config_path)
    base_cfg_original.config_file_path = config_path
    
    # Configure global loader path
    base_cfg_original.dataset_path = os.path.dirname(data_root)
    print(f"[Runner] Configured Loader Path: {base_cfg_original.dataset_path} (Loader will append /exported)")

    for scene_path in scenes:
        scene_id = os.path.basename(scene_path)
        print(f"\n🗺️  Running Scene: {scene_id}")
        
        # 1. Clone config for this scene (so we don't mess up the original)
        scene_cfg = base_cfg_original.copy()
        scene_cfg.scene_id = scene_id
        
        # 2. Define Scene-Specific Output Path
        # Example: output/maps/00831-yr17PDCnDDW/
        scene_output_dir = os.path.join("data", "dualmap", "output", "maps", scene_id)
        
        # --- CLEANUP BLOCK ---
        import shutil
        completion_marker = os.path.join(scene_output_dir, "layout.pcd")
        
        if os.path.exists(completion_marker):
            print(f"[Runner] ⏩ Skipping {scene_id}: Found finished map.")
            continue  # <--- Jumps to the next scene immediately
            
        # If the folder exists but 'layout.pcd' is missing, it means the previous run crashed.
        # We must clean it up to start fresh.
        if os.path.exists(scene_output_dir):
            print(f"[Runner] 🧹 Cleaning incomplete/corrupted directory: {scene_output_dir}")
            import shutil
            try:
                shutil.rmtree(scene_output_dir)
            except Exception as e:
                print(f"[Runner] ⚠️ Warning: {e}")
        # -----------------------------------
        
        # 3. Update Config Paths
        scene_cfg.map_save_path = scene_output_dir
        scene_cfg.detection_path = os.path.join(scene_output_dir, "detections")
        
        # Ensure folders exist
        os.makedirs(scene_output_dir, exist_ok=True)
        os.makedirs(scene_cfg.detection_path, exist_ok=True)
        
        print(f"[Runner]    -> Saving map to: {scene_output_dir}")
        
        try:
            print(f"   -> Initializing Runner...")
            runner = Runner(scene_cfg) # Pass the specific config
            print(f"   -> Starting Run Loop...")
            runner.run()
            print(f"✅ Finished: {scene_id}")
        except MemoryError:
            print(f"❌ OUT OF MEMORY: Scene {scene_id} hit the 40GB Limit!")
        except Exception as e:
            print(f"❌ Failed: {scene_id} -> {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    main()