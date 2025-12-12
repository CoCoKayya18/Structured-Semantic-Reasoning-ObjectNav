import os
import sys
import glob
import argparse
import numpy as np

# --- FORCE PATH ---
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def build_maps():
    print("--- STARTING OFFLINE MAP BUILDER ---")
    
    images_root = "data/dualmapImages"
    maps_root = "data/maps"
    
    if not os.path.exists(images_root):
        print(f"❌ Error: No image data found at {images_root}")
        return

    # 1. Initialize Wrapper
    try:
        from dualmap_wrapper import LightweightDualMap
        # This loads configs/dualmap.yaml and applies the depth_scale: 1000.0 fix
        mapper = LightweightDualMap("configs/dualmap.yaml")
        print("✅ DualMap Wrapper Loaded.")
    except ImportError as e:
        print(f"❌ Failed to load DualMap wrapper: {e}")
        return
    except Exception as e:
        print(f"❌ DualMap Init Failed: {e}")
        import traceback
        traceback.print_exc()
        return

    # 2. Find Scenes
    scene_dirs = [d for d in glob.glob(os.path.join(images_root, "*")) 
                  if os.path.isdir(d) and os.path.exists(os.path.join(d, "rgb"))]
    
    if not scene_dirs:
        print(f"⚠️ No valid scene datasets found in {images_root}")
        return
    
    print(f"Found {len(scene_dirs)} scenes to process.")

    # 3. Process Loop
    for i, scene_dir in enumerate(scene_dirs):
        scene_name = os.path.basename(scene_dir)
        print(f"\n🗺️  [{i+1}/{len(scene_dirs)}] Processing Scene: {scene_name}")
        
        try:
            # A. Process the data (Reads images, passes raw millimeters to DualMap)
            mapper.process_stored_episode(scene_dir)
            
            # B. Save the result
            save_dir = os.path.join(maps_root, scene_name)
            
            # Run global refinement (Merge local maps)
            mapper.finalize()
            # Save to disk
            mapper.save_map(save_dir)
            
            if os.path.exists(save_dir) and os.listdir(save_dir):
                print(f"   ✅ Success: Map saved to {save_dir}")
            else:
                print(f"   ❌ Error: Map folder was not created or is empty.")
                
        except Exception as e:
            print(f"   ❌ Failed to process {scene_name}: {e}")
            import traceback
            traceback.print_exc()

    print("\n🎉 All tasks finished.")
    os._exit(0)

if __name__ == "__main__":
    build_maps()