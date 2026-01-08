import os
import warnings

os.environ["MAGNUM_LOG"] = "quiet"
os.environ["HABITAT_SIM_LOG"] = "quiet"
warnings.filterwarnings("ignore")

import habitat
import cv2
import numpy as np
from omegaconf import OmegaConf, ListConfig
import habitat.sims.habitat_simulator.habitat_simulator as hs_module
from agent import VLNAgent
from tools import get_current_pose
import tools

# Monkey Patch
_orig_overwrite_config = hs_module.overwrite_config
def _patched_overwrite_config(config_to, config_from, config_keys=None, **kwargs):
    try: _orig_overwrite_config(config_to, config_from, config_keys, **kwargs)
    except TypeError:
        keys = config_keys or config_from.keys()
        for key in keys:
            target_attr = key if hasattr(config_to, key) else key.lower()
            if not hasattr(config_to, target_attr): continue
            val = config_from[key]
            if isinstance(val, ListConfig): val = list(val)
            try: setattr(config_to, target_attr, val)
            except Exception: pass
hs_module.overwrite_config = _patched_overwrite_config

try: import ovon
except ImportError: pass

def run_experiment():
    print("--- STARTING VLN EXPERIMENT ---")

    yaml_config_path = "/workspace/configs/habitat_ovon_config.yaml"
    dataset_dir = "data/datasets/ovon/hm3d/val_seen/content"
    if not os.path.exists(yaml_config_path): return
    
    import glob
    all_files = glob.glob(os.path.join(dataset_dir, "*.json.gz"))
    valid_files = [f for f in all_files if not os.path.basename(f).startswith("._")]
    valid_files.sort(key=lambda x: os.path.getsize(x), reverse=True)
    data_path = valid_files[0]

    config = habitat.get_config(
        config_path=yaml_config_path,
        overrides=[f"habitat.dataset.data_path={data_path}"]
    )

    env = habitat.Env(config=config)
    obs = env.reset()
    episode = env.current_episode
    scene_hash = os.path.basename(os.path.dirname(episode.scene_id))
    
    def print_full_semantic_info(sim):
        """
        Dumps all available semantic metadata from the Habitat simulator.
        Fixed compatibility for method vs property access.
        """
        if not hasattr(sim, "semantic_scene") or sim.semantic_scene is None:
            print("⚠️ CRITICAL: No Semantic Scene loaded in Simulator.")
            return

        scene = sim.semantic_scene
        print(f"\n================ 🔍 HABITAT SEMANTIC REPORT ================")
        
        # --- 1. LEVELS (Floors) ---
        if hasattr(scene, "levels") and scene.levels:
            print(f"🏢 LEVELS: {len(scene.levels)}")
            for i, level in enumerate(scene.levels):
                # SAFE ACCESS: Check if center is a method or property
                center_attr = level.aabb.center
                center = center_attr() if callable(center_attr) else center_attr
                
                print(f"   • Level {i}: ID={level.id}, Height(Y)={center[1]:.2f}m")
        else:
            print("🏢 LEVELS: [EMPTY] (Simulator has no floor annotations)")

        # --- 2. REGIONS (Rooms) ---
        if hasattr(scene, "regions") and scene.regions:
            print(f"\n🏠 REGIONS (Rooms): {len(scene.regions)}")
            for i, region in enumerate(scene.regions):
                # Safe Category Name Access
                if region.category:
                    cat_attr = region.category.name
                    label = cat_attr() if callable(cat_attr) else cat_attr
                else:
                    label = "N/A"

                # SAFE POS ACCESS
                center_attr = region.aabb.center
                pos = center_attr() if callable(center_attr) else center_attr
                
                print(f"   • Room {i} ({label}): ID={region.id}, Center=[{pos[0]:.1f}, {pos[1]:.1f}, {pos[2]:.1f}]")
                
                if i >= 4: 
                    print(f"     ... and {len(scene.regions) - 5} more.")
                    break
        else:
            print("\n🏠 REGIONS: [EMPTY] (Simulator has no room annotations)")

        # --- 3. OBJECTS ---
        if hasattr(scene, "objects") and scene.objects:
            print(f"\n📦 OBJECTS: {len(scene.objects)} total")
            
            # Calculate stats
            from collections import Counter
            categories = []
            for obj in scene.objects:
                if obj.category:
                    cat_attr = obj.category.name
                    cat_name = cat_attr() if callable(cat_attr) else cat_attr
                    categories.append(cat_name)
            
            # ✅ FIX: This must be OUTSIDE the loop
            stats = Counter(categories)
            print(f"   📊 Top 5 Categories: {stats.most_common(5)}")
            
            print("   🔍 First 5 Objects Sample:")
            for i, obj in enumerate(scene.objects[:5]):
                if obj.category:
                    cat_attr = obj.category.name
                    cat = cat_attr() if callable(cat_attr) else cat_attr
                else:
                    cat = "Unknown"
                
                center_attr = obj.aabb.center
                pos = center_attr() if callable(center_attr) else center_attr
                
                print(f"      - ID:{obj.id} '{cat}' at Y={pos[1]:.2f}m")
        else:
            print("\n📦 OBJECTS: [EMPTY] (No semantic objects found!)")

        print("============================================================\n")
    
    print_full_semantic_info(env.sim)
    
    print("\n✅ ENVIRONMENT BOOTED")
    
    agent = VLNAgent(agent_config=config.agent, scene_id=scene_hash)
    print("✅ AGENT INITIALIZED\n")
    
    steps = 0
    done = False
    
    while not done and steps < 25:
        current_pose = get_current_pose(env.sim)
        
        # Construct the folder path
        save_dir = os.path.join(config.agent.data_path, scene_hash, "current_views")

        # Create the directory if it doesn't exist
        os.makedirs(save_dir, exist_ok=True)
        
        if "rgb_sensor" in obs:
             rgb_data = obs["rgb_sensor"]
             if rgb_data.max() <= 1.0: rgb_data = (rgb_data * 255).astype(np.uint8)
             else: rgb_data = rgb_data.astype(np.uint8)
             rgb_img_path = os.path.join(save_dir, "current_rgb_view.png")
             cv2.imwrite(rgb_img_path, cv2.cvtColor(rgb_data, cv2.COLOR_RGB2BGR))
             
        if "depth_sensor" in obs:
            depth_data = obs["depth_sensor"]
            depth_img_path = os.path.join(save_dir, "current_depth_view.npy")
            np.save(depth_img_path, depth_data)

        print(f"STEP {steps+1} | POSE: {current_pose} | Thinking... \n")
        
        # Pass 'env.sim' for projection! NO GT Goal.
        action = agent.get_action(
            rgb_image_path=rgb_img_path,
            depth_image_path=depth_img_path,
            goal=f"Find the {episode.object_category}",
            current_pose=current_pose,
            sim_instance=env.sim 
        )
        
        print(f"⚡ Executing: {action}\n") 
        obs = env.step(action)
        steps += 1
        if action == "stop": done = True

    print("\n🛑 Episode finished.")
    metrics = env.get_metrics()
    print("="*40)
    print(f"✅ Success:      {metrics.get('success', 0.0)}")
    print(f"📉 SPL:          {metrics.get('spl', 0.0)}")
    print(f"📏 Dist to Goal: {metrics.get('distance_to_goal', 'N/A')}")
    print("="*40 + "\n")
    
    env.close()

if __name__ == "__main__":
    run_experiment()