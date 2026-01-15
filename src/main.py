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
import math
import glob
import shutil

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

def check_agent_heights(sim):
    """
    Prints the precise absolute heights of the Robot Base vs the Camera.
    Useful for verifying if the robot is standing on the floor or floating.
    """
    # Get the agent (ID 0 is the default agent)
    agent = sim.get_agent(0)
    state = agent.state
    
    # 1. Base Position (The feet/wheels)
    base_pos = state.position
    base_y = base_pos[1]
    
    print(f"\n📏 --- AGENT HEIGHT DIAGNOSTICS ---")
    print(f"   🦶 Base (Feet) Y:   {base_y:.4f}m")
    
    # 2. Camera Position (The eyes)
    # Iterate through sensors to find the RGB camera
    for sensor_name, sensor_state in state.sensor_states.items():
        if 'rgb' in sensor_name.lower() or 'color' in sensor_name.lower():
            cam_pos = sensor_state.position
            cam_y = cam_pos[1]
            
            # Calculate physical height of camera from floor
            relative_height = cam_y - base_y
            
            print(f"   👀 Camera ({sensor_name}) Y: {cam_y:.4f}m")
            print(f"   📐 Camera Height from Base: {relative_height:.2f}m")
    
    print("------------------------------------\n")
    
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

def print_nearby_objects(env, current_pose, episode, radius=5.0):
    ax = current_pose['x']
    az = current_pose['z']
    radius = 5.0

    print(f"\n🕵️ ORACLE: Scanning all objects within {radius}m of Agent...")

    # 2. Collect all nearby objects
    objects = env.sim.semantic_scene.objects
    found_nearby = []

    for obj in objects:
        if not obj or not obj.category: continue

        # Safe Center Access (Method vs Property)
        raw_center = obj.aabb.center
        center = raw_center() if callable(raw_center) else raw_center
        
        ox, oz = center[0], center[2]
        
        # Euclidean Distance
        dist = math.sqrt((ax - ox)**2 + (az - oz)**2)
        
        if dist < radius:
            # Safe Name Access
            raw_name = obj.category.name
            cat_name = raw_name() if callable(raw_name) else raw_name
            
            found_nearby.append( {"dist": dist, "name": cat_name, "id": obj.id} )

    # 3. Sort and Print
    if found_nearby:
        found_nearby.sort(key=lambda x: x['dist'])
        
        print(f"📍 Agent stopped at: [{ax:.2f}, {az:.2f}]")
        print(f"📦 Found {len(found_nearby)} objects nearby:")
        
        for item in found_nearby:
            # Mark the ones that match our goal
            icon = "✅" if episode.object_category.lower() in item['name'].lower() else "❌"
            print(f"   {icon} {item['dist']:.2f}m : '{item['name']}' (ID: {item['id']})")
            
        # Did we technically succeed? (Is any matching object < 1.0m?)
        has_success = any(d['dist'] < 1.5 and episode.object_category.lower() in d['name'].lower() for d in found_nearby)
        if has_success:
            print("\n🎉 TECHNICALLY SUCCESSFUL (A valid target is within range!)")
        else:
            print("\n💀 TECHNICALLY FAILED (No valid target in range)")
            
    else:
        print("👻 GHOST TOWN: Absolutely NO semantic objects found within 5m.")
        print("   (This implies a map coordinate shift or the robot is out of bounds)")
                
                
def run_experiment():
    print("--- STARTING VLN EXPERIMENT ---")

    yaml_config_path = "/workspace/configs/habitat_ovon_config.yaml"
    dataset_dir = "data/datasets/ovon/hm3d/val_seen/content"
    if not os.path.exists(yaml_config_path): return

    all_files = glob.glob(os.path.join(dataset_dir, "*.json.gz"))
    valid_files = [f for f in all_files if not os.path.basename(f).startswith("._")]
    valid_files.sort(key=lambda x: os.path.getsize(x), reverse=True)
    data_path = valid_files[0]

    config = habitat.get_config(
        config_path=yaml_config_path,
        overrides=[f"habitat.dataset.data_path={data_path}"]
    )

    env = habitat.Env(config=config)
    
    num_episodes = len(env.episodes)
    
    shutil.rmtree(config.agent.data_path); os.makedirs(config.agent.data_path)
    
    # for i, ep in enumerate(env.episodes):
    #     # Extract Scene Name (short hash)
    #     scene_hash = os.path.basename(os.path.dirname(ep.scene_id))
        
    #     # Print format: "Ep 1 | Scene: 00831 | Goal: cabinet"
    #     print(f"   🔹 Ep {i+1:<3} | Scene: {scene_hash:<10} | Goal: {ep.object_category}")
        
    # print("-" * 50 + "\n")
    
    for i in range(num_episodes):
        
        obs = env.reset()
        episode = env.current_episode
        
        episode_number = f"Episode_{i + 1}_{episode.object_category}"
        
        current_episode_number = f"{i+1}"
        
        print(f"Running episode: {i+1}")
        
        scene_hash = os.path.basename(os.path.dirname(episode.scene_id))
        
        path_history = []
        
        # print_full_semantic_info(env.sim)
        # check_agent_heights(env.sim)
        
        print("\n✅ ENVIRONMENT BOOTED")
        
        agent = VLNAgent(agent_config=config.agent, scene_id=scene_hash, episode_number=episode_number)
        print("✅ AGENT INITIALIZED\n")
        
        steps = 0
        done = False
        
        max_steps = config.habitat.environment.max_episode_steps
        
        while not done and steps < max_steps:
            current_pose = get_current_pose(env.sim)
            
            # 2. Record Path
            path_history.append((current_pose['x'], current_pose['y'], current_pose['z']))
            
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
            
            # Pass 'env.sim' for projection
            action = agent.get_action(
                rgb_image_path=rgb_img_path,
                depth_image_path=depth_img_path,
                goal=f"Find the {episode.object_category}",
                current_pose=current_pose,
                sim_instance=env.sim,
                current_step=steps+1 
            )
            
            print(f"⚡ Executing: {action}\n")
            obs = env.step(action)
            
            steps += 1
            
            if action == "stop": 
                done = True
                # print_nearby_objects(env, current_pose, episode, radius=3.0)
                

        print("\n🛑 Episode finished.")
        # metrics = env.get_metrics()
        # print("="*40)
        # print(f"✅ Success:      {metrics.get('success', 0.0)}")
        # print(f"📉 SPL:          {metrics.get('spl', 0.0)}")
        # print(f"📏 Dist to Goal: {metrics.get('distance_to_goal', 'N/A')}")
        # print("="*40 + "\n")
        
        # env.close()
        

        metrics = env.get_metrics()
        
        metricLogger = tools.MetricLogger(os.path.join(config.agent.data_path, scene_hash))
        metricLogger.log(scene_hash, current_episode_number, episode.object_category, metrics, steps+1, agent.get_last_agent_state(), agent.get_recovery_failure())
        
        print("="*40)
        # 1. Standard Metrics
        print(f"✅ Success:      {metrics.get('success', 0.0)}")
        print(f"📉 SPL:          {metrics.get('spl', 0.0)}")
        print(f"📏 Dist to Goal: {metrics.get('distance_to_goal', 'N/A')}")
        
        # 2. New Optional Metrics (Only print if they exist in config)
        if 'soft_spl' in metrics:
            print(f"☁️  SoftSPL:      {metrics.get('soft_spl', 0.0):.4f}")
        
        print(f"👣 Total Steps:  {steps}")
            
        if 'collisions' in metrics:
            # Collisions metric usually returns a dict like {'count': 5, 'is_collision': True}
            col_data = metrics.get('collisions')
            if isinstance(col_data, dict):
                print(f"💥 Collisions:   {col_data.get('count', 0)}")
            else:
                print(f"💥 Collisions:   {col_data}")
                
        try:
            output_folder = os.path.join(config.agent.data_path, scene_hash, episode_number)
            # Assuming you put save_thesis_map in tools.py
            agent.save_thesis_map(path_history, output_folder) 
        except Exception as e:
            print(f"⚠️ Custom Map Generation Failed: {e}")

        # 3. Top Down Map (If enabled)
        # if 'top_down_map' in metrics:
        #     print("🗺️  Saving Top-Down Map Variants...")
        #     td_map_data = metrics['top_down_map']
            
        #     # Extract the raw array
        #     if isinstance(td_map_data, dict) and 'map' in td_map_data:
        #         raw_map = td_map_data['map']
        #     else:
        #         raw_map = td_map_data 

        #     base_path = os.path.join(config.agent.data_path, scene_hash, episode_number)
            
        #     try:
        #         if isinstance(raw_map, np.ndarray) and raw_map.size > 0:
        #             print(f"   📊 Map Stats: Shape={raw_map.shape}, Dtype={raw_map.dtype}, Min={raw_map.min()}, Max={raw_map.max()}")

        #             # --- VARIANT 1: RAW SAVE (As Is) ---
        #             # If it's float 0-1, this will look pitch black.
        #             cv2.imwrite(os.path.join(base_path, "map_01_raw.png"), raw_map)

        #             # --- VARIANT 2: SCALED FLOAT (0-1 to 0-255) ---
        #             # Safe conversion if the map is normalized floats
        #             img_scaled = raw_map.copy()
        #             if raw_map.dtype == np.float32 or raw_map.dtype == np.float64:
        #                 img_scaled = (raw_map * 255).astype(np.uint8)
        #             else:
        #                 img_scaled = raw_map.astype(np.uint8)
        #             cv2.imwrite(os.path.join(base_path, "map_02_scaled_int.png"), img_scaled)

        #             # --- VARIANT 3: RGB FLIPPED (Color Fix) ---
        #             # Habitat is RGB, OpenCV is BGR. This swaps them.
        #             img_bgr = img_scaled.copy()
        #             if len(img_bgr.shape) == 3:
        #                 img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_RGB2BGR)
        #             cv2.imwrite(os.path.join(base_path, "map_03_color_fixed.png"), img_bgr)

        #             # --- VARIANT 4: CONTRAST BOOST (Normalization) ---
        #             # This stretches the darkest pixel to 0 and brightest to 255.
        #             # If the map is there but just very dark grey, this will reveal it.
        #             img_norm = cv2.normalize(img_scaled, None, 0, 255, cv2.NORM_MINMAX)
        #             cv2.imwrite(os.path.join(base_path, "map_04_contrast_boosted.png"), img_norm)

        #             print(f"   ✨ Saved 4 variants to: {base_path}")
        #         else:
        #             print("   ⚠️ Map data was empty/invalid.")
        #     except Exception as e:
        #         print(f"   ⚠️ Failed to save maps: {e}")

        print("="*40 + "\n")
    
    env.close()

if __name__ == "__main__":
    run_experiment()