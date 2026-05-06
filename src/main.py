import os
import warnings

os.environ["MAGNUM_LOG"] = "quiet"
os.environ["HABITAT_SIM_LOG"] = "quiet"
warnings.filterwarnings("ignore")

import habitat
import habitat_sim
import cv2
import numpy as np
from omegaconf import OmegaConf, ListConfig
import habitat.sims.habitat_simulator.habitat_simulator as hs_module
from agent import VLNAgent
import tools
import math
import glob
import shutil
import argparse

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
    
    # 1. SETUP COMMAND LINE ARGUMENTS
    parser = argparse.ArgumentParser()
    # This matches the "--config" flag sent by subprocess.run in multirun.py
    parser.add_argument("--config", type=str, default="/workspace/configs/habitat_ovon_config.yaml")
    args = parser.parse_args()

    # 2. USE THE ARGUMENT-DRIVEN PATH
    yaml_config_path = args.config
    print(f"🛠️  Loading configuration from: {yaml_config_path}")

    # yaml_config_path = "/workspace/configs/habitat_ovon_config.yaml"
    dataset_dir = "data/datasets/ovon/hm3d/val_unseen/content"
    if not os.path.exists(yaml_config_path): return

    all_files = glob.glob(os.path.join(dataset_dir, "*.json.gz"))
    valid_files = [f for f in all_files if not os.path.basename(f).startswith("._")]
    valid_files.sort(key=lambda x: os.path.getsize(x), reverse=True)
    
    base_config = habitat.get_config(config_path=yaml_config_path)
    agent = VLNAgent(base_config.agent)
    
    for scene_file in valid_files:
        
        config = habitat.get_config(
            config_path=yaml_config_path,
            overrides=[f"habitat.dataset.data_path={scene_file}"]
        )
        
        env = habitat.Env(config=config)
        
        num_episodes = len(env.episodes)
        
        # num_episodes = 1  # For testing purposes only
        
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
            
            scene_hash = os.path.basename(os.path.dirname(episode.scene_id))
            
            episode_dir = os.path.join(base_config.agent.data_path, scene_hash, episode_number)
            if os.path.isdir(episode_dir) and os.path.exists(os.path.join(episode_dir, "internal_metrics", "internal_metrics.csv")):
                print(f"⏭️  Skipping Episode {i+1} (Already Completed)")
                continue
            
            print(f"\n{'#'*75}")
            print(f"\n{'#'*75}")
            print(f"Running episode: {i+1}")
            print(f"\n{'#'*75}")
            print(f"\n{'#'*75}\n")
            
            
            metricLogger = tools.MetricLogger(os.path.join(config.agent.data_path, scene_hash))
            
            path_history = []
            
            # print_full_semantic_info(env.sim)
            # check_agent_heights(env.sim)
            
            print("\n✅ ENVIRONMENT BOOTED")
            
            agent.setup_episode(config.agent, scene_hash, episode_number, env.sim)
            print("✅ AGENT INITIALIZED\n")
            
            steps = 0
            done = False
            
            max_steps = config.habitat.environment.max_episode_steps
            
            while not done and steps < max_steps:
                current_pose = tools.get_current_pose(env.sim)
                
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
                
                action, decision_reason = agent.get_action(
                    rgb_image_path=rgb_img_path,
                    depth_image_path=depth_img_path,
                    goal=f"Find the {episode.object_category}",
                    current_pose=current_pose,
                    sim_instance=env.sim,
                    current_step=steps+1 
                )
                
                # agent.save_debug_hud(rgb_img_path, steps+1, action, decision_reason, episode.object_category)
                
                metricLogger.log_internal_metrics(episode_number, steps+1, agent.get_internal_metrics())
                
                print(f"⚡ Executing: {action}\n")
                obs = env.step(action)
                
                steps += 1
                
                if action == "stop": 
                    done = True
                    # print_nearby_objects(env, current_pose, episode, radius=3.0)

            agent.reset_internal_metrics()
            print("\n🛑 Episode finished.")
            
            traveled_distance = 0.0
            if len(path_history) > 1:
                for k in range(1, len(path_history)):
                    prev = path_history[k-1]
                    curr = path_history[k]
                    
                    # Euclidean Distance (3D) - Safe for stairs/ramps
                    dist = math.sqrt((curr[0] - prev[0])**2 + 
                                    (curr[1] - prev[1])**2 + 
                                    (curr[2] - prev[2])**2)
                    
                    traveled_distance += dist
                    
            final_x = current_pose['x']
            final_y = current_pose['y']
            final_z = current_pose['z']
            agent_pos_3d = [final_x, final_y, final_z]
            
            # Access PathFinder
            pf = env.sim.pathfinder 
            
            # --- METRICS INITIALIZATION ---
            dist_to_centroid = float('inf')       # 1. Geometric Dist to Center
            dist_to_sim_vp = float('inf')         # 2. Geometric Dist to Viewpoint
            geo_dist_to_vp = float('inf')         # 3. Walking Dist to Viewpoint
            geo_dist_to_centroid = float('inf')   # 4. Walking Dist to Snapped Center (NEW)
            
            best_sim_vp_pos = None
            closest_centroid_3d = None            # Need full 3D for projection

            if hasattr(episode, 'goals') and len(episode.goals) > 0:
                for g in episode.goals:
                    
                    # --- 1. CENTROID CHECK ---
                    g_pos = np.array(g.position, dtype=np.float32)
                    d_c = np.linalg.norm(agent_pos_3d - g_pos)
                    
                    if d_c < dist_to_centroid:
                        dist_to_centroid = d_c
                        closest_centroid_3d = g_pos

                    # --- 2. VIEWPOINT CHECK ---
                    if hasattr(g, 'view_points'):
                        for vp in g.view_points:
                            vp_pos = np.array(vp.agent_state.position, dtype=np.float32)
                            d_vp = np.linalg.norm(agent_pos_3d - vp_pos)
                            
                            if d_vp < dist_to_sim_vp:
                                dist_to_sim_vp = d_vp
                                best_sim_vp_pos = vp_pos

                # --- 3. GEODESIC: AGENT -> VIEWPOINT (The Standard Metric) ---
                if best_sim_vp_pos is not None:
                    try:
                        raw_start = np.array([final_x, final_y, final_z], dtype=np.float32)
                        raw_end   = np.array(best_sim_vp_pos, dtype=np.float32)
                        # 2. Snap to NavMesh (Crucial safety step)
                        snapped_start = pf.snap_point(raw_start)
                        snapped_end   = pf.snap_point(raw_end)
                        # 3. Calculate Path
                        path = habitat_sim.ShortestPath()
                        path.requested_start = snapped_start
                        path.requested_end   = snapped_end
                        pf.find_path(path)
                        geo_dist_to_vp = path.geodesic_distance
                    except: geo_dist_to_vp = -1.0

                # --- 4. GEODESIC: AGENT -> PROJECTED CENTROID (The "Fair" Metric) ---
                if closest_centroid_3d is not None:
                    try:
                        # A. Snap the center to the nearest valid floor point
                        # Objects are often "inside" walls/tables, so we project to navmesh first
                        snapped_centroid = pf.snap_point(closest_centroid_3d)
                        
                        # B. Calculate path to that snap point
                        path_c = habitat_sim.ShortestPath()
                        path_c.requested_start = pf.snap_point(np.array(agent_pos_3d, dtype=np.float32))
                        path_c.requested_end = pf.snap_point(np.array(snapped_centroid, dtype=np.float32))
                        pf.find_path(path_c)
                        geo_dist_to_centroid = path_c.geodesic_distance
                    except: geo_dist_to_centroid = -1.0
                    
            else:
                dist_to_centroid = 0.0
                dist_to_sim_vp = 0.0
                geo_dist_to_vp = 0.0
                geo_dist_to_centroid = 0.0

            hud_dir = os.path.join(agent.cfg.data_path, scene_hash, episode_number, "hud_debug")
            video_path = os.path.join(agent.cfg.data_path, scene_hash, episode_number, "replay.mp4")
            
            # tools.create_video_from_hud(hud_dir, video_path, fps=4)

            metrics = env.get_metrics()
            
            metricLogger = tools.MetricLogger(os.path.join(config.agent.data_path, scene_hash))
            metricLogger.log(scene_hash, current_episode_number, episode.object_category, metrics, steps+1, traveled_distance, agent.get_last_agent_state(), decision_reason, agent_pos_3d, closest_centroid_3d, dist_to_centroid, dist_to_sim_vp, geo_dist_to_vp, geo_dist_to_centroid)
            
            print("="*40)
            # 1. Standard Metrics
            print(f"✅ Success:      {metrics.get('success', 0.0)}")
            print(f"📉 SPL:          {metrics.get('spl', 0.0)}")
            print(f"👣 Path Length:  {traveled_distance:.2f}m")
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
                agent.save_thesis_map(path_history, output_folder, env.sim, episode.object_category, f"Scene: {scene_hash} - Episode {i + 1}")
                
            except Exception as e:
                print(f"⚠️ Custom Map Generation Failed: {e}")

            print("="*40 + "\n")
            
            print("-" * 20)
            print(f"📍 Agent Final:  X={final_x:.2f}, Z={final_z:.2f}")
            print(f"🏁 Goal Actual:  X={closest_centroid_3d[0]:.2f}, Z={closest_centroid_3d[1]:.2f}")
            print(f"📐 Euclid Error: {dist_to_centroid:.2f}m")
            print("-" * 20)
        
        env.close()

if __name__ == "__main__":
    run_experiment()