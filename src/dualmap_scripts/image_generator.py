import os
import argparse

# --- CRITICAL GPU FIXES ---
os.environ["MAGNUM_LOG"] = "quiet"
os.environ["HABITAT_SIM_LOG"] = "quiet"
if "CUDA_VISIBLE_DEVICES" not in os.environ:
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
# --------------------------

import habitat
import cv2
import numpy as np
import random
import glob
import copy
from tqdm import tqdm
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation as R
import quaternion

import habitat.sims.habitat_simulator.habitat_simulator as hs_module
from habitat.utils.geometry_utils import quaternion_rotate_vector

try:
    from habitat.tasks.utils.shortest_path_follower import ShortestPathFollower
except ImportError:
    from habitat.tasks.nav.shortest_path_follower import ShortestPathFollower

_orig_overwrite_config = hs_module.overwrite_config
def _patched_overwrite_config(config_to, config_from, config_keys=None, **kwargs):
    try:
        _orig_overwrite_config(config_to, config_from, config_keys, **kwargs)
    except TypeError:
        keys = config_keys or config_from.keys()
        for key in keys:
            target_attr = key if hasattr(config_to, key) else key.lower()
            if not hasattr(config_to, target_attr): continue
            val = config_from[key]
            if isinstance(val, list) or str(type(val)) == "<class 'omegaconf.listconfig.ListConfig'>": 
                val = list(val)
            try: setattr(config_to, target_attr, val)
            except Exception: pass
hs_module.overwrite_config = _patched_overwrite_config

def get_dataset_files():
    content_dirs = [
        "data/datasets/ovon/hm3d/val_unseen/content",
        "data/datasets/ovon/hm3d/val_unseen"
    ]
    all_files = []
    for c_dir in content_dirs:
        if os.path.exists(c_dir):
            files = glob.glob(os.path.join(c_dir, "*.json.gz"))
            valid_candidates = [f for f in files if not os.path.basename(f).startswith("._")]
            all_files.extend(valid_candidates)
    all_files.sort(key=lambda x: os.path.getsize(x), reverse=True)
    return all_files

def load_habitat_config(dataset_file, yaml_path="configs/habitat_ovon_config.yaml"):
    if not os.path.exists(yaml_path): raise FileNotFoundError(yaml_path)
    config = OmegaConf.load(yaml_path)
    
    # 1. Point to the dataset file (The Catalog)
    config.habitat.dataset.data_path = dataset_file
    
    # --- CRITICAL FIX: DISABLE OVON TASK LIMITS ---
    # Ensure the environment config node exists
    if "environment" not in config.habitat:
        OmegaConf.update(config, "habitat.environment", {})
        
    # Set step limit to 10k so the robot has time to map the whole house
    config.habitat.environment.max_episode_steps = 10000 
    
    # Disable "Success" conditions (prevents early stopping if robot finds an object)
    # and disable metrics (speeds up simulation by skipping score calculation)
    if "task" in config.habitat:
        config.habitat.task.end_episode_on_success = False
        config.habitat.task.measurements = {} 
    # ----------------------------------------------

    sim_key = None
    if "simulator" in config.habitat: sim_key = "simulator"
    elif "SIMULATOR" in config.habitat: sim_key = "SIMULATOR"
    
    if sim_key:
        # Force resolution if the key exists
        if "RGB_SENSOR" in config.habitat[sim_key]:
            config.habitat[sim_key].RGB_SENSOR.WIDTH = 640
            config.habitat[sim_key].RGB_SENSOR.HEIGHT = 480
        if "DEPTH_SENSOR" in config.habitat[sim_key]:
            config.habitat[sim_key].DEPTH_SENSOR.WIDTH = 640
            config.habitat[sim_key].DEPTH_SENSOR.HEIGHT = 480
    
    print(f"📁 Configured Data: {(dataset_file)}")
    
    return config

def get_camera_matrix(width, height, fov_deg):
    fov_rad = np.deg2rad(fov_deg)
    focal_length = 0.5 * width / np.tan(fov_rad / 2) 
    K = np.eye(3)
    K[0, 0] = focal_length
    K[1, 1] = focal_length
    K[0, 2] = width / 2
    K[1, 2] = height / 2
    return K

def save_scannet_format(episode_history, K, save_dir):
    color_dir = os.path.join(save_dir, "color")
    depth_dir = os.path.join(save_dir, "depth")
    pose_dir = os.path.join(save_dir, "pose")
    pose_debug_dir = os.path.join(save_dir, "pose_original")
    int_dir = os.path.join(save_dir, "intrinsic")
    
    os.makedirs(color_dir, exist_ok=True)
    os.makedirs(depth_dir, exist_ok=True)
    os.makedirs(pose_dir, exist_ok=True)
    os.makedirs(pose_debug_dir, exist_ok=True)
    os.makedirs(int_dir, exist_ok=True)
    
    np.savetxt(os.path.join(int_dir, "intrinsic_color.txt"), K)
    np.savetxt(os.path.join(int_dir, "intrinsic_depth.txt"), K)
    
    print(f"[Saver] Writing {len(episode_history)} frames to {save_dir}...")

    for i, obs in enumerate(tqdm(episode_history, desc="Writing")):
        rgb_data = obs.get('rgb_sensor', obs.get('rgb'))
        if rgb_data is not None:
            rgb_bgr = cv2.cvtColor(rgb_data, cv2.COLOR_RGB2BGR)
            cv2.imwrite(os.path.join(color_dir, f"{i}.jpg"), rgb_bgr)
            
        depth_data = obs.get('depth_sensor', obs.get('depth'))
        if depth_data is not None:
            if depth_data.ndim == 3: depth_data = depth_data.squeeze()

            # --- DEPTH CUTOFF ---
            depth_data[depth_data > 9.0] = 0.0
            
            scale_factor = 5000.0

            depth_mm = (depth_data * scale_factor).astype(np.uint16)
            cv2.imwrite(os.path.join(depth_dir, f"{i}.png"), depth_mm)

        
        # 3. Save Pose (Ground Truth Priority)
        if 'gt_pose' in obs:
            # Get the exact Simulator Matrix (Habitat Frame)
            c2w_habitat = obs['gt_pose']
            
            # 1. Flip the Camera so it looks +Z (Fix Fanning)
            cam_fix = np.diag([1, -1, -1, 1]) 

            # 2. Tilt the World so Y becomes Z (Fix Gravity)
            world_rot = np.array([
                [1, 0, 0, 0],
                [0, 0, -1, 0],
                [0, 1, 0, 0],
                [0, 0, 0, 1]
            ])

            # Combine: Global_Rot * (Pose * Local_Rot)
            pose_final = world_rot @ (c2w_habitat @ cam_fix)
            
            # Save
            np.savetxt(os.path.join(pose_dir, f"{i}.txt"), pose_final)
            np.savetxt(os.path.join(pose_debug_dir, f"{i}.txt"), c2w_habitat)

def get_intrinsics_from_sim(env, sensor_uuid="depth_sensor"):
    """
    Extracts the exact K matrix from the running simulator.
    """
    # Get the sensor specification
    try:
        # Check if we can access the sensor suite directly
        sensor = env.sim._sensors[sensor_uuid]
        spec = sensor._spec
    except:
        # Fallback for different Habitat versions
        spec = env.sim.agent_config.sensor_specifications[0]

    # Get Resolution
    # Note: Habitat resolution is often [H, W] or just integers
    try:
        h, w = spec.resolution
    except:
        # Fallback if resolution is an int (square)
        h = w = int(spec.resolution)
        
    # Get HFOV (Habitat stores this in degrees)
    hfov_deg = float(spec.hfov)
    
    # Calculate Focal Length
    # fx = (W / 2) / tan(hfov / 2)
    focal_length = (w / 2.0) / np.tan(np.deg2rad(hfov_deg) / 2.0)
    
    K = np.eye(3)
    K[0, 0] = focal_length
    K[1, 1] = focal_length
    K[0, 2] = w / 2.0
    K[1, 2] = h / 2.0
    
    print(f"🔎 [Intrinsics] Detected from Sim: {w}x{h} @ {hfov_deg}° HFOV")
    print(f"   -> fx={focal_length:.2f}, fy={focal_length:.2f}")
    
    return K

def check_habitat_orientation(env):
    # 1. Get the Agent and Sensor
    agent_state = env.sim.get_agent_state()
    sensor_state = agent_state.sensor_states['depth_sensor'] # or 'rgb_sensor'
    
    # 2. Extract Rotation Quaternion (w, x, y, z)
    q = sensor_state.rotation
    
    # 3. Define Local Axes (The "Definition" of the camera)
    # In local space, "Forward" is always the direction the camera lens points.
    local_forward = np.array([0, 0, -1]) # OpenGL Convention (Standard for Habitat)
    local_up      = np.array([0, 1,  0]) # OpenGL Convention
    
    # 4. Rotate to World Space
    # We use the sensor's rotation to see where these local vectors land in the World.
    # Note: quaternion.rotate_vectors expects a quaternion object
    world_forward = quaternion.rotate_vectors(q, local_forward)
    world_up      = quaternion.rotate_vectors(q, local_up)
    
    # print("\n🧐 HABITAT FRAME CHECK:")
    # print(f"   Camera Position: {sensor_state.position}")
    # print(f"   World 'Forward' Vector: {np.round(world_forward, 3)}")
    # print(f"   World 'Up'      Vector: {np.round(world_up, 3)}")
    
    return world_forward, world_up

def get_coverage_tour(sim, num_samples=500, num_waypoints=25):
    """
    Generates a sorted path of waypoints that forces the agent to visit 
    all distinct areas of the scene.
    """
    print(f"🗺️  Planning coverage tour...")
    pathfinder = sim.pathfinder
    
    # 1. Sample the entire NavMesh heavily
    candidates = []
    for _ in range(num_samples):
        candidates.append(pathfinder.get_random_navigable_point())
    
    # 2. Select 'Key' Waypoints using Farthest Point Sampling
    # This ensures we pick points in the kitchen, bedroom, hallway, etc.
    waypoints = [candidates[0]]
    candidates.pop(0)
    
    while len(waypoints) < num_waypoints and len(candidates) > 0:
        # Find the candidate that is farthest from ALL currently selected waypoints
        dists = []
        for c in candidates:
            # Distance to the nearest existing waypoint
            min_dist_to_set = min([np.linalg.norm(c - w) for w in waypoints])
            dists.append(min_dist_to_set)
        
        # Pick the one with the largest distance (explores new areas)
        best_idx = np.argmax(dists)
        waypoints.append(candidates[best_idx])
        candidates.pop(best_idx)

    # 3. Sort Waypoints (TSP - Traveling Salesman Problem)
    # We re-order them to minimize travel distance so the robot doesn't zig-zag.
    # We start from the agent's current position.
    current_pos = sim.get_agent_state().position
    ordered_tour = []
    
    # Simple Greedy Nearest Neighbor sort
    while len(waypoints) > 0:
        # Find closest waypoint to current_pos
        dists = [np.linalg.norm(w - current_pos) for w in waypoints]
        nearest_idx = np.argmin(dists)
        
        target = waypoints[nearest_idx]
        ordered_tour.append(target)
        
        current_pos = target
        waypoints.pop(nearest_idx)
        
    print(f"✅ Tour Generated: {len(ordered_tour)} stops to cover the scene.")
    return ordered_tour

def main():
    parser = argparse.ArgumentParser(description="Generate images from Habitat scenes.")
    parser.add_argument("--steps", type=int, default=500, help="Number of steps per episode")
    parser.add_argument("--single-scene", action="store_true", help="Process only the first scene found")
    args = parser.parse_args()

    try:
        import ovon
    except: pass
    
    dataset_files = get_dataset_files()
    if not dataset_files:
        print("❌ No dataset files found! Check data paths.")
        return
        
    print(f"🌍 Found {len(dataset_files)} dataset files to process.")

    for ds_idx, dataset_file in enumerate(dataset_files):
        print(f"\n==================================================")
        print(f"🚀 Processing Dataset File {ds_idx+1}/{len(dataset_files)}: {os.path.basename(dataset_file)}")
        print(f"==================================================")
        
        # --- CHECK IF SCENE IS ALREADY DONE ---
        filename = os.path.basename(dataset_file)
        
        # Method 1: Split by "." (Standard)
        scene_id_check = filename.split('.')[0] 
        
        # Method 2: If your IDs have dashes (like 00862-ID), this logic handles both formats
        possible_output_path = os.path.join("data/scannet/exported", scene_id_check)
        
        if os.path.exists(possible_output_path):
            print(f"⏩ Skipping Dataset {scene_id_check}: Output folder already exists.")
            continue  

        try:
            config = load_habitat_config(dataset_file)
            env = habitat.Env(config=config)
            print("✅ Habitat Initialized")
            
            follower = ShortestPathFollower(env.sim, goal_radius=0.2, return_one_hot=False)
            K = get_intrinsics_from_sim(env, "depth_sensor")

            processed_scenes_in_file = set()
            max_eps_per_file = 50 
            
            for i in range(max_eps_per_file):
                obs = env.reset()
                
                check_habitat_orientation(env)
                
                current_scene_file = env.current_episode.scene_id
                scene_id = os.path.basename(current_scene_file).split('.')[0]
                if "-" not in scene_id:
                    parent_dir = os.path.basename(os.path.dirname(current_scene_file))
                    if "-" in parent_dir:
                        scene_id = parent_dir
                
                if scene_id in processed_scenes_in_file:
                    continue

                processed_scenes_in_file.add(scene_id)
                print(f"\n📸 Collecting: {scene_id} (640x480 Resolution)")

                save_path = f"data/scannet/exported/{scene_id}"
                if os.path.exists(save_path):
                     print(f"⚠️  Skipping save: {save_path} already exists.")
                     if args.single_scene:
                         print("\n🛑 DEBUG MODE: Found existing scene (or completed one). Stopping.")
                         env.close()
                         return
                     continue

                history = []
                steps_total = args.steps
                steps = 0
                
                # 1. Generate the tour
                tour_goals = get_coverage_tour(env.sim)
                goal_index = 0
                
                # 2. Loop until we finish the tour or hit step limit
                # (Increase step limit to ~2000 for offline mapping to be safe)
                while steps < args.steps and goal_index < len(tour_goals):
                    target = tour_goals[goal_index]
                    
                    # 3. Drive to the current target
                    # (We loop here to take multiple steps towards ONE target)
                    while steps < args.steps:
                        # Check if we arrived
                        agent_pos = env.sim.get_agent_state().position
                        dist_to_target = np.linalg.norm(agent_pos - target)
                        
                        if dist_to_target < 0.5:
                            print(f"📍 Checkpoint {goal_index+1}/{len(tour_goals)} reached.")
                            goal_index += 1
                            break # Break inner loop to get next target
                        
                        # Get action
                        action = follower.get_next_action(target)
                        
                        # Handle Getting Stuck / End of Path
                        if action is None or action == 0:
                            # If pathfinder fails, just skip to next waypoint
                            goal_index += 1
                            break 
                            
                        # Map action ID to string
                        action_name = "move_forward"
                        if action == 2: action_name = "turn_left"
                        elif action == 3: action_name = "turn_right"
                        
                        obs = env.step(action_name)
                        
                        # CAPTURE EXACT GROUND TRUTH POSE
                        agent_state = env.sim.get_agent_state()
                        sensor_state = agent_state.sensor_states["depth_sensor"]
                        
                        q_obj = sensor_state.rotation
                        
                        q_x = q_obj.x
                        q_y = q_obj.y
                        q_z = q_obj.z
                        q_w = q_obj.w
                        
                        # Create Rotation Matrix using SciPy (Order: [x, y, z, w])
                        rot = R.from_quat([q_x, q_y, q_z, q_w])
                        rot_mat = rot.as_matrix()
                        pos_vec = sensor_state.position
                        
                        gt_pose = np.eye(4)
                        gt_pose[:3, :3] = rot_mat
                        gt_pose[:3, 3] = pos_vec
                        
                        obs['gt_pose'] = gt_pose
                        
                        history.append(copy.deepcopy(obs))
                        
                        steps += 1
                        if steps % 50 == 0: print(f"   Step {steps}")

                save_scannet_format(history, K, save_path)
                print(f"✅ Scene '{scene_id}' saved.")
                
                if args.single_scene:
                     print("\n🛑 DEBUG MODE: Stopping after one scene.")
                     env.close()
                     return
            
            env.close()
            
        except Exception as e:
            print(f"❌ Error processing file {dataset_file}: {e}")
            import traceback
            traceback.print_exc()
            continue 

    print("\n🎉 All datasets processed.")

if __name__ == "__main__":
    main()