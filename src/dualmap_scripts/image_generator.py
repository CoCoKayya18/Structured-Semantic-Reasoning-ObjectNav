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
        "data/datasets/ovon/hm3d/val_seen/content",
        "data/datasets/ovon/hm3d/val_seen"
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
    config.habitat.dataset.data_path = dataset_file
    print(f"📁 Configured Data: {os.path.basename(dataset_file)}")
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

def get_pose_matrix(gps, compass, sensor_height=1.25):
    x, z = gps[0], gps[1]
    y = sensor_height 
    heading = compass[0]
    cos_a, sin_a = np.cos(heading), np.sin(heading)
    
    agent_pose = np.eye(4)
    agent_pose[0, 3], agent_pose[1, 3], agent_pose[2, 3] = x, y, z
    agent_pose[0, 0], agent_pose[0, 2] = cos_a, sin_a
    agent_pose[2, 0], agent_pose[2, 2] = -sin_a, cos_a
    
    T_cam_fix = np.eye(4)
    T_cam_fix[1, 1] = -1
    T_cam_fix[2, 2] = -1
    
    T_world_fix = np.array([
        [1,  0,  0,  0],
        [0,  0, -1,  0],
        [0,  1,  0,  0],
        [0,  0,  0,  1]
    ])

    pose_rotated = T_world_fix @ (agent_pose @ T_cam_fix)
    return pose_rotated, (agent_pose @ T_cam_fix)

def save_scannet_format(episode_history, K, pose_transformer, save_dir):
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
            depth_mm = (depth_data * 1000.0).astype(np.uint16)
            cv2.imwrite(os.path.join(depth_dir, f"{i}.png"), depth_mm)
            
        gps = obs.get('gps_sensor', obs.get('gps'))
        compass = obs.get('compass_sensor', obs.get('compass'))
        if gps is not None:
            pose_rot, pose_orig = pose_transformer(gps, compass)
            np.savetxt(os.path.join(pose_dir, f"{i}.txt"), pose_rot)
            np.savetxt(os.path.join(pose_debug_dir, f"{i}.txt"), pose_orig)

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

        try:
            config = load_habitat_config(dataset_file)
            env = habitat.Env(config=config)
            print("✅ Habitat Initialized")
            
            follower = ShortestPathFollower(env.sim, goal_radius=0.2, return_one_hot=False)
            K = get_camera_matrix(640, 480, 90)

            processed_scenes_in_file = set()
            max_eps_per_file = 50 
            
            for i in range(max_eps_per_file):
                obs = env.reset()
                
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
                
                while steps < steps_total:
                    target = env.sim.pathfinder.get_random_navigable_point()
                    while steps < steps_total:
                        action = follower.get_next_action(target)
                        if action is None: break
                        
                        action_name = "move_forward"
                        if action == 1: action_name = "move_forward"
                        elif action == 2: action_name = "turn_left"
                        elif action == 3: action_name = "turn_right"
                        elif action == 0: break
                        
                        obs = env.step(action_name)
                        steps += 1
                        history.append(copy.deepcopy(obs))
                        
                        if steps % 50 == 0: print(f"   Step {steps}/{steps_total}")

                save_scannet_format(history, K, get_pose_matrix, save_path)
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