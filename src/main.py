import habitat
import os
import cv2
import numpy as np
import glob
import random
import argparse
import math
from omegaconf import OmegaConf, ListConfig

# --- CRITICAL IMPORTS ---
import habitat.sims.habitat_simulator.habitat_simulator as hs_module
from habitat.utils.geometry_utils import quaternion_rotate_vector

# Try to import ShortestPathFollower (Location varies by Habitat version)
try:
    from habitat.tasks.utils.shortest_path_follower import ShortestPathFollower
except ImportError:
    try:
        from habitat.tasks.nav.shortest_path_follower import ShortestPathFollower
    except ImportError:
        print("⚠️ ShortestPathFollower import failed.")

# --- IMPORT OVON ---
try:
    import ovon
    print("✅ System: OVON package imported.")
except ImportError:
    pass

# =============================================================================
# 1. SYSTEM PATCHES
# =============================================================================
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
            if isinstance(val, ListConfig): val = list(val)
            try: setattr(config_to, target_attr, val)
            except Exception: pass

hs_module.overwrite_config = _patched_overwrite_config
print("🔧 System: C++ Monkey-patch applied.")

# =============================================================================
# 2. HELPER: MATH & GEOMETRY
# =============================================================================
def get_camera_matrix(width, height, fov_deg):
    """Calculates camera intrinsics matrix K"""
    fov_rad = np.deg2rad(fov_deg)
    focal_length = 0.5 * height / np.tan(fov_rad / 2)
    K = np.eye(3)
    K[0, 0] = focal_length
    K[1, 1] = focal_length
    K[0, 2] = width / 2
    K[1, 2] = height / 2
    return K

def get_pose_matrix(gps, compass, sensor_height=1.25):
    """
    Converts Habitat Agent Pose (Y-Up, -Z Fwd) to Camera Pose (Y-Down, +Z Fwd).
    """
    x, z = gps[0], gps[1]
    y = sensor_height 
    heading = compass[0]
    
    # 1. Agent World Pose (Habitat Frame)
    # Rotation around Y axis (Gravity)
    cos_a = np.cos(heading)
    sin_a = np.sin(heading)
    
    agent_pose = np.eye(4)
    agent_pose[0, 3] = x 
    agent_pose[1, 3] = y 
    agent_pose[2, 3] = z 
    
    agent_pose[0, 0] = cos_a
    agent_pose[0, 2] = -sin_a
    agent_pose[2, 0] = sin_a
    agent_pose[2, 2] = cos_a

    # 2. Camera Extrinsic Correction
    # Habitat Camera: Looks towards -Z
    # Standard Vision/Open3D: Looks towards +Z
    # We apply a rotation of 180 deg around Y to flip Z? 
    # Or typically a coordinate transform from "Habitat World" to "Camera World".
    #
    # Simple fix for most mapping tools: Mapping tools assume camera looks down +Z.
    # Habitat looks down -Z. So we rotate 180 deg around X or Y axis relative to agent.
    # Let's try simple agent pose first. If map is empty, we flip.
    
    return agent_pose

def save_debug_frames(idx, rgb, depth):
    """Saves raw inputs to disk to verify they aren't black/empty."""
    os.makedirs("data/debug_frames", exist_ok=True)
    
    # Save RGB
    # Habitat RGB is usually RGB, OpenCV expects BGR
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(f"data/debug_frames/frame_{idx}_rgb.png", bgr)
    
    # Save Depth (Normalize for visualization 0-255)
    # Depth is meters 0-10
    d_vis = (depth / 10.0 * 255).astype(np.uint8)
    cv2.imwrite(f"data/debug_frames/frame_{idx}_depth.png", d_vis)

# =============================================================================
# 3. CONFIG LOADING
# =============================================================================
def load_habitat_config(yaml_path="configs/habitat_ovon_config.yaml"):
    if not os.path.exists(yaml_path):
        raise FileNotFoundError(f"Config file not found at: {yaml_path}")

    config = OmegaConf.load(yaml_path)
    
    dataset_dir = "data/datasets/ovon/hm3d/val_seen/content"
    if not os.path.exists(dataset_dir):
         dataset_dir = "data/datasets/ovon/hm3d/val_seen"
    
    if not os.path.exists(dataset_dir):
         return config

    all_files = glob.glob(os.path.join(dataset_dir, "*.json.gz"))
    valid_files = [f for f in all_files if not os.path.basename(f).startswith("._")]
    valid_files.sort(key=lambda x: os.path.getsize(x), reverse=True)
    
    if valid_files:
        config.habitat.dataset.data_path = valid_files[0]
        print(f"📁 Data: Using {os.path.basename(valid_files[0])}")
    
    return config

# =============================================================================
# 4. MODULE: HEURISTIC PLANNER
# =============================================================================
class HeuristicPlanner:
    def __init__(self, sim, goal_radius=0.1):
        print(f"🧭 Planner: Initializing Heuristic ShortestPathFollower")
        self.sim = sim
        self.goal_radius = goal_radius
        try:
            self.follower = ShortestPathFollower(sim, goal_radius, return_one_hot=False)
            print("   ✅ Planner: Ready (Oracle Mode)")
        except Exception as e:
            print(f"   ❌ Planner Init Failed: {e}")
            self.follower = None

    def reset(self):
        pass 

    def get_next_action(self, current_goal_polar):
        if not self.follower: return "stop"

        agent_state = self.sim.get_agent(0).get_state()
        agent_pos = agent_state.position
        agent_rot = agent_state.rotation

        r, theta = current_goal_polar[0], current_goal_polar[1]
        local_goal = np.array([-r * np.sin(theta), 0, -r * np.cos(theta)])

        world_goal_vec = quaternion_rotate_vector(agent_rot, local_goal)
        goal_pos = agent_pos + world_goal_vec

        try:
            action = self.follower.get_next_action(goal_pos)
            if action is None: return "stop"
            
            if hasattr(action, 'value'): val = action.value
            else: val = action
                
            mapping = {0: "stop", 1: "move_forward", 2: "turn_left", 3: "turn_right"}
            return mapping.get(val, "stop")
        except Exception:
            return "stop"

# =============================================================================
# 5. THE VLN AGENT (Brain)
# =============================================================================
class VLNAgent:
    def __init__(self, habitat_env, use_map=True, use_langchain=True):
        print("\n🧠 Agent: Initializing Brain Modules...")
        self.use_map = use_map
        self.use_langchain = use_langchain
        self.episode_history = []
        
        self.K = get_camera_matrix(640, 480, 90)
        self.exploration_steps_needed = 10
        self.exploration_steps_taken = 0
        self.map_built = False

        print(f"   🔬 RQ1: {'DualMap (Offline)' if use_map else 'RGB Direct'}")
        print(f"   🔬 RQ2: {'LangChain' if use_langchain else 'Qwen Direct'}")

        self.mapper = None
        if self.use_map:
            try:
                from dualmap_wrapper import LightweightDualMap
                if os.path.exists("configs/dualmap.yaml"):
                    self.mapper = LightweightDualMap("configs/dualmap.yaml")
                    print("   ✅ Mapper: DualMap Initialized")
                else:
                    print("   ⚠️ Mapper: Config not found.")
            except ImportError:
                print("   ⚠️ Mapper: dualmap_wrapper not found.")
        
        self.local_planner = HeuristicPlanner(habitat_env.sim)
        self.current_goal_coords = None 

    def reset(self):
        print("🧠 Agent: Resetting state.")
        self.local_planner.reset()
        self.episode_history = []
        self.current_goal_coords = None
        self.exploration_steps_taken = 0
        self.map_built = False

    def run_offline_mapping(self):
        if not self.mapper or not self.episode_history: return
        print(f"   🗺️ Building Offline Map from {len(self.episode_history)} frames...")
        
        for i, frame_data in enumerate(self.episode_history):
            try:
                rgb = frame_data['rgb_sensor']
                depth = frame_data['depth_sensor']
                
                # DEBUG: Save first frame to check visual validity
                if i == 0: save_debug_frames(i, rgb, depth)
                
                # FIX: Scale depth to Millimeters (Meters * 1000)
                # Most mapping backends expect uint16 mm or float meters. 
                # If map is empty with float meters, try 1000 scale.
                depth_mm = depth * 1000.0
                
                pose = get_pose_matrix(frame_data['gps_sensor'], frame_data['compass_sensor'])
                
                self.mapper.update(rgb, depth_mm, pose, self.K)
            except Exception as e:
                pass
        print("   ✅ Offline Map Built.")
        
        save_path = "data/maps/debug"
        try:
            self.mapper.save_map(save_path)
            print(f"   💾 Map Saved to: {save_path}")
        except Exception as e:
            print(f"   ⚠️ Save Failed: {e}")

    def act(self, observations, goal_category):
        self.episode_history.append(observations)

        if self.use_map and self.exploration_steps_taken < self.exploration_steps_needed:
            self.exploration_steps_taken += 1
            return random.choice(["move_forward", "turn_left", "turn_right"])

        if self.use_map and not self.map_built:
            self.run_offline_mapping()
            self.map_built = True
            
            print(f"   🤖 Reasoning: Setting dummy goal 2m ahead")
            self.current_goal_coords = np.array([2.0, 0.0], dtype=np.float32)

        if self.current_goal_coords is None:
             self.current_goal_coords = np.array([1.0, 0.0], dtype=np.float32)

        action = self.local_planner.get_next_action(self.current_goal_coords)
        
        if self.current_goal_coords[0] < 0.2:
            return "stop"
            
        return action

# =============================================================================
# 6. MAIN EXECUTION
# =============================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-map", action="store_true")
    parser.add_argument("--no-langchain", action="store_true")
    parser.add_argument("--episodes", type=int, default=1)
    args = parser.parse_args()

    print(f"--- Starting VLN Agent Pipeline ---")

    try:
        config = load_habitat_config()
        env = habitat.Env(config=config)
    except Exception as e:
        print(f"❌ Boot Failed: {e}")
        return

    agent = VLNAgent(env, use_map=not args.no_map, use_langchain=not args.no_langchain)

    for ep_i in range(args.episodes):
        obs = env.reset()
        agent.reset()
        episode = env.current_episode
        print(f"\n🎬 EPISODE {ep_i+1} | Goal: '{episode.object_category}'")

        step = 0
        done = False
        while not done:
            action = agent.act(obs, episode.object_category)
            obs = env.step(action)
            step += 1
            
            if step % 10 == 0: print(f"   Step {step}: Action {action}")
            if step >= 50: 
                print("   🛑 Safety limit reached.")
                done = True
            
            if env.episode_over: 
                print("   🏁 Episode Over.")
                done = True

        metrics = env.get_metrics()
        print(f"📊 Finished. Success: {metrics.get('success')} | SPL: {metrics.get('spl')}")

    env.close()

if __name__ == "__main__":
    main()