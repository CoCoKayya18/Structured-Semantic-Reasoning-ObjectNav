import habitat
import os
import cv2
import numpy as np
import glob
import random
import argparse
import torch
import quaternion  # numpy-quaternion
from omegaconf import OmegaConf, ListConfig

# --- CRITICAL IMPORTS ---
import habitat.sims.habitat_simulator.habitat_simulator as hs_module
from habitat_baselines.rl.ppo import Policy
from habitat_baselines.utils.common import batch_obs
from habitat.utils.geometry_utils import quaternion_from_coeff

# --- IMPORT OVON ---
try:
    import ovon
    print("✅ System: OVON package imported.")
except ImportError:
    print("⚠️ System: OVON package not found. Dataset loading may fail.")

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
    Converts Habitat GPS/Compass to a 4x4 Transformation Matrix.
    Habitat Frame: Y-Up, -Z Forward.
    """
    # 1. Translation (X, Y, Z)
    # GPS gives relative [x, z] (or [y, z] depending on config, usually planar)
    # We assume agent moves on flat ground, so Y is constant sensor height.
    # Note: Habitat GPS is usually relative to start.
    x, z = gps[0], gps[1]
    y = sensor_height 
    
    # 2. Rotation
    # Compass gives angle in radians.
    # Create rotation matrix around Y axis.
    heading_angle = compass[0]
    cos_a = np.cos(heading_angle)
    sin_a = np.sin(heading_angle)
    
    # Standard rotation matrix around Y
    # R = [ cos  0  -sin ]
    #     [  0   1    0  ]
    #     [ sin  0   cos ]
    
    # Build 4x4 Matrix
    pose = np.eye(4)
    pose[0, 3] = x # Translation X
    pose[1, 3] = y # Translation Y (Height)
    pose[2, 3] = z # Translation Z
    
    # Apply rotation (simplified for planar nav)
    pose[0, 0] = cos_a
    pose[0, 2] = -sin_a
    pose[2, 0] = sin_a
    pose[2, 2] = cos_a
    
    return pose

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
# 4. MODULE: LOCAL PLANNER
# =============================================================================
class LocalPlanner:
    def __init__(self, checkpoint_path, observation_space, action_space):
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if not os.path.exists(checkpoint_path):
            print(f"   ❌ Checkpoint not found: {checkpoint_path}")
            self.actor_critic = None
            return

        try:
            ckpt = torch.load(checkpoint_path, map_location=self.device)
            self.actor_critic = Policy.from_config(
                config=ckpt["config"], 
                observation_space=observation_space,
                action_space=action_space
            )
            self.actor_critic.load_state_dict(ckpt["state_dict"])
            self.actor_critic.to(self.device)
            self.actor_critic.eval()
            
            self.test_recurrent_hidden_states = torch.zeros(
                1, self.actor_critic.net.num_recurrent_layers, 512, device=self.device
            )
            self.prev_actions = torch.zeros(1, 1, dtype=torch.long, device=self.device)
            self.not_done_masks = torch.zeros(1, 1, device=self.device)
            print("   ✅ Planner: Loaded successfully.")
        except Exception as e:
            print(f"   ❌ Planner Load Error: {e}")
            self.actor_critic = None

    def reset(self):
        if self.actor_critic:
            self.test_recurrent_hidden_states.zero_()
            self.prev_actions.zero_()
            self.not_done_masks.zero_()

    def get_next_action(self, observations):
        if not self.actor_critic: return "stop"
        batch = batch_obs([observations], device=self.device)
        with torch.no_grad():
            _, actions, _, self.test_recurrent_hidden_states = self.actor_critic.act(
                batch, self.test_recurrent_hidden_states,
                self.prev_actions, self.not_done_masks, deterministic=False,
            )
        mapping = {0: "stop", 1: "move_forward", 2: "turn_left", 3: "turn_right"}
        return mapping.get(actions[0].item(), "stop")

# =============================================================================
# 5. THE VLN AGENT (Brain)
# =============================================================================
class VLNAgent:
    def __init__(self, habitat_env, use_map=True, use_langchain=True):
        print("\n🧠 Agent: Initializing Brain Modules...")
        self.use_map = use_map
        self.use_langchain = use_langchain
        self.episode_history = []
        
        # Camera Intrinsics (Assuming 640x480, 90 deg from config)
        self.K = get_camera_matrix(640, 480, 90)

        print(f"   🔬 RQ1: {'DualMap (Offline)' if use_map else 'RGB Direct'}")
        print(f"   🔬 RQ2: {'LangChain' if use_langchain else 'Qwen Direct'}")

        # --- MAPPING ---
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
        
        # --- LOCAL PLANNER ---
        ckpt_path = habitat_env._config.habitat.local_planner.checkpoint_path
        self.local_planner = LocalPlanner(
            checkpoint_path=ckpt_path,
            observation_space=habitat_env.observation_space,
            action_space=habitat_env.action_space
        )
        self.current_goal_coords = None 

    def reset(self):
        print("🧠 Agent: Resetting state.")
        if self.local_planner: self.local_planner.reset()
        self.episode_history = []
        self.current_goal_coords = None
        if self.mapper:
            # Reset logic for mapper if available in wrapper
            pass

    def run_offline_mapping(self):
        """
        OFFLINE MAPPING STEP:
        Iterates through collected history and builds the map in one go.
        """
        if not self.mapper or not self.episode_history:
            return

        print(f"   🗺️ Building Offline Map from {len(self.episode_history)} frames...")
        
        for frame_data in self.episode_history:
            rgb = frame_data['rgb_sensor']
            depth = frame_data['depth_sensor']
            gps = frame_data['gps_sensor']
            compass = frame_data['compass_sensor']
            
            # Convert Pose
            pose_matrix = get_pose_matrix(gps, compass)
            
            # Update Map (The Wrapper should handle the rest)
            try:
                self.mapper.update(rgb, depth, pose_matrix, self.K)
            except Exception as e:
                print(f"   ⚠️ Mapping Error: {e}")
                
        print("   ✅ Offline Map Built.")
        # Save/Visualize map here
        # self.mapper.save_map("current_map")

    def act(self, observations, goal_category):
        # 1. Collect Data (Always collect, only map when needed)
        self.episode_history.append(observations)

        # 2. Planning Logic
        if self.current_goal_coords is None:
            
            # A. Mapping Phase (Offline)
            if self.use_map:
                self.run_offline_mapping()
                # Map is now built and ready for querying

            # B. Reasoning Phase
            # goal_coords = ... (Ask Qwen/LangChain)
            
            # Placeholder: Dummy goal 1m forward
            self.current_goal_coords = np.array([1.0, 0.0], dtype=np.float32)

        # 3. Navigation Phase
        observations["pointgoal_with_gps_compass"] = self.current_goal_coords
        action = self.local_planner.get_next_action(observations)
        
        # Simple logic to finish if close (for testing)
        if self.current_goal_coords[0] < 0.2:
            return "stop"
            
        return action

# =============================================================================
# 6. MAIN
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
            if step >= 50: done = True
            if env.episode_over: done = True

        metrics = env.get_metrics()
        print(f"📊 Finished. Success: {metrics.get('success')} | SPL: {metrics.get('spl')}")

    env.close()

if __name__ == "__main__":
    main()