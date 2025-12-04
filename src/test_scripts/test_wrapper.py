import habitat_sim
import numpy as np
import os
import sys
import magnum as mn
import open3d as o3d
from collections import deque
import torch
from habitat_sim.agent import AgentConfiguration
import warnings
import cv2

# --- Required DualMap Imports for Hack (Need GlobalObject) ---
# NOTE: We keep these imports even though we removed the injection
from utils.object import GlobalObject 
from utils.types import Observation
# -------------------------------------------------------------

warnings.filterwarnings("ignore", category=UserWarning) 
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from dualmap_wrapper import LightweightDualMap
except ImportError as e:
    print(f"Wrapper Import Error: {e}")
    sys.exit(1)

def make_cfg(settings):
    sim_cfg = habitat_sim.SimulatorConfiguration()
    sim_cfg.scene_id = settings["scene"]
    sim_cfg.enable_physics = True
    sim_cfg.gpu_device_id = 0
    
    agent_cfg = habitat_sim.agent.AgentConfiguration()
    agent_cfg.action_space = {
        "move_forward": habitat_sim.ActionSpec("move_forward", habitat_sim.ActuationSpec(amount=0.25)),
        "turn_left": habitat_sim.ActionSpec("turn_left", habitat_sim.ActuationSpec(amount=15.0)),
        "turn_right": habitat_sim.ActionSpec("turn_right", habitat_sim.ActuationSpec(amount=15.0)),
        "stop": habitat_sim.ActionSpec("stop"),
    }
    
    rgb_sensor_spec = habitat_sim.CameraSensorSpec()
    rgb_sensor_spec.uuid = "color_sensor"
    rgb_sensor_spec.sensor_type = habitat_sim.SensorType.COLOR
    rgb_sensor_spec.resolution = [settings["height"], settings["width"]]
    rgb_sensor_spec.position = [0.0, settings["sensor_height"], 0.0]
    depth_sensor_spec = habitat_sim.CameraSensorSpec()
    depth_sensor_spec.uuid = "depth_sensor"
    depth_sensor_spec.sensor_type = habitat_sim.SensorType.DEPTH
    depth_sensor_spec.resolution = [settings["height"], settings["width"]]
    depth_sensor_spec.position = [0.0, settings["sensor_height"], 0.0]
    agent_cfg.sensor_specifications = [rgb_sensor_spec, depth_sensor_spec]
    return habitat_sim.Configuration(sim_cfg, [agent_cfg])

def get_intrinsics(width, height, fov_deg):
    fov_rad = np.deg2rad(fov_deg)
    focal_length = 0.5 * height / np.tan(fov_rad / 2)
    K = np.eye(3)
    K[0, 0] = focal_length
    K[1, 1] = focal_length
    K[0, 2] = width / 2
    K[1, 2] = height / 2
    return K


def main():
    print("==========================================")
    print("   FINAL SAVE TEST (FORCING OBJECT WRITE) ")
    print("==========================================")
    
    test_scene = "/workspace/data/scene_datasets/habitat_testsets/scene_datasets/habitat-test-scenes/van-gogh-room.glb" 
    
    if not os.path.exists(test_scene):
        print(f"❌ ERROR: Scene file missing at {test_scene}")
        return

    settings = {"width": 640, "height": 480, "scene": test_scene, "sensor_height": 1.5, "fov": 90}

    # 1. Initialize Systems
    print("[Test] Initializing Simulator & Mapper...")
    cfg = make_cfg(settings)
    sim = habitat_sim.Simulator(cfg)
    agent = sim.initialize_agent(0)
    agent.set_state(habitat_sim.AgentState(position=np.array([0.0, 1.0, 0.0])))
    print("[Test] ✅ Simulator Started.")

    try:
        mapper = LightweightDualMap("config/dualmap.yaml")
        print("[Test] ✅ DualMap Loaded.")
    except Exception as e:
        print(f"❌ Failed to load DualMap: {e}")
        sim.close()
        return

    K = get_intrinsics(settings["width"], settings["height"], 90)

    # --- SIMPLE MAP BUILD LOOP --- 
    print("\n[Test] --- Running 5 Steps of Movement ---")
    current_action = "move_forward"
    
    for step_count in range(5):
        obs = sim.step(current_action)
        state = agent.get_state()
        rot_quat = habitat_sim.utils.common.quat_to_magnum(state.rotation)
        pos_vec = mn.Vector3(state.position)
        trans_mat = mn.Matrix4.from_(rot_quat.to_matrix(), pos_vec)
        pose_matrix = np.array(trans_mat)
        
        try:
            mapper.update(obs["color_sensor"][:, :, :3], obs["depth_sensor"], pose_matrix, K)
            print(f"STEP {step_count+1}: -> ✅ Map Updated.")
        except Exception as e:
            print(f"❌ CRASH in mapper.update(): {e}")
            break
        
    # --- EVALUATION & SAVE ---
    print("\n[Test] --- FINAL CHECK & SAVE ---")
    
    # 1. Force directory creation
    save_dir = mapper.cfg.map_save_path
    os.makedirs(save_dir, exist_ok=True)
    
    # 2. Save the Final Map
    try:
        mapper.global_map_manager.save_map()
        print(f"💾 Map SAVED successfully to {save_dir}")
        print("🎉 SUCCESS: The system is configured, but the map is empty.")
    except Exception as e:
         print(f"❌ CRITICAL SAVE FAILURE: {e}")

    # 3. Final Query (Will now run without crashing)
    final_query = mapper.query("chair")
    print(f"Final Test Query (Chair): {final_query}")

    sim.close()

if __name__ == "__main__":
    main()