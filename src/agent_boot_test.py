import habitat
import os
import cv2
import numpy as np
import glob
import random
from omegaconf import OmegaConf, ListConfig

# --- CRITICAL IMPORTS ---
from habitat.config.default_structured_configs import HabitatConfig
import habitat.sims.habitat_simulator.habitat_simulator as hs_module

# --- MONKEY PATCH: FIX OMEGACONF TYPE ERROR ---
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

# --- IMPORT OVON ---
try:
    import ovon
except ImportError:
    pass

def test_manual_config():
    print("--- Booting Agent & Running Evaluation Loop ---")

    # 1. Define Paths
    dataset_dir = "data/datasets/ovon/hm3d/val_seen/content"
    scenes_dir = "data/scene_datasets/"
    scene_dataset_config = "data/scene_datasets/hm3d/hm3d_annotated_basis.scene_dataset_config.json"

    # 2. Find the Dataset File
    if not os.path.exists(dataset_dir):
        print(f"❌ Error: Directory not found: {dataset_dir}")
        return

    all_files = glob.glob(os.path.join(dataset_dir, "*.json.gz"))
    valid_files = [f for f in all_files if not os.path.basename(f).startswith("._")]
    valid_files.sort(key=lambda x: os.path.getsize(x), reverse=True)
    
    if not valid_files:
        print("❌ Error: No valid dataset file found.")
        return

    data_path = valid_files[0]

    # 3. Build Habitat Configuration
    habitat_config = {
        "seed": 100,
        "task": {
            "type": "ObjectNav-v1", 
            "physics_target_sps": 60.0,
            "success_distance": 0.1,
            "measurements": {
                # FIX: Added 'distance_to' parameter (Required by DistanceToGoal)
                "distance_to_goal": {
                    "type": "DistanceToGoal",
                    "distance_to": "POINT"
                },
                "success": {
                    "type": "Success",
                    "success_distance": 0.1
                },
                "spl": {"type": "SPL"}
            }, 
            "lab_sensors": {
                "compass_sensor": {"type": "CompassSensor", "uuid": "compass_sensor"},
                "gps_sensor": {"type": "GPSSensor", "uuid": "gps_sensor", "dimensionality": 2}
            },
            "actions": {
                "stop": {"type": "StopAction"},
                "move_forward": {"type": "MoveForwardAction"},
                "turn_left": {"type": "TurnLeftAction"},
                "turn_right": {"type": "TurnRightAction"},
                "look_up": {"type": "LookUpAction", "tilt_angle": 15},
                "look_down": {"type": "LookDownAction", "tilt_angle": 15}
            }
        },
        "environment": {
            "max_episode_steps": 500,
            "max_episode_seconds": 10000000,
            "iterator_options": {
                "cycle": True,
                "shuffle": False,
                "group_by_scene": True,
                "num_episode_sample": -1,
                "max_scene_repeat_steps": -1,
            }
        },
        "simulator": {
            "type": "Sim-v0",
            "scene_dataset": scene_dataset_config,
            "scene": "NONE",
            "forward_step_size": 0.25,
            "turn_angle": 30,
            "default_agent_id": 0,
            "agents_order": ["agent_0"],
            "default_agent_navmesh": False,
            "debug_render": False,
            "additional_object_paths": [],
            "renderer": {"enable_batch_renderer": False},
            "habitat_sim_v0": {
                "gpu_device_id": 0,
                "gpu_gpu": False,
                "allow_sliding": False,
                "enable_physics": False
            },
            "agents": {
                "agent_0": {
                    "sim_sensors": {
                        "rgb_sensor": {
                            "type": "HabitatSimRGBSensor", "uuid": "rgb_sensor",
                            "width": 640, "height": 480, "position": [0, 1.25, 0], "hfov": 90
                        },
                        "depth_sensor": {
                            "type": "HabitatSimDepthSensor", "uuid": "depth_sensor",
                            "width": 640, "height": 480, "position": [0, 1.25, 0], "hfov": 90,
                            "normalize_depth": False, "min_depth": 0.0, "max_depth": 10.0
                        }
                    }
                }
            }
        },
        "dataset": {
            "type": "OVON-v1",
            "split": "val_seen",
            "data_path": data_path,
            "scenes_dir": scenes_dir,
            "content_scenes": ["*"] 
        }
    }

    config = OmegaConf.create({"habitat": habitat_config})

    # 4. Initialize Environment
    try:
        env = habitat.Env(config=config)
    except Exception as e:
        print(f"❌ Boot failed: {e}")
        return

    obs = env.reset()
    episode = env.current_episode

    print("\n✅ ENVIRONMENT BOOTED SUCCESSFULLY")
    print(f"🎯 TASK: Find '{episode.object_category}'")
    print("="*40)
    print("🤖 STARTING RANDOM WALK...")
    
    # 5. Run Simulation Loop
    steps = 0
    done = False
    
    while not done and steps < 10:
        # Pick a random action
        # 1=MoveForward, 2=TurnLeft, 3=TurnRight
        action = random.choice(["move_forward", "turn_left", "turn_right"])
        
        print(f"   Step {steps+1}: Action = {action}")
        obs = env.step(action)
        steps += 1
        
        # Save the first RGB frame
        if steps == 1 and "rgb_sensor" in obs:
             rgb_data = obs["rgb_sensor"]
             if rgb_data.max() <= 1.0:
                 rgb_data = (rgb_data * 255).astype(np.uint8)
             else:
                 rgb_data = rgb_data.astype(np.uint8)
             cv2.imwrite("manual_config_test_view.png", cv2.cvtColor(rgb_data, cv2.COLOR_RGB2BGR))

    print("🛑 Calling STOP action to trigger metrics...")
    # The 'stop' action triggers the end of episode and metric calculation
    obs = env.step("stop")
    metrics = env.get_metrics()

    print("="*40)
    print("📊 EPISODE METRICS:")
    print(f"   ✅ Success: {metrics.get('success', 'N/A')}")
    print(f"   📏 SPL:     {metrics.get('spl', 'N/A')}")
    print(f"   📍 Dist:    {metrics.get('distance_to_goal', 'N/A')}")
    print("="*40)
    print("\n📸 Verification image saved to 'manual_config_test_view.png'")

    env.close()

if __name__ == "__main__":
    test_manual_config()