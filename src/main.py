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

    agent = VLNAgent(agent_config=config.agent)
    env = habitat.Env(config=config)
    obs = env.reset()
    episode = env.current_episode

    print("\n✅ ENVIRONMENT BOOTED")
    scene_hash = os.path.basename(os.path.dirname(episode.scene_id))
    
    steps = 0
    done = False
    
    while not done and steps < 25:
        current_pose = get_current_pose(env.sim)
        
        print("Current Pose:", current_pose)
        
        if "rgb_sensor" in obs:
             rgb_data = obs["rgb_sensor"]
             if rgb_data.max() <= 1.0: rgb_data = (rgb_data * 255).astype(np.uint8)
             else: rgb_data = rgb_data.astype(np.uint8)
             img_path = "current_view.png"
             cv2.imwrite(img_path, cv2.cvtColor(rgb_data, cv2.COLOR_RGB2BGR))
             
             if steps > 0: tools.visualize_alignment(env.sim, rgb_data)

        print(f"Step {steps+1} | Pose: {current_pose} | Thinking...", end="\r")
        
        # Pass 'env.sim' for projection! NO GT Goal.
        action = agent.get_action(
            rgb_image_path=img_path,
            goal=f"Find the {episode.object_category}",
            current_pose=current_pose,
            scene_id=scene_hash,
            sim_instance=env.sim 
        )
        
        print(f"⚡ Executing: {action}") 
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