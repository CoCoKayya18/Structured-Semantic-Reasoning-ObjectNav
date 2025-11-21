import habitat
import habitat_sim
import torch
import habitat_baselines  # <--- THIS IS THE FIX. THIS REGISTERS THE SENSORS.
from habitat.config import get_config

# --- This script will now work ---

print("--- [1/3] PYTORCH (GPU COMPUTE) CHECK ---")
print(f"PyTorch version: {torch.__version__}")
cuda_available = torch.cuda.is_available()
print(f"CUDA available: {cuda_available}")
if cuda_available:
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    tensor = torch.tensor([1.0, 2.0]).to("cuda")
    print(f"Test tensor on GPU: {tensor.device}")
print("--- PyTorch Check Complete ---")


print("\n--- [2/3] HABITAT-SIM (CPU RENDERER) CHECK ---")
sim_cfg = habitat_sim.SimulatorConfiguration()
sim_cfg.scene_id = "NONE"
agent_cfg = habitat_sim.AgentConfiguration()
cfg = habitat_sim.Configuration(sim_cfg, [agent_cfg])
sim = habitat_sim.Simulator(cfg)
print("--- habitat_sim.Simulator() initialized successfully! ---")
sim.close()
print("--- Habitat-Sim Check Complete ---")


print("\n--- [3/3] HABITAT-LAB (FRAMEWORK) CHECK ---")

# This now works because importing habitat_baselines (above)
# has registered the missing sensor with the habitat.registry.
config = get_config("/opt/habitat-lab/habitat-baselines/habitat_baselines/config/pointnav/ppo_pointnav.yaml")

print("--- habitat.config loaded successfully! ---")
print("--- Attempting to create habitat.Env... ---")

with habitat.Env(config=config) as env:
    print("--- habitat.Env created successfully! ---")
    print("--- Attempting env.reset()... ---")
    obs = env.reset()
    print("--- env.reset() successful! ---")
    
print("\n--- ✅ ALL SYSTEMS ARE GO! ---")
print("Your 'split-brain' (GPU-Compute + CPU-Render) environment is fully functional.")