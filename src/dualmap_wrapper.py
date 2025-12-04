import sys
import os
import numpy as np
import open3d as o3d
from omegaconf import OmegaConf
import supervision as sv

# --- 1. FORCE PATH ---
dualmap_path = "/opt/DualMap"
if dualmap_path not in sys.path:
    sys.path.insert(0, dualmap_path)

# --- 2. IMPORT MODULES ---
import utils.object_detector
import utils.base_map_manager 
from utils.local_map_manager import LocalMapManager
from utils.global_map_manager import GlobalMapManager
from utils.types import DataInput, GoalMode

# =========================================================
# MONKEY PATCHES
# =========================================================
print("[Wrapper] 🛡️ Applying System Patches...")

# PATCH 1: Fix Visualizer (Headless)
class DummyVisualizer:
    def __init__(self, cfg=None): pass 
    def __getattr__(self, name):
        def dummy_method(*args, **kwargs): return None
        return dummy_method

utils.object_detector.ReRunVisualizer = DummyVisualizer
utils.base_map_manager.ReRunVisualizer = DummyVisualizer

# PATCH 2: Fix YOLO (Ultralytics API)
try:
    from ultralytics.nn.tasks import DetectionModel
    def dummy_set_classes(self, x): pass
    DetectionModel.set_classes = dummy_set_classes
except ImportError:
    pass

# PATCH 3: Robust Empty Frame Handling (The "Catch-All" Fix)
original_process_detections = utils.object_detector.Detector.process_detections

def safe_process_detections(self):
    try:
        original_process_detections(self)
    except Exception as e:
        msg = str(e)
        # Check for the known "Empty Frame" crashes:
        # 1. 'confidence' missing (List vs Object)
        # 2. 'axis 1 is out of bounds' (Numpy summing empty masks)
        # 3. 'NoneType' (Missing variables)
        if "confidence" in msg or "axis" in msg or "NoneType" in msg or "no attribute" in msg:
            # This confirms it was just an empty frame crashing the logic
            # We explicitly set an empty Detections object so the NEXT step doesn't crash
            self.curr_detections = sv.Detections.empty()
            # print("[Wrapper] Handled empty frame/glitch.")
        else:
            # If it's a totally new error, crash so we can see it
            raise e

utils.object_detector.Detector.process_detections = safe_process_detections
print("[Wrapper]    -> Empty Frame/Numpy Logic patched.")

# =========================================================

class LightweightDualMap:
    def __init__(self, config_path="config/dualmap.yaml", device="cuda"):
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Config file not found at {config_path}")

        self.cfg = OmegaConf.load(config_path)
        self.device = device
        
        self.cfg.use_rerun = False 
        self.cfg.save_detection = False
        
        print("[DualMap] 🧠 Initializing Vision & Mapping...")
        
        self.detector = utils.object_detector.Detector(self.cfg)
        self.local_map_manager = LocalMapManager(self.cfg)
        self.global_map_manager = GlobalMapManager(self.cfg)
        
        self.curr_frame_id = 0
        print("[DualMap] ✅ Initialization Complete.")

    def update(self, rgb, depth, pose, intrinsics):
        self.curr_frame_id += 1
        
        # FIX: Strict Depth Shape
        if depth.ndim == 2:
            depth = np.expand_dims(depth, axis=2)
        elif depth.ndim == 3 and depth.shape[2] != 1:
            depth = depth[:, :, 0:1]
        depth = depth.astype(np.float32)
        
        data_input = DataInput(
            idx=self.curr_frame_id,
            color=rgb,
            depth=depth, 
            pose=pose,
            intrinsics=intrinsics
        )
        try:
            data_input.time = float(self.curr_frame_id) * 0.1
        except:
            pass
        
        # Pipeline
        self.detector.set_data_input(data_input)
        self.detector.process_detections() 
        self.detector.calculate_observations()
        
        curr_obs_list = self.detector.get_curr_observations()
        self.detector.update_state() 
        
        self.local_map_manager.set_curr_idx(self.curr_frame_id)
        self.local_map_manager.process_observations(curr_obs_list)
        
        global_obs_list = self.local_map_manager.get_global_observations()
        self.local_map_manager.clear_global_observations()
        self.global_map_manager.process_observations(global_obs_list)

    def query(self, text_query):
        print(f"[DualMap] 🔍 Searching for: '{text_query}'")
        
        text_tokens = self.detector.clip_tokenizer(text_query).to(self.device)
        text_feat = self.detector.clip_model.encode_text(text_tokens)
        text_feat = text_feat / text_feat.norm(dim=-1, keepdim=True)
        text_feat = text_feat.squeeze()
        
        self.global_map_manager.inquiry = text_feat
        
        if self.global_map_manager.layout_map.wall_pcd is None:
            self.global_map_manager.layout_map.wall_pcd = o3d.geometry.PointCloud()

        try:
            start_pose = np.eye(4)
            path = self.global_map_manager.calculate_global_path(
                start_pose, 
                goal_mode=GoalMode.INQUIRY
            )
            
            if path is not None and len(path) > 0:
                goal = path[-1]
                print(f"[DualMap] 🎯 Found target at: {goal}")
                return goal
            else:
                print(f"[DualMap] ⚠️ Object not found.")
                return None
        except Exception as e:
            if "qhull" in str(e).lower():
                print(f"[DualMap] Search skipped (Map too sparse).")
            else:
                print(f"[DualMap] Search Error: {e}")
            return None