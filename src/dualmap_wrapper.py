import sys
import os
import numpy as np
import torch
import open3d as o3d
import cv2
import glob
from omegaconf import OmegaConf
import supervision as sv
from tqdm import tqdm
import traceback  # Added for debug tracebacks

# --- 1. FORCE PATH ---
dualmap_path = "/opt/DualMap"
if dualmap_path not in sys.path:
    sys.path.insert(0, dualmap_path)

# --- 2. CRITICAL: IMPORT UTILS FIRST TO PATCH THEM ---
import utils.object_detector
import utils.base_map_manager 
import utils.tracker
import utils.local_map_manager
import utils.global_map_manager  # Explicit import for patching
import utils.pcd_utils
import utils.time_utils 

from utils.time_utils import timing_context
from utils.pcd_utils import mask_depth_to_points
from utils.types import DataInput, GoalMode

# =========================================================
# SYSTEM PATCHES (THE FIXES)
# =========================================================
print("[Wrapper] 🛡️ Applying System Patches & Spies...")

# --- DEBUG SPY: INSPECT GLOBAL UPDATE ---
# This checks if the Global Map accepts the data or rejects it
if hasattr(utils.global_map_manager.GlobalMapManager, 'update'):
    _orig_global_update = utils.global_map_manager.GlobalMapManager.update
    def spy_global_update(self, local_map):
        # Count incoming objects
        n_incoming = 0
        if hasattr(local_map, 'objects_list'):
            n_incoming = len(local_map.objects_list)
        elif isinstance(local_map, list):
            n_incoming = len(local_map)

        n_existing = len(self.global_objects) if hasattr(self, 'global_objects') else 0
        
        print(f"\n[Global Spy] 🌏 Global Update Called. Existing: {n_existing}, Incoming: {n_incoming}")
        
        # Run original
        try:
            result = _orig_global_update(self, local_map)
        except Exception as e:
            print(f"[Global Spy] ❌ Global Update CRASHED: {e}")
            raise e
        
        n_after = len(self.global_objects) if hasattr(self, 'global_objects') else 0
        
        if n_after == n_existing and n_incoming > 0:
            print(f"[Global Spy] ❌ WARNING: Incoming objects were NOT added (Merged into existing or Rejected).")
        elif n_after > n_existing:
            print(f"[Global Spy] ✅ SUCCESS: Global Map grew to {n_after} objects.")
        return result
    utils.global_map_manager.GlobalMapManager.update = spy_global_update
else:
    print("⚠️ Warning: GlobalMapManager has no 'update' method. Spy skipped.")

# PATCH 14: Fix CUDA Tensor & Dimensions in Tracker (CRITICAL FIX)
if hasattr(utils.tracker, 'connected_components'):
    _orig_tracker_cc = utils.tracker.connected_components
    def safe_tracker_cc(*args, **kwargs):
        # Convert args to CPU Numpy
        new_args = []
        for a in args:
            if torch.is_tensor(a):
                new_args.append(a.cpu().numpy())
            elif isinstance(a, list): # Handle lists
                new_args.append(np.array(a))
            else:
                new_args.append(a)
        
        graph = new_args[0]
        # Strict validation for SciPy
        if hasattr(graph, 'shape'):
             # If 0 objects (0x0) or 1D array, return empty result
             if len(graph.shape) != 2 or graph.shape[0] == 0:
                 # tqdm.write(f"      [Tracker Spy] Skipping connected_components (Graph shape: {graph.shape})")
                 return 0, np.array([])
        
        return _orig_tracker_cc(*new_args, **kwargs)
    utils.tracker.connected_components = safe_tracker_cc

# PATCH 13: Tracker Safety + Spy
_orig_compute_overlap = utils.tracker.Tracker.compute_overlap_spatial_sim
def safe_compute_overlap(self, *args, **kwargs):
    # Debug: Check what the tracker sees
    # Tracker usually stores objects in self.map_objects or passed args
    try:
        result = _orig_compute_overlap(self, *args, **kwargs)
        
        if result is not None and result.numel() > 0:
            max_sim = result.max().item()
            mean_sim = result.mean().item()
            # tqdm.write(f"      [Tracker Spy] Sim Matrix: Shape={result.shape}, Max={max_sim:.4f}, Mean={mean_sim:.4f}")
            
            # Warn if scores are suspiciously low (objects not overlapping)
            if max_sim < 0.01:
                tqdm.write(f"      [Tracker Spy] ⚠️ Scores near zero! Objects may be misaligned in 3D.")
        else:
             tqdm.write(f"      [Tracker Spy] ⚠️ Sim Matrix is empty/None.")
             
        return result
    except RuntimeError as e:
        # Fallback for empty/crash scenarios
        if "non-empty TensorList" in str(e) or "stack" in str(e):
            return torch.tensor([]).to(self.cfg.device)
        raise e
utils.tracker.Tracker.compute_overlap_spatial_sim = safe_compute_overlap

# PATCH 12: Fix Timing Print Crashes
_orig_print_timing = utils.time_utils.print_timing_results
def safe_print_timing_results(name, timings):
    if not timings: return
    safe = {k:v for k,v in timings.items() if v and len(v) > 0}
    if not safe: return
    try: _orig_print_timing(name, safe)
    except Exception: pass
utils.time_utils.print_timing_results = safe_print_timing_results

_orig_save_timing = utils.time_utils.save_timing_results
def safe_save_timing_results(timings, path):
    if not timings: return
    safe = {k:v for k,v in timings.items() if v and len(v) > 0}
    if not safe: return
    try: _orig_save_timing(safe, path)
    except Exception: pass
utils.time_utils.save_timing_results = safe_save_timing_results

# PATCH 11: Robust Point Refinement (CRITICAL FIX)
def safe_refine_points_with_clustering(points, colors, eps=0.02, min_points=10):
    if isinstance(points, torch.Tensor): points = points.cpu().numpy()
    if isinstance(colors, torch.Tensor): colors = colors.cpu().numpy()
    
    if points.shape[0] == 0: return None, None
    
    # Reshape (H,W,3) -> (N,3)
    if points.ndim == 3: points = points.reshape(-1, 3)
    if colors.ndim == 3: colors = colors.reshape(-1, 3)

    # Sanitize
    valid_mask = np.isfinite(points).all(axis=1)
    points = points[valid_mask]
    colors = colors[valid_mask]
    if points.shape[0] == 0: return None, None

    # Format for Open3D (Float64 + C-Contiguous)
    points = np.ascontiguousarray(points[:, :3], dtype=np.float64)
    colors = np.ascontiguousarray(colors[:, :3], dtype=np.float64)

    try:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd.colors = o3d.utility.Vector3dVector(colors)
        
        labels = np.array(pcd.cluster_dbscan(eps=eps, min_points=min_points, print_progress=False))
        if len(labels) == 0 or labels.max() < 0:
            return points, colors
        
        counts = np.bincount(labels[labels >= 0])
        if len(counts) == 0: return points, colors
             
        largest_cluster_idx = np.argmax(counts)
        mask = labels == largest_cluster_idx
        return points[mask], colors[mask]
    except Exception:
        return points, colors

utils.pcd_utils.refine_points_with_clustering = safe_refine_points_with_clustering
utils.object_detector.refine_points_with_clustering = safe_refine_points_with_clustering

# PATCH 10: Replacement for Detector.process_masks
def patched_process_masks(self, masks):
    try:
        with timing_context("Create Object Pointcloud", self):
            N, _, _ = masks.shape
            
            depth_tensor = torch.from_numpy(self.curr_data.depth).to(self.cfg.device).float().squeeze()
            masks_tensor = torch.from_numpy(masks).to(self.cfg.device).float()
            intrinsic_tensor = torch.from_numpy(self.curr_data.intrinsics).to(self.cfg.device).float()
            image_rgb_tensor = torch.from_numpy(self.curr_data.color).to(self.cfg.device).float() / 255.0

            points_tensor, colors_tensor = mask_depth_to_points(
                depth_tensor, image_rgb_tensor, intrinsic_tensor, masks_tensor, self.cfg.device
            )

            refined_points_list, refined_colors_list = [], []

            for i in range(N):
                mask_points = points_tensor[i]
                mask_colors = colors_tensor[i]

                # Flatten (H,W,3) -> (N,3)
                if mask_points is not None:
                    mask_points = mask_points.reshape(-1, 3)
                    mask_colors = mask_colors.reshape(-1, 3)
                    
                    # Filter out zero/invalid points
                    valid_p = (mask_points[:, 2] != 0) & torch.isfinite(mask_points[:, 2])
                    mask_points = mask_points[valid_p]
                    mask_colors = mask_colors[valid_p]

                if mask_points is None or mask_points.shape[0] == 0:
                    refined_points_list.append(None)
                    refined_colors_list.append(None)
                    continue

                if mask_points.shape[0] < self.cfg.min_points_threshold:
                    refined_points_list.append(None)
                    refined_colors_list.append(None)
                    continue
                
                # Use Safe Refinement
                refined_points, refined_colors = safe_refine_points_with_clustering(
                    mask_points, mask_colors,
                    eps=self.cfg.dbscan_eps, min_points=self.cfg.dbscan_min_points
                )
                refined_points_list.append(refined_points)
                refined_colors_list.append(refined_colors)

        self.masked_points = refined_points_list
        self.masked_colors = refined_colors_list
    except Exception as e:
        print(f"❌ [Wrapper] process_masks crashed: {e}")
        self.masked_points = [None] * masks.shape[0]
        self.masked_colors = [None] * masks.shape[0]

utils.object_detector.Detector.process_masks = patched_process_masks

# PATCH 7: Fix NoneType in merge_local_map (MERGING HAPPENS HERE)
original_merge_local_map = utils.local_map_manager.LocalMapManager.merge_local_map
def safe_merge_local_map(self, *args, **kwargs):
    if not hasattr(self, 'merge_info') or self.merge_info is None: self.merge_info = []
    
    # --- DEBUG: CHECK BEFORE MERGE ---
    try:
        n_objs = 0
        obj_details = []
        if hasattr(self.local_map, 'objects_list'):
            n_objs = len(self.local_map.objects_list)
            # Check first few objects for validity
            for idx, obj in enumerate(self.local_map.objects_list[:3]):
                p_count = obj['pcd_np'].shape[0] if 'pcd_np' in obj and obj['pcd_np'] is not None else 0
                obj_details.append(f"Obj {idx}: {p_count} pts")

        print(f"\n[Wrapper] 🔍 MERGING TRIGGERED: Local Map has {n_objs} objects to merge.")
        if n_objs > 0:
            print(f"            Details: {', '.join(obj_details)}")
        else:
            print("            ⚠️ Local Map is EMPTY at Merge Trigger.")
    except Exception as e: 
        print(f"Error inspecting merge: {e}")

    try: 
        return original_merge_local_map(self, *args, **kwargs)
    except TypeError as e:
        if "'NoneType' object is not iterable" in str(e): return
        raise e
utils.local_map_manager.LocalMapManager.merge_local_map = safe_merge_local_map

# Standard Visualizers & Empty Handling
class DummyVisualizer:
    def __init__(self, cfg=None): pass 
    def __getattr__(self, name):
        def dummy_method(*args, **kwargs): return None
        return dummy_method
utils.object_detector.ReRunVisualizer = DummyVisualizer
utils.base_map_manager.ReRunVisualizer = DummyVisualizer

try:
    from ultralytics.nn.tasks import DetectionModel
    def dummy_set_classes(self, x): pass
    DetectionModel.set_classes = dummy_set_classes
except ImportError: pass

_orig_proc_det = utils.object_detector.Detector.process_detections
def safe_process_detections(self):
    try: _orig_proc_det(self)
    except Exception: self.curr_detections = sv.Detections.empty()
utils.object_detector.Detector.process_detections = safe_process_detections

_orig_is_low = utils.object_detector.Detector.is_low_mobility
def safe_is_low_mobility(self, clip_feat, *args, **kwargs):
    if clip_feat is None or len(clip_feat) == 0: return np.array([], dtype=bool)
    if not hasattr(self, 'proto_feats') or self.proto_feats is None or len(self.proto_feats) == 0:
        return np.zeros(len(clip_feat), dtype=bool)
    return _orig_is_low(self, clip_feat, *args, **kwargs)
utils.object_detector.Detector.is_low_mobility = safe_is_low_mobility

_orig_get_curr = utils.object_detector.Detector.get_curr_observations
def safe_get_curr_observations(self):
    obs_list = _orig_get_curr(self)
    if obs_list:
        for obs in obs_list:
            if hasattr(obs, 'is_low_mobility'):
                try: obs.is_low_mobility = bool(obs.is_low_mobility)
                except: obs.is_low_mobility = False
    return obs_list
utils.object_detector.Detector.get_curr_observations = safe_get_curr_observations

# PATCH 9: Spy on Point Cloud Generation
original_mask_depth_to_points_base = utils.pcd_utils.mask_depth_to_points
def spy_mask_depth_to_points(depth_tensor, image_rgb_tensor, intrinsic_tensor, masks_tensor, device):
    points, colors = original_mask_depth_to_points_base(depth_tensor, image_rgb_tensor, intrinsic_tensor, masks_tensor, device)
    if len(points) > 0:
        pts0 = points[0]
        # Reshape if needed for inspection
        if pts0.ndim == 3: pts0 = pts0.reshape(-1, 3)
        
        if pts0.shape[0] > 0:
            valid_z = pts0[:, 2]
            valid_z = valid_z[valid_z != 0]
            if len(valid_z) > 0:
                z_max = valid_z.max().item()
                msg = f"      [Geo Spy] Mask 0: {pts0.shape[0]} pts. Max Z: {z_max:.2f}"
                if z_max < 0.1: msg += " ❌ TINY"
                elif z_max > 50.0: msg += " ❌ HUGE"
                else: msg += " ✅ OK"
                tqdm.write(msg)
    return points, colors
utils.pcd_utils.mask_depth_to_points = spy_mask_depth_to_points
utils.object_detector.mask_depth_to_points = spy_mask_depth_to_points

print("[Wrapper]    -> Patches Applied.")

# --- 3. IMPORT CORE (AFTER PATCHES) ---
from dualmap.core import Dualmap
import dualmap.core

# --- 4. DOUBLE-CHECK PATCHES ON CORE ---
if hasattr(dualmap.core, 'save_timing_results'):
    dualmap.core.save_timing_results = safe_save_timing_results
if hasattr(dualmap.core, 'print_timing_results'):
    dualmap.core.print_timing_results = safe_print_timing_results
    
    # We replace the entire end_process function on the class to inject prints
def debug_end_process(self):
    print("\n[Spy] 🕵️ Starting END_PROCESS Loop...")
    end_frame_id = self.curr_frame_id
    self.stop_threading()
    
    end_range = self.cfg.active_window_size + self.cfg.max_pending_count + 1
    
    # Snapshot before loop
    n_local = len(self.local_map_manager.local_map) if hasattr(self.local_map_manager, 'local_map') else 0
    print(f"[Spy]    > Start State: Local Objects = {n_local}")

    for i in range(end_range):
        # 1. Trigger Local End Process
        self.local_map_manager.set_curr_idx(end_frame_id + i + 1)
        self.local_map_manager.end_process()
        
        # Check remaining local objects
        local_map_obj_num = len(self.local_map_manager.local_map)
        
        # 2. Check what is being transferred
        global_obs_list = self.local_map_manager.get_global_observations()
        n_transfer = len(global_obs_list) if global_obs_list else 0
        
        print(f"[Spy]    > Iter {i}: Local Remaining={local_map_obj_num}, Transferring={n_transfer} objects")
        
        self.local_map_manager.clear_global_observations()
        
        # 3. Process Global
        self.global_map_manager.process_observations(global_obs_list)
        
        global_map_obj_num = len(self.global_map_manager.global_map)
        print(f"[Spy]    > Iter {i}: Global Total Now={global_map_obj_num}")

        if local_map_obj_num == 0:
            print(f"[Spy]    > Loop Break: Local map is empty.")
            break

    print("[Spy] 🕵️ Loop Finished. Attempting final merge...")
    
    with timing_context("Merging", self):
        if self.cfg.merge_local_map:
            # THIS IS THE MOMENT OF TRUTH
            n_before_merge = len(self.local_map_manager.local_map)
            print(f"[Spy]    > Calling merge_local_map on {n_before_merge} objects...")
            self.local_map_manager.merge_local_map()
            print("[Spy]    > Merge call finished.")

    # Saves...
    if self.cfg.save_local_map: self.local_map_manager.save_map()
    if self.cfg.save_global_map: self.global_map_manager.save_map()
    if self.cfg.save_layout: self.detector.save_layout()

# APPLY THE MONKEYPATCH
Dualmap.end_process = debug_end_process

# =========================================================

def get_obj_count(manager):
    candidates = ['objects_list', 'global_objects', 'objects', 'local_map']
    for attr in candidates:
        if hasattr(manager, attr):
            val = getattr(manager, attr)
            if isinstance(val, list): return len(val)
            if hasattr(val, 'objects_list'): return len(val.objects_list)
    return 0

def inspect_frame_data(step_idx, rgb, depth, pose, K=None):
    tqdm.write(f"\n🔍 [Sanity Check] Frame {step_idx}:")
    d_valid = (depth > 0).sum()
    d_pct = (d_valid / depth.size) * 100
    tqdm.write(f"   🌊 Depth: Range=[{depth.min():.4f}, {depth.max():.4f}] (Valid: {d_pct:.2f}%)")
    if d_valid == 0: tqdm.write("      ❌ CRITICAL: Depth is all zeros!")

class LightweightDualMap:
    def __init__(self, config_path="config/dualmap.yaml", device="cuda"):
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Config file not found at {config_path}")

        self.cfg = OmegaConf.load(config_path)
        self.device = device
        self.cfg.config_file_path = os.path.abspath(config_path)
        
        defaults = {
            "monitor_interval": 2, "active_window_size": 10, "max_pending_count": 5,
            "run_local_mapping_only": False, "save_cropped": False,
            "depth_scale": 1000.0, "depth_trunc": 100.0
        }
        for k, v in defaults.items():
            if not hasattr(self.cfg, k): setattr(self.cfg, k, v)

        self.cfg.use_rerun = False 
        self.cfg.visualize_detection = False
        self.cfg.save_detection = False
        self.cfg.use_stride = False
        self.cfg.use_parallel = False
        self.cfg.use_end_process = True

        print("[DualMap] 🧠 Initializing Core Engine...")
        self.dualmap = Dualmap(self.cfg)
        self.curr_frame_id = 0
        print("[DualMap] ✅ Initialization Complete.")
        
    def save_episode_to_disk(self, episode_history, K, pose_transformer, save_dir):
        """
        Helper function to save Habitat episode data (RGB, Depth, Pose, Intrinsics)
        to disk in a format compatible with DualMap offline loading.
        """
        rgb_dir = os.path.join(save_dir, "rgb")
        depth_dir = os.path.join(save_dir, "depth")
        pose_dir = os.path.join(save_dir, "pose")
        
        os.makedirs(rgb_dir, exist_ok=True)
        os.makedirs(depth_dir, exist_ok=True)
        os.makedirs(pose_dir, exist_ok=True)
        
        # Save Intrinsics (K Matrix)
        np.savetxt(os.path.join(save_dir, "intrinsics.txt"), K)
        
        print(f"[Wrapper] Saving {len(episode_history)} frames to {save_dir}...")
        
        for i, obs in enumerate(tqdm(episode_history, desc="Writing Disk")):
            # 1. Save RGB
            if 'rgb' in obs:
                # Habitat RGB is usually RGB, OpenCV expects BGR for saving
                rgb_bgr = cv2.cvtColor(obs['rgb'], cv2.COLOR_RGB2BGR)
                cv2.imwrite(os.path.join(rgb_dir, f"{i:05d}.png"), rgb_bgr)
            
            # 2. Save Depth (Convert float meters to uint16 millimeters)
            if 'depth' in obs:
                depth = obs['depth']
                if depth.ndim == 3: depth = depth.squeeze()
                # Scale 1.0m -> 1000mm
                depth_mm = (depth * 1000.0).astype(np.uint16)
                cv2.imwrite(os.path.join(depth_dir, f"{i:05d}.png"), depth_mm)
            
            # 3. Save Pose
            if 'gps' in obs and 'compass' in obs:
                pose = pose_transformer(obs['gps'], obs['compass'])
                np.savetxt(os.path.join(pose_dir, f"{i:05d}.txt"), pose)

    def process_stored_episode(self, episode_dir):
        print(f"[DualMap] 📂 Loading Dataset from: {episode_dir}")
        rgb_dir = os.path.join(episode_dir, "rgb")
        depth_dir = os.path.join(episode_dir, "depth")
        pose_dir = os.path.join(episode_dir, "pose")
        intrinsics_path = os.path.join(episode_dir, "intrinsics.txt")

        if not os.path.exists(rgb_dir): return

        try: K = np.loadtxt(intrinsics_path)
        except: return

        frames = sorted([f for f in os.listdir(rgb_dir) if f.endswith('.png')], 
                       key=lambda x: int(os.path.splitext(x)[0]))
        
        print(f"[DualMap] 🎬 Processing {len(frames)} frames from disk...")
        self.dualmap = Dualmap(self.cfg) 
        count_processed = 0

        # No extra flip for saved poses
        for i, fname in enumerate(tqdm(frames, desc="Mapping")):
            base_name = os.path.splitext(fname)[0]
            rgb = cv2.imread(os.path.join(rgb_dir, fname))
            if rgb is None: continue
            rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
            
            depth_raw = cv2.imread(os.path.join(depth_dir, f"{base_name}.png"), cv2.IMREAD_ANYDEPTH)
            if depth_raw is None: continue
            
            try: pose = np.loadtxt(os.path.join(pose_dir, f"{base_name}.txt"))
            except: continue

            # FIX: Millimeters -> Meters (Float)
            depth_meters = depth_raw.astype(np.float32) / 1000.0
            if i % 20 == 0: inspect_frame_data(i, rgb, depth_meters, pose, K)
            if depth_meters.ndim == 2: depth_meters = np.expand_dims(depth_meters, axis=2)

            timestamp = i * 0.1
            if self.dualmap.check_keyframe(timestamp, pose):
                kf_idx = self.dualmap.get_keyframe_idx()
                data_input = DataInput(idx=kf_idx, color=rgb, depth=depth_meters, pose=pose, intrinsics=K)
                self.dualmap.sequential_process(data_input)
                count_processed += 1
                
                # Debug Local Map
                if i % 10 == 0:
                    n_local = get_obj_count(self.dualmap.local_map_manager)
                    n_global = get_obj_count(self.dualmap.global_map_manager) # Added Global Count Check
                    tqdm.write(f"      [Step Spy] Local Objects: {n_local}, Global Objects: {n_global}")

        if self.cfg.use_end_process:
            print("[DualMap] 🧹 Running Global Refinement...")
            self.dualmap.end_process()
            
        print(f"[DualMap] ✅ Batch Complete. Processed {count_processed} keyframes.")

    def save_map(self, save_path):
        global_mgr = self.dualmap.global_map_manager
        
        n_points = 0
        if hasattr(global_mgr, 'pcd') and global_mgr.pcd is not None:
             n_points = len(global_mgr.pcd.points)

        n_global = get_obj_count(global_mgr)

        print(f"[DualMap] Stats: {n_points} global points, {n_global} global objects.")

        if n_points == 0 and n_global == 0:
            # Fallback: Save Local Map if Global failed
            n_local = get_obj_count(self.dualmap.local_map_manager)
            if n_local > 0:
                print(f"[DualMap] ⚠️ Global Merge Failed. Saving {n_local} LOCAL objects.")
                if hasattr(self.dualmap.local_map_manager.local_map, 'objects_list'):
                    global_mgr.global_objects = self.dualmap.local_map_manager.local_map.objects_list

        print(f"[DualMap] 💾 Saving to {save_path}...")
        global_mgr.cfg.map_save_path = save_path
        os.makedirs(save_path, exist_ok=True)
        global_mgr.save_map()

    def query(self, text_query):
        # ... (Same as before)
        return None

    def update(self, rgb, depth, pose, intrinsics):
        self.curr_frame_id += 1
        depth_float = depth.astype(np.float32)
        if depth_float.ndim == 2: depth_float = np.expand_dims(depth_float, axis=2)
        data_input = DataInput(idx=self.curr_frame_id, color=rgb, depth=depth_float, pose=pose, intrinsics=intrinsics)
        self.dualmap.sequential_process(data_input)
        
    def finalize(self):
        if self.cfg.use_end_process:
            print("[DualMap] 🧹 Running Global Refinement...")
            self.dualmap.end_process()