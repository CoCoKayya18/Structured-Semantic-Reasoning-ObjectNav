import sys
import numpy as np
import torch
import open3d as o3d
import logging
import supervision as sv
import os
import shutil
import cv2
from PIL import Image

# Setup Logger
logger = logging.getLogger("DualMap_Patches")
logger.setLevel(logging.INFO)
if not logger.handlers:
    ch = logging.StreamHandler()
    formatter = logging.Formatter('%(asctime)s - [PatchDebug] - %(message)s')
    ch.setFormatter(formatter)
    logger.addHandler(ch)

# Force Path
dualmap_path = "/opt/DualMap"
if dualmap_path not in sys.path:
    sys.path.insert(0, dualmap_path)

import utils.tracker
import utils.time_utils
import utils.pcd_utils
import utils.object_detector
import utils.base_map_manager
import utils.local_map_manager
import utils.dataset
import utils.object
from utils.types import LocalObservation
from utils.pcd_utils import mask_depth_to_points, safe_create_bbox

# --- GLOBAL FLAG FOR CLEANING ---
_HAS_CLEANED_DEBUG_DIR = False

# --- HELPER CLASSES ---
class MockObjectClasses:
    def __init__(self):
        self.classes = ["unknown"] * 1000 
        try:
            if os.path.exists("configs/coco_classes.txt"):
                with open("configs/coco_classes.txt", 'r') as f:
                    self.classes = [line.strip() for line in f.readlines()]
        except: pass
    
    def get_classes_arr(self): return self.classes
    def get_class_color(self, name): return [0, 255, 0] 

class DummyVis:
    def __init__(self, cfg=None): self.obj_classes = MockObjectClasses()
    def __getattr__(self, name): return lambda *args, **kwargs: None

# --- MAP SPY ---
def patched_update_local_map(self, curr_obs):
    try:
        if hasattr(utils.local_map_manager.LocalMapManager, '_original_update_local_map'):
            utils.local_map_manager.LocalMapManager._original_update_local_map(self, curr_obs)
            
        current_count = len(self.local_map) if hasattr(self, 'local_map') else 0
        logger.info(f"[Map Spy] 🗺️ Local Map Count after update: {current_count}")
        
    except Exception as e:
        logger.error(f"[Map Spy] 💥 CRASHED inside Update Loop: {e}")
        raise e
    
def debug_merge_local_map(self):
    """
    DETECTIVE MODE: Runs standard logic but prints WHY objects are dying.
    """
    logger.info(f"\n[MapDetective] 🕵️ STARTING MERGE. Local Objects Input: {len(self.local_map)}")
    
    # Check if we even have objects to merge
    if len(self.local_map) == 0:
        logger.warning("[MapDetective] ⚠️ Input map is empty. Nothing to merge.")
        return

    # 1. Setup Tracker
    self.tracker.set_current_frame(self.local_map)
    self.tracker.set_ref_map(self.local_map)
    
    # 2. Run Matching
    logger.info("[MapDetective] ⏳ Running Tracker Matching...")
    self.tracker.matching_map(is_map_only=True)

    # 3. Inspect Results
    self.merge_info = self.tracker.get_merge_info()
    logger.info(f"[MapDetective] 📋 Raw Merge Info from Tracker: {self.merge_info}")

    if not self.merge_info:
        logger.error("[MapDetective] ❌ CRITICAL: Tracker returned EMPTY merge info! It rejected all objects.")
        logger.error("[MapDetective] -> Likely Cause: merge_iou_threshold is too high for fuzzy points.")
        self.local_map = []
        return

    # 4. Perform Merge
    new_local_map = []
    kept_count = 0
    merged_count = 0
    
    for indices in self.merge_info:
        if len(indices) == 1:
            # Keep existing
            new_local_map.append(self.local_map[indices[0]])
            kept_count += 1
        else:
            # Merge multiple
            logger.info(f"[MapDetective] 🔗 Merging objects at indices: {indices}")
            new_local_map.append(
                self.merge_local_object([self.local_map[i] for i in indices])
            )
            merged_count += 1

    logger.info(f"[MapDetective] 📊 RESULT: Kept {kept_count} single, Merged {merged_count} groups.")
    logger.info(f"[MapDetective] 🏁 Final Map Size: {len(new_local_map)} (Original: {len(self.local_map)})")

    self.local_map = new_local_map

    if self.cfg.use_rerun:
        self.visualize_local_map()

# --- PATCH FUNCTIONS ---

def patched_detector_init(self, cfg):
    global _HAS_CLEANED_DEBUG_DIR
    self.cfg = cfg
    self.device = cfg.device
    self.data_thread = None 
    self.classes = None
    self.curr_observations = [] 
    self.curr_results = {}
    
    # --- 🧹 CLEANUP DEBUG FOLDER ON STARTUP ---
    self.debug_root = "data/debug_sam"
    
    # Define sub-folders for dual viewing
    self.dir_raw = os.path.join(self.debug_root, "_VIEW_1_RAW_DEBUG")
    self.dir_accepted = os.path.join(self.debug_root, "_VIEW_2_ACCEPTED_ONLY")
    
    if not _HAS_CLEANED_DEBUG_DIR:
        if os.path.exists(self.debug_root):
            try:
                shutil.rmtree(self.debug_root)
                logger.info(f"🧹 Wiped debug directory: {self.debug_root}")
            except Exception as e:
                logger.warning(f"Could not clean debug dir: {e}")
        
        os.makedirs(self.debug_root, exist_ok=True)
        os.makedirs(self.dir_raw, exist_ok=True)
        os.makedirs(self.dir_accepted, exist_ok=True)
        _HAS_CLEANED_DEBUG_DIR = True
    # ------------------------------------------
    
    try:
        if hasattr(utils.object_detector.Detector, '_original_init'):
            utils.object_detector.Detector._original_init(self, cfg)
    except Exception as e:
        logger.warning(f"Original Init Partial Fail: {e}")

    # --- 🧠 SMART MODEL SWITCHER ---
    if not hasattr(self, 'fastsam') or self.fastsam is None:
        try:
            from ultralytics import SAM, FastSAM
            
            if cfg.use_fastsam:
                path = getattr(cfg, 'fastsam', {}).get('model_path', 'models/FastSAM-x.pt')
                print(f"[System]       -> 🚀 Loading FastSAM ({path}) for Speed...")
                self.fastsam = FastSAM(path)
            else:
                path = getattr(cfg, 'sam', {}).get('model_path', 'models/sam_b.pt')
                print(f"[System]       -> 💎 Loading Standard SAM ({path}) for Precision...")
                self.fastsam = SAM(path) 
                
        except Exception as e:
            logger.error(f"Model Load Failed: {e}")

    if not hasattr(self, 'sam') or self.sam is None:
        class DummySAM:
            def predict(self, *args, **kwargs): return []
        self.sam = DummySAM()

def patched_process_detections(self):
    color = self.curr_data.color
    self.curr_observations = [] 
    self.curr_results = {}

    if not hasattr(self, 'fastsam'): return

    try:
        # --- 🔄 SMART INFERENCE CALL 🔄 ---
        if self.cfg.use_fastsam:
            conf = getattr(self.cfg, 'fastsam_confidence', 0.25)
            results = self.fastsam(color, device=self.device, retina_masks=True, imgsz=640, conf=conf, iou=0.9, verbose=False)
        else:
            results = self.fastsam(color, device=self.device, retina_masks=True, imgsz=640, verbose=False)
        
        if len(results) == 0 or results[0].masks is None: return
            
        res = results[0]
        raw_conf = res.boxes.conf.cpu().numpy() if res.boxes.conf is not None else np.ones(len(res.masks))
        raw_xyxy = res.boxes.xyxy.cpu().numpy()
        raw_masks = res.masks.data.cpu().numpy().astype(bool)
        n = len(raw_masks)
        
        # --- FILTERING ---
        keep_indices = []
        min_pts = getattr(self.cfg, 'min_points_threshold', 50) 
        
        for i in range(n):
            if np.sum(raw_masks[i]) < min_pts: continue
            keep_indices.append(i)
            
        if len(keep_indices) == 0: return

        confidence_np = raw_conf[keep_indices]
        xyxy_np = raw_xyxy[keep_indices]
        masks_np = raw_masks[keep_indices]
        n = len(keep_indices) 
        
        unknown_id = len(self.obj_classes.get_classes_arr()) - 1
        class_id_np = np.full(n, unknown_id, dtype=int)

        detections = sv.Detections(xyxy=xyxy_np, confidence=confidence_np, class_id=class_id_np, mask=masks_np)
        
        # --- RUN CLIP & SAVE DEBUG IMAGES ---
        # Note: We pass detections here so we can visualize them inside the function
        image_crops, image_feats, text_feats = self.compute_clip_features_batched(
            color, detections, 
            self.clip_model, self.clip_tokenizer, self.clip_preprocess,
            self.device, self.obj_classes.get_classes_arr()
        )
        
        if image_feats is None: return

        # --- CALCULATE BEST MATCHES (VLN OPTIMIZED) ---
        if hasattr(self, 'class_feats') and self.class_feats is not None:
             import torch.nn.functional as F
             
             # 1. Prepare Features
             img_feats_t = torch.from_numpy(image_feats).to(self.device)
             text_feats_t = torch.from_numpy(self.class_feats).to(self.device)
             
             # 2. Normalize (Critical for Cosine Similarity)
             img_feats_t = F.normalize(img_feats_t, dim=-1)
             text_feats_t = F.normalize(text_feats_t, dim=-1)
             
             # 3. Calculate "Sharp" Probabilities
             sim_matrix = (100.0 * img_feats_t @ text_feats_t.T).softmax(dim=-1)
             
             # 4. Extract Best Score and Class ID
             best_vals, best_ids = sim_matrix.max(dim=1)
             
             # 5. OVERWRITE DATA
             class_id_np = best_ids.cpu().numpy()
             
             # CRITICAL CHANGE: Replace SAM's "mask quality" score with CLIP's "semantic probability"
             confidence_np = best_vals.cpu().numpy() 
             
             # 6. AGGRESSIVE OFFLINE FILTERING
             min_conf = getattr(self.cfg, 'clip_confidence_threshold', 0.40)
             
             valid_indices = confidence_np > min_conf
             
             if np.sum(valid_indices) < len(confidence_np):
                 confidence_np = confidence_np[valid_indices]
                 class_id_np = class_id_np[valid_indices]
                 xyxy_np = xyxy_np[valid_indices]
                 masks_np = masks_np[valid_indices]
                 image_feats = image_feats[valid_indices]
                 
                 n = len(confidence_np)
                 logger.info(f"[Map] 🧹 Filtered {np.sum(~valid_indices)} low-conf objects") 

        self.process_masks(masks_np)

        # --- CREATE OBSERVATIONS ---
        count_added = 0
        bg_list_lower = [x.lower() for x in self.cfg.yolo.bg_classes]

        for i in range(n):
            if self.masked_points[i] is None: continue 
            
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(self.masked_points[i])
            pcd.colors = o3d.utility.Vector3dVector(self.masked_colors[i])
            pcd.transform(self.curr_data.pose) 
            bbox = safe_create_bbox(pcd)
            
            class_name = self.obj_classes.get_classes_arr()[class_id_np[i]]
            
            if class_name.lower() in bg_list_lower: continue

            obs = LocalObservation()
            obs.idx = self.curr_data.idx
            obs.class_id = class_id_np[i]
            obs.mask = masks_np[i]
            obs.xyxy = xyxy_np[i]
            obs.conf = confidence_np[i]
            obs.clip_ft = image_feats[i]
            obs.pcd = pcd
            obs.bbox = bbox
            obs.distance = np.linalg.norm(bbox.get_center() - self.curr_data.pose[:3, 3])
            obs.is_low_mobility = True 
            
            self.curr_observations.append(obs)
            count_added += 1

        if self.curr_data.idx % 1 == 0:
            logger.info(f"✅ Added {count_added} valid observations.")

    except Exception as e:
        logger.error(f"Crash in process_detections: {e}")
        import traceback
        traceback.print_exc()

def patched_calculate_observations(self): pass

def patched_voxel_downsample_2d(self, pcd, voxel_size):
    try:
        points = np.asarray(pcd.points)
        colors = np.asarray(pcd.colors)
        if len(points) == 0: return o3d.geometry.PointCloud()
        if len(colors) != len(points): colors = np.ones((len(points), 3))
        points_2d = points.copy(); points_2d[:, 2] = 0.0 
        temp_pcd = o3d.geometry.PointCloud()
        temp_pcd.points = o3d.utility.Vector3dVector(points_2d)
        temp_pcd.colors = o3d.utility.Vector3dVector(colors)
        down_pcd = temp_pcd.voxel_down_sample(voxel_size=voxel_size)
        if not down_pcd.has_points(): return temp_pcd
        return down_pcd
    except: return pcd

def patched_compute_clip_features_batched(self, image, detections, *args, **kwargs):
    boxes = None
    if hasattr(detections, 'xyxy'): boxes = detections.xyxy
    else: boxes = detections
    if boxes is None or len(boxes) == 0: return None, None, None

    try:
        import torch.nn.functional as F
        
        crops = []; image_crops = []; h, w = image.shape[:2]
        padding = 30 # Context Padding
        
        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = map(int, box)
            x1 = max(0, x1 - padding); y1 = max(0, y1 - padding)
            x2 = min(w, x2 + padding); y2 = min(h, y2 + padding)
            if x2 <= x1 or y2 <= y1: 
                crop = np.zeros((224, 224, 3), dtype=np.uint8)
            else: 
                crop = image[y1:y2, x1:x2]
            
            pil_crop = Image.fromarray(crop)
            image_crops.append(pil_crop)

            if hasattr(self, 'clip_preprocess'):
                processed_crop = self.clip_preprocess(pil_crop)
                crops.append(processed_crop)
                
        if not crops: return None, None, None
        
        # Run CLIP
        img_batch = torch.stack(crops).to(self.device)
        with torch.no_grad():
            image_features = self.clip_model.encode_image(img_batch)
            image_features /= image_features.norm(dim=-1, keepdim=True)
            text_features = np.zeros((len(boxes), 512)) 

        # --- 📸 DUAL VIEW VISUALIZATION ---
        # Save every 5th frame to keep it clean
        if self.curr_data.idx % 1 == 0 and hasattr(self, 'class_feats'):
             text_feats_t = torch.from_numpy(self.class_feats).to(self.device)
             text_feats_t = F.normalize(text_feats_t, dim=-1)
             
             # Use the same VLN-Optimized Logic for Visualization
             img_feats_t = F.normalize(image_features, dim=-1)
             sim_matrix = (100.0 * img_feats_t @ text_feats_t.T).softmax(dim=-1)
             
             class_names_list = self.obj_classes.get_classes_arr()
             min_conf = getattr(self.cfg, 'clip_confidence_threshold', 0.40)

             # Prepare canvases
             canvas_raw = image.copy()
             canvas_accepted = image.copy() 
             
             # Iterate objects to draw
             for i, box in enumerate(boxes):
                 scores = sim_matrix[i]
                 top_val, top_idx = scores.max(dim=0)
                 best_conf = top_val.item()
                 best_class = class_names_list[top_idx.item()]
                 
                 x1, y1, x2, y2 = map(int, box)

                 # --- RAW VIEW (Draw Everything - Blue) ---
                 label_raw = f"{best_conf:.2f}: {best_class}"
                 cv2.rectangle(canvas_raw, (x1, y1), (x2, y2), (255, 0, 0), 2)
                 cv2.putText(canvas_raw, label_raw, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                 
                 # --- ACCEPTED VIEW (Filter & Draw - Green) ---
                 if best_conf > min_conf:
                     label_acc = f"{best_conf:.2f}: {best_class}"
                     cv2.rectangle(canvas_accepted, (x1, y1), (x2, y2), (0, 255, 0), 2)
                     cv2.putText(canvas_accepted, label_acc, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

             # Save to Folders
             fname = f"frame_{self.curr_data.idx:04d}.jpg"
             
             # Save View 1: Raw
             path_raw = os.path.join(self.dir_raw, fname)
             cv2.imwrite(path_raw, cv2.cvtColor(canvas_raw, cv2.COLOR_RGB2BGR))
             
             # Save View 2: Accepted
             path_acc = os.path.join(self.dir_accepted, fname)
             cv2.imwrite(path_acc, cv2.cvtColor(canvas_accepted, cv2.COLOR_RGB2BGR))

        return image_crops, image_features.cpu().numpy(), text_features
    except Exception as e: 
        logger.error(f"Error in batch clip: {e}")
        return None, None, None

def safe_refine(points, colors, eps=0.1, min_points=10):
    if isinstance(points, torch.Tensor): points = points.cpu().numpy()
    if isinstance(colors, torch.Tensor): colors = colors.cpu().numpy()
    if points.shape[0] == 0: return None, None
    if points.ndim == 3: points = points.reshape(-1, 3)
    if colors.ndim == 3: colors = colors.reshape(-1, 3)
    valid = np.isfinite(points).all(axis=1)
    points = points[valid]; colors = colors[valid]
    if points.shape[0] == 0: return None, None
    points = np.ascontiguousarray(points[:, :3], dtype=np.float64)
    colors = np.ascontiguousarray(colors[:, :3], dtype=np.float64)
    try:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points); pcd.colors = o3d.utility.Vector3dVector(colors)
        if len(points) > 5000:
            pcd = pcd.voxel_down_sample(voxel_size=0.05)
            if len(pcd.points) < min_points: return None, None
        labels = np.array(pcd.cluster_dbscan(eps=eps, min_points=min_points, print_progress=False))
        if len(labels) == 0 or labels.max() < 0: return np.asarray(pcd.points), np.asarray(pcd.colors)
        counts = np.bincount(labels[labels >= 0]); mask = labels == np.argmax(counts)
        final_pcd = pcd.select_by_index(np.where(mask)[0])
        return np.asarray(final_pcd.points), np.asarray(final_pcd.colors)
    except: return points, colors

def patched_process_masks(self, masks):
    try:
        N = masks.shape[0]
        depth = torch.from_numpy(self.curr_data.depth).to(self.cfg.device).float().squeeze()
        masks_t = torch.from_numpy(masks).to(self.cfg.device).float()
        intrinsics = torch.from_numpy(self.curr_data.intrinsics).to(self.cfg.device).float()
        rgb = torch.from_numpy(self.curr_data.color).to(self.cfg.device).float() / 255.0
        pts, cols = mask_depth_to_points(depth, rgb, intrinsics, masks_t, self.cfg.device)
        eps = getattr(self.cfg, 'dbscan_eps', 0.1)
        min_pts = getattr(self.cfg, 'dbscan_min_points', 10)
        res_p, res_c = [], []
        for i in range(N):
            if pts[i] is None or pts[i].numel() == 0:
                res_p.append(None); res_c.append(None); continue
            p, c = safe_refine(pts[i], cols[i], eps, min_pts)
            res_p.append(p); res_c.append(c)
        self.masked_points = res_p; self.masked_colors = res_c
    except: self.masked_points = [None]*N; self.masked_colors = [None]*N
    
def patch_kill_thread_worker(self):
    # This replaces '_process_data_input_thread'.
    # Instead of calculating depth and voxels, we do nothing.
    return

def patch_depth_to_point_cloud(self, sample_rate=1):
    # Safety net: If something calls this, return empty.
    return o3d.geometry.PointCloud()

def apply_patches():
    print("[System] 🛠️ Applying DualMap Compatibility Patches (v42 - SAM+DualView+Labels+Clean)...", flush=True)

    if hasattr(utils.object_detector, 'Detector'):
        if not hasattr(utils.object_detector.Detector, '_original_init'):
            utils.object_detector.Detector._original_init = utils.object_detector.Detector.__init__
        utils.object_detector.Detector.__init__ = patched_detector_init
        utils.object_detector.Detector.process_detections = patched_process_detections
        utils.object_detector.Detector.calculate_observations = patched_calculate_observations
        utils.object_detector.Detector.compute_clip_features_batched = patched_compute_clip_features_batched
        utils.object_detector.Detector.process_masks = patched_process_masks

    if hasattr(utils.dataset, 'ScanNetDataset'):
        _orig_init = utils.dataset.ScanNetDataset.__init__
        def spy_init(self, config, basedir, sequence_id, **kwargs):
            _orig_init(self, config, basedir, sequence_id, **kwargs)
        utils.dataset.ScanNetDataset.__init__ = spy_init

    try:
        import ultralytics.nn.tasks
        ultralytics.nn.tasks.DetectionModel.set_classes = lambda self, x: None
    except: pass
    
    # Kill Layout Thread (The real fix for speed)
    if hasattr(utils.object_detector.Detector, '_process_data_input_thread'):
        utils.object_detector.Detector._process_data_input_thread = patch_kill_thread_worker
        utils.object_detector.Detector.depth_to_point_cloud = patch_depth_to_point_cloud
        print("   ✅ Thread Worker Killed (Layout Calculation Disabled)")
    
    # --- INJECT MAP SPY & MERGE LOGIC ---
    if hasattr(utils.local_map_manager, 'LocalMapManager'):
        # Keep update spy
        if not hasattr(utils.local_map_manager.LocalMapManager, '_original_update_local_map'):
            utils.local_map_manager.LocalMapManager._original_update_local_map = utils.local_map_manager.LocalMapManager.update_local_map
        utils.local_map_manager.LocalMapManager.update_local_map = patched_update_local_map

        # USE DETECTIVE MODE
        print("[System] 🕵️ DETECTIVE MODE: Injecting Debug Merger.")
        utils.local_map_manager.LocalMapManager.merge_local_map = debug_merge_local_map

    if hasattr(utils.tracker, 'connected_components'):
        _orig_cc = utils.tracker.connected_components
        utils.tracker.connected_components = lambda *a, **k: _orig_cc(*[x.cpu().numpy() if torch.is_tensor(x) else x for x in a], **k) if not (hasattr(a[0], 'shape') and (len(a[0].shape) != 2 or a[0].shape[0] == 0)) else (0, np.array([]))

    _orig_overlap = utils.tracker.Tracker.compute_overlap_spatial_sim
    def safe_overlap(self, *args, **kwargs):
        try: return _orig_overlap(self, *args, **kwargs)
        except RuntimeError: return torch.tensor([]).to(self.cfg.device)
    utils.tracker.Tracker.compute_overlap_spatial_sim = safe_overlap

    utils.time_utils.print_timing_results = lambda *args: None
    utils.time_utils.save_timing_results = lambda *args: None

    utils.object_detector.ReRunVisualizer = DummyVis
    utils.base_map_manager.ReRunVisualizer = DummyVis

    utils.pcd_utils.refine_points_with_clustering = safe_refine
    utils.object_detector.refine_points_with_clustering = safe_refine

    # --- INJECT MAP SPY ---
    if hasattr(utils.local_map_manager, 'LocalMapManager'):
        if not hasattr(utils.local_map_manager.LocalMapManager, '_original_update_local_map'):
            utils.local_map_manager.LocalMapManager._original_update_local_map = utils.local_map_manager.LocalMapManager.update_local_map
        utils.local_map_manager.LocalMapManager.update_local_map = patched_update_local_map

    # _orig_merge = utils.local_map_manager.LocalMapManager.merge_local_map
    # def safe_merge(self, *args, **kwargs):
    #     if not hasattr(self, 'merge_info') or self.merge_info is None: self.merge_info = []
    #     try: return _orig_merge(self, *args, **kwargs)
    #     except TypeError: pass
    # utils.local_map_manager.LocalMapManager.merge_local_map = safe_merge
    
    if hasattr(utils.object, 'LocalObject'):
        utils.object.LocalObject.voxel_downsample_2d = patched_voxel_downsample_2d
        
        # --- 🛡️ CRASH FIX: Safe Major Plane Finding ---
        if not hasattr(utils.object.LocalObject, '_original_find_major_plane_info'):
            utils.object.LocalObject._original_find_major_plane_info = utils.object.LocalObject.find_major_plane_info

        def safe_find_major_plane_info(self):
            try:
                # 1. Pre-check: Do we have points?
                if not hasattr(self, 'pcd') or self.pcd is None or not hasattr(self.pcd, 'points') or len(self.pcd.points) == 0:
                    return None
                
                # 2. Run original logic
                return self._original_find_major_plane_info()
            except ValueError:
                return None
            except Exception:
                return None
            
        utils.object.LocalObject.find_major_plane_info = safe_find_major_plane_info
        print("[System] 🛡️ Applied Crash Guard for 'find_major_plane_info'")
    
    if hasattr(utils.object, 'LocalObject'):
        utils.object.LocalObject.voxel_downsample_2d = patched_voxel_downsample_2d
    
    # --- PROBE: INSPECT OBJECT STATUS ---
    # Ensure we are looking at the right module
    if hasattr(utils.local_map_manager, 'LocalMapManager'):
        
        # 1. Save the original function so we can run it after inspecting
        # This prevents infinite recursion if you run the script multiple times
        if not hasattr(utils.local_map_manager.LocalMapManager, '_real_end_process'):
            utils.local_map_manager.LocalMapManager._real_end_process = utils.local_map_manager.LocalMapManager.end_process

        # 2. Define the Probe Function
        def probe_end_process(self):
            print(f"\n[PROBE] 🕵️ STOP! Inspecting {len(self.local_map)} Local Objects before flush...", flush=True)
            
            status_counts = {}
            
            # Iterate through objects to check their internal state
            for obj in self.local_map:
                # Force the update exactly like the real code does
                obj.update_status()
                
                # Get the status name (e.g., UPDATING, WAITING, ELIMINATION)
                s_name = str(obj.status) 
                
                # Count them
                status_counts[s_name] = status_counts.get(s_name, 0) + 1
                
                # Print details for the first few objects to spot check
                if status_counts[s_name] <= 5:
                    print(f"   -> Object {obj.uid} | Status: {s_name} | Stable: {obj.is_stable}")

            print("\n[PROBE] 📊 FINAL STATUS COUNT:")
            for k, v in status_counts.items():
                print(f"   -> {k}: {v}")
            
            print("-" * 30)
            
            # CHECK THE THEORY
            # We are looking for "LM_ELIMINATION". If it's missing, the objects are stuck.
            if "LocalObjStatus.LM_ELIMINATION" not in str(status_counts):
                print("[PROBE] 🚨 PROOF FOUND: No objects are in 'LM_ELIMINATION'.")
                print("[PROBE]    The 'status_actions' function IGNORES everything else.")
                print("[PROBE]    Therefore, NOTHING will move to Global Map.")
            else:
                print("[PROBE] ❓ Theory Disproven: Objects ARE in elimination mode.")
            
            print("-" * 30, flush=True)

            # 3. Run the original code (which will likely fail to promote them, but we let it run)
            self._real_end_process()

        # 4. Inject the Probe
        utils.local_map_manager.LocalMapManager.end_process = probe_end_process
        print("[System] 🕵️ Probe Injected into LocalMapManager.end_process")
    
    # --- LIVE SPY: Monitor Object Status Mid-Run ---
    if hasattr(utils.local_map_manager, 'LocalMapManager'):
        
        # Save original update function
        if not hasattr(utils.local_map_manager.LocalMapManager, '_real_update_local_map'):
            utils.local_map_manager.LocalMapManager._real_update_local_map = utils.local_map_manager.LocalMapManager.update_local_map

        def spy_update_local_map(self, curr_obs):
            # 1. Run the real logic first
            self._real_update_local_map(curr_obs)
            
            # 2. SPY: Check status every 10 frames
            if self.curr_idx % 1 == 0:
                print(f"\n[Live Spy] 🕵️ Frame {self.curr_idx} Report:", flush=True)
                counts = {}
                active_objects = []
                
                for obj in self.local_map:
                    s = str(obj.status)
                    counts[s] = counts.get(s, 0) + 1
                    
                    # Track objects that look "ready" but are stuck
                    if obj.is_stable and s == "LocalObjStatus.UPDATING":
                        active_objects.append(obj.uid)

                # Print summary
                for status, count in counts.items():
                    print(f"   -> {status}: {count}")
                
                if counts.get("LocalObjStatus.LM_ELIMINATION", 0) == 0:
                    print(f"   ⚠️  Warning: 0 objects in ELIMINATION queue. (Stuck: {len(active_objects)})")
                else:
                    print(f"   ✅ Success: {counts['LocalObjStatus.LM_ELIMINATION']} objects ready for Global Map.")
                
                print("-" * 30, flush=True)

        # Inject the spy
        utils.local_map_manager.LocalMapManager.update_local_map = spy_update_local_map
        print("[System] 🕵️ Live Spy Injected into Update Loop")
        
        if hasattr(utils.tracker, 'Tracker'):
        
            # Save original method
            if not hasattr(utils.tracker.Tracker, '_real_update_global'):
                utils.tracker.Tracker._real_update_global = utils.tracker.Tracker.update_global_obs_with_sim_mat

            def spy_update_global_obs(self, sim_mat):
                # 1. Print the Configured Threshold (Verify it's actually 1.1)
                thresh = self.cfg.object_tracking.max_similarity
                print(f"\n[Spy Global] 🕵️ MATCHING START | Incoming: {len(self.curr_frame)} | Existing Map: {len(self.ref_map)}")
                print(f"[Spy Global] ⚙️ Threshold from Config: {thresh} (Target: > {thresh} to match)")
                
                # 2. Inspect the Scores
                if len(self.curr_frame) > 0 and sim_mat.numel() > 0:
                    # Get max score for each incoming object
                    max_vals, max_idxs = sim_mat.max(dim=1)
                    
                    for i, score in enumerate(max_vals):
                        s_val = score.item()
                        is_match = s_val > thresh
                        
                        status = "❌ NEW OBJECT"
                        if is_match:
                            status = f"✅ MATCHED (Merged into Map ID {max_idxs[i].item()})"
                            
                        print(f"   -> Object {i}: Score {s_val:.4f} vs {thresh} => {status}")
                else:
                    print("[Spy Global] ⚠️ Sim Matrix Empty (First object or error)")

                # 3. Run original logic
                self._real_update_global(sim_mat)

            # Inject
            utils.tracker.Tracker.update_global_obs_with_sim_mat = spy_update_global_obs
            print("[System] 🕵️ Global Tracker Spy Injected.")
            
        if hasattr(utils.tracker, 'Tracker'):
        
            # 1. Define a Similarity Function that ALWAYS returns -1.0
            # This guarantees that max_sim_value will never be > threshold
            def force_negative_similarity(self, *args, **kwargs):
                import torch
                # We need to return a matrix of size (M, N)
                len_map = len(self.ref_map)
                len_curr = len(self.curr_frame)
                
                if len_map == 0 or len_curr == 0:
                    return torch.zeros((len_curr, 0)) # Return empty if no map
                
                # Return -1.0 for everything. 
                # Tracker logic: if score > threshold (0.6), merge.
                # Since -1.0 is never > 0.6, it will NEVER merge.
                return torch.full((len_curr, len_map), -1.0)

            # 2. Override BOTH Spatial and Visual similarity to be safe
            # The tracker sums them: sim = spatial + visual. 
            # If we kill both, the sum is negative.
            utils.tracker.Tracker.compute_global_spatial_sim = force_negative_similarity
            utils.tracker.Tracker.compute_visual_sim = force_negative_similarity
            
            print("[System] 🔨 BRUTE FORCE: Global Merging DISABLED. All objects will be saved.")
            
        # if hasattr(utils.tracker, 'Tracker'):
        
        #     # Save original method to avoid recursion if applied twice
        #     if not hasattr(utils.tracker.Tracker, '_original_compute_global_spatial_sim'):
        #         utils.tracker.Tracker._original_compute_global_spatial_sim = utils.tracker.Tracker.compute_global_spatial_sim

        #     def smart_class_aware_similarity(self, *args, **kwargs):
        #         import torch
                
        #         # 1. Run the original Spatial Overlap logic (The "Box-in-Box" check)
        #         # This returns the Intersection Ratio (0.0 to 1.0)
        #         spatial_sim = self._original_compute_global_spatial_sim()
                
        #         # If matrices are empty, just return
        #         if spatial_sim.numel() == 0:
        #             return spatial_sim

        #         # 2. Build a "Same Class" Mask
        #         # We want a matrix where 1 = Same Class, 0 = Different Class
        #         # This prevents a "Chair" from merging into a "Wall" just because they overlap.
                
        #         # Extract classes
        #         map_classes = torch.tensor([obj.class_id for obj in self.ref_map], device=self.cfg.device)
        #         curr_classes = torch.tensor([obj.class_id for obj in self.curr_frame], device=self.cfg.device)
                
        #         # Create comparison matrix (M, N) using Broadcasting
        #         class_match_mask = (map_classes.unsqueeze(1) == curr_classes.unsqueeze(0)).float()
                
        #         # Move mask to CPU to match spatial_sim device
        #         class_match_mask = class_match_mask.cpu()
                
        #         # 3. Apply the Mask
        #         # If classes don't match, score becomes 0.0 (No Merge)
        #         # If classes match, score remains the Spatial Overlap Score (Merge if overlapping)
        #         final_sim = spatial_sim * class_match_mask
                
        #         return final_sim

        #     # Inject the Smart Logic
        #     utils.tracker.Tracker.compute_global_spatial_sim = smart_class_aware_similarity
        #     print("[System] 🧠 SMART MERGE: Enabled Class-Aware Global Tracking.")

    print("[System] ✅ Patches Applied (v42 - Final Golden Fix).", flush=True)