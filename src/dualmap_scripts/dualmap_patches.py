import sys
import numpy as np
import torch
import open3d as o3d
import types 
import logging
import cv2
import supervision as sv
import os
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
        # 1. Run Original Logic
        if hasattr(utils.local_map_manager.LocalMapManager, '_original_update_local_map'):
            utils.local_map_manager.LocalMapManager._original_update_local_map(self, curr_obs)
        
        # 2. Spy on the results
        n_local = len(self.local_map) if hasattr(self, 'local_map') else 0
        n_buffer = len(self.global_observations) if hasattr(self, 'global_observations') else 0
        n_global = len(self.global_map) if hasattr(self, 'global_map') else 0
        
        print(f"[Map Spy]    Local: {n_local} | Buffer (Ready): {n_buffer} | Global Map: {n_global}", flush=True)
        
    except Exception as e:
        logger.error(f"[Map Spy] 💥 CRASHED inside Update Loop: {e}")
        raise e

# --- PATCH FUNCTIONS ---

def patched_detector_init(self, cfg):
    self.cfg = cfg
    self.device = cfg.device
    self.data_thread = None 
    self.classes = None
    self.curr_observations = [] 
    self.curr_results = {}
    
    try:
        if hasattr(utils.object_detector.Detector, '_original_init'):
            utils.object_detector.Detector._original_init(self, cfg)
    except Exception as e:
        logger.warning(f"Original Init Partial Fail: {e}")

    if cfg.use_fastsam:
        if not hasattr(self, 'fastsam') or self.fastsam is None:
            try:
                from ultralytics import FastSAM
                path = getattr(cfg, 'fastsam', {}).get('model_path', 'models/FastSAM-x.pt')
                if hasattr(cfg, 'sam') and hasattr(cfg.sam, 'model_path'): path = cfg.sam.model_path
                print(f"[System]       -> Manually loading FastSAM from {path}")
                self.fastsam = FastSAM(path)
            except Exception as e:
                logger.error(f"FastSAM Load Failed: {e}")

    if not hasattr(self, 'sam') or self.sam is None:
        class DummySAM:
            def predict(self, *args, **kwargs): return []
        self.sam = DummySAM()

def patched_process_detections(self):
    color = self.curr_data.color
    self.curr_observations = [] 
    self.curr_results = {}

    if not self.cfg.use_fastsam or not hasattr(self, 'fastsam'):
        return

    try:
        conf = getattr(self.cfg, 'conf_threshold', 0.15)
        results = self.fastsam(
            color, device=self.device, retina_masks=True, imgsz=640,
            conf=conf, iou=0.9, verbose=False
        )
        
        if len(results) == 0 or results[0].masks is None:
            return
            
        n = len(results[0].masks)
        
        res = results[0]
        confidence_np = res.boxes.conf.cpu().numpy()
        xyxy_np = res.boxes.xyxy.cpu().numpy()
        masks_np = res.masks.data.cpu().numpy().astype(bool)
        
        unknown_id = len(self.obj_classes.get_classes_arr()) - 1
        class_id_np = np.full_like(res.boxes.cls.cpu().numpy().astype(int), unknown_id)

        detections = sv.Detections(
            xyxy=xyxy_np,
            confidence=confidence_np,
            class_id=class_id_np,
            mask=masks_np
        )
        
        image_crops, image_feats, text_feats = self.compute_clip_features_batched(
            color, detections, 
            self.clip_model, self.clip_tokenizer, self.clip_preprocess,
            self.device, self.obj_classes.get_classes_arr()
        )
        
        if image_feats is None:
            return

        if hasattr(self, 'class_feats') and self.class_feats is not None:
             import torch.nn.functional as F
             img_feats_t = torch.from_numpy(image_feats).to(self.device)
             text_feats_t = torch.from_numpy(self.class_feats).to(self.device)
             img_feats_t = F.normalize(img_feats_t, dim=-1)
             text_feats_t = F.normalize(text_feats_t, dim=-1)
             sim_matrix = img_feats_t @ text_feats_t.T
             best_vals, best_ids = sim_matrix.max(dim=1)
             class_id_np = best_ids.cpu().numpy() 
             
             # Log first object only to save space
             if self.curr_data.idx % 20 == 0 and len(class_id_np) > 0:
                 idx = class_id_np[0].item()
                 name = self.obj_classes.get_classes_arr()[idx]
                 score = best_vals[0].item()
                 # logger.info(f"👁️ CLIP Sample: '{name}' ({score:.2f})")

        self.process_masks(masks_np)

        count_added = 0
        for i in range(n):
            if self.masked_points[i] is None: continue 
            
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(self.masked_points[i])
            pcd.colors = o3d.utility.Vector3dVector(self.masked_colors[i])
            pcd.transform(self.curr_data.pose) 
            
            bbox = safe_create_bbox(pcd)
            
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
            
            class_name = self.obj_classes.get_classes_arr()[obs.class_id]
            if class_name in self.cfg.yolo.bg_classes:
                 continue

            obs.is_low_mobility = True 
            self.curr_observations.append(obs)
            count_added += 1

        if self.curr_data.idx % 20 == 0:
            logger.info(f"✅ Added {count_added} valid observations.")

    except Exception as e:
        logger.error(f"Crash in process_detections: {e}")

def patched_calculate_observations(self):
    pass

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
        for box in boxes:
            x1, y1, x2, y2 = map(int, box)
            x1 = max(0, x1); y1 = max(0, y1); x2 = min(w, x2); y2 = min(h, y2)
            if x2 <= x1 or y2 <= y1: crop = np.zeros((224, 224, 3), dtype=np.uint8)
            else: crop = image[y1:y2, x1:x2]
            pil_crop = Image.fromarray(crop); image_crops.append(pil_crop)
            if hasattr(self, 'clip_preprocess'):
                processed_crop = self.clip_preprocess(pil_crop)
                crops.append(processed_crop)
        if not crops: return None, None, None
        img_batch = torch.stack(crops).to(self.device)
        with torch.no_grad():
            image_features = self.clip_model.encode_image(img_batch)
            image_features /= image_features.norm(dim=-1, keepdim=True)
            text_features = np.zeros((len(boxes), 512)) 
        return image_crops, image_features.cpu().numpy(), text_features
    except: return None, None, None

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
        # Use config if available, else defaults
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

def apply_patches():
    print("[System] 🛠️ Applying DualMap Compatibility Patches (v34 - Turbo)...", flush=True)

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
            # kwargs['relative_pose'] = False
            _orig_init(self, config, basedir, sequence_id, **kwargs)
        utils.dataset.ScanNetDataset.__init__ = spy_init

    try:
        import ultralytics.nn.tasks
        ultralytics.nn.tasks.DetectionModel.set_classes = lambda self, x: None
    except: pass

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

    _orig_merge = utils.local_map_manager.LocalMapManager.merge_local_map
    def safe_merge(self, *args, **kwargs):
        if not hasattr(self, 'merge_info') or self.merge_info is None: self.merge_info = []
        try: return _orig_merge(self, *args, **kwargs)
        except TypeError: pass
    utils.local_map_manager.LocalMapManager.merge_local_map = safe_merge
    
    if hasattr(utils.object, 'LocalObject'):
        utils.object.LocalObject.voxel_downsample_2d = patched_voxel_downsample_2d

    print("[System] ✅ Patches Applied (v34 - Turbo).", flush=True)