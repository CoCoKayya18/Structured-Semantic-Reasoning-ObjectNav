import numpy as np
import math
import os

class ObjectTrack:
    def __init__(self, bbox, timestamp, initial_score=0.3):
        # Format assumed: [ymin, xmin, ymax, xmax] (Your Custom Format)
        self.bbox = bbox          
        self.ema_bbox = list(bbox) 
        
        # Stats
        self.hits = 1       
        self.misses = 0     
        self.score = initial_score
        self.first_seen = timestamp
        self.last_seen = timestamp
        self.confirmed = False
        
        # Spatial Cache
        self.center = self._get_center(bbox)
        self.area = self._get_area(bbox)
        
    def _get_center(self, box):
        # INPUT FORMAT: [ymin, xmin, ymax, xmax]
        # We need (Center_X, Center_Y)
        
        # Center X = (xmin + xmax) / 2  -> Indices [1] and [3]
        cx = (box[1] + box[3]) / 2.0
        
        # Center Y = (ymin + ymax) / 2  -> Indices [0] and [2]
        cy = (box[0] + box[2]) / 2.0
        
        return (cx, cy)

    def _get_area(self, box):
        # INPUT FORMAT: [ymin, xmin, ymax, xmax]
        # Height = ymax - ymin (Indices 2 - 0)
        height = max(0, box[2] - box[0])
        
        # Width = xmax - xmin (Indices 3 - 1)
        width = max(0, box[3] - box[1])
        
        return height * width

    def get_side(self, img_width):
        """Returns relative position string."""
        # We use the Center X calculated by our updated logic
        # self.center is already (cx, cy)
        
        # NOTE: self.center is based on the LAST frame. 
        # For navigation, we usually use ema_bbox.
        # Let's recalculate center from ema_bbox to be safe and consistent.
        
        # Recalculate using indices [1] and [3] (X coords)
        cx = (self.ema_bbox[1] + self.ema_bbox[3]) / 2.0
        
        ratio = cx / img_width
        if ratio < 0.30: return "left"
        if ratio > 0.70: return "right"
        return "center"

    def update(self, new_bbox, model_conf_str, timestamp, image_diag):
        """Updates the track with a matched detection."""
        self.hits += 1
        self.misses = 0
        self.last_seen = timestamp
        
        # 1. Calculate Jitter (Stability Check)
        new_center = self._get_center(new_bbox)
        new_area = self._get_area(new_bbox)
        
        # Distance moved normalized by image diagonal
        dist = math.hypot(new_center[0] - self.center[0], new_center[1] - self.center[1])
        shift_score = dist / (image_diag + 1e-5) 
        
        # Area change ratio (0.0 to 1.0, where 1.0 is identical area)
        area_ratio = min(self.area, new_area) / max(self.area, new_area, 1e-5)
        area_diff = 1.0 - area_ratio 
        
        # Jitter penalty: penalize if it jumped > 5% of screen or size changed drastically
        jitter_penalty = 0.0
        if shift_score > 0.05: jitter_penalty += 0.15
        if area_diff > 0.25: jitter_penalty += 0.15
        
        # 2. Score Update
        base_gain = 0.15
        conf_map = {"low": 0.0, "medium": 0.05, "high": 0.15}
        model_gain = conf_map.get(model_conf_str.lower(), 0.0)
        
        self.score += base_gain + model_gain - jitter_penalty
        self.score = max(0.0, min(1.0, self.score)) # Clamp [0, 1]
        
        # 3. EMA Smoothing (Alpha 0.4 means 40% new, 60% old)
        alpha = 0.4
        # alpha = 1.0
        
        # if shift_score > 0.10:
        #     alpha = 1.0 
        # else:
        #     alpha = 0.4
        
        self.bbox = new_bbox 
        self.ema_bbox = [
            alpha * new + (1 - alpha) * old 
            for new, old in zip(new_bbox, self.ema_bbox)
        ]
        
        self.center = new_center
        self.area = new_area
        
        # 4. Confirmation Rule: Score high enough AND seen at least 3 times
        if self.score >= 0.70 and self.hits >= 3:
            self.confirmed = True

    def decay(self):
        """Called when track is NOT matched in a frame."""
        self.misses += 1
        penalty = 0.1 * self.misses # Penalty grows if missing continues
        self.score -= penalty
        self.score = max(0.0, self.score)

class PerceptionTracker:
    def __init__(self, iou_threshold=0.25):
        print("👀 Initializing Perception Tracker...")
        self.tracks = []
        self.iou_threshold = iou_threshold
        self.step_count = 0
        
        self.locked_target = None

    def compute_iou(self, boxA, boxB):
        # Format: [xmin, ymin, xmax, ymax]
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])

        interArea = max(0, xB - xA) * max(0, yB - yA)
        
        boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
        boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
        
        iou = interArea / float(boxAArea + boxBArea - interArea + 1e-5)
        return iou

    def update(self, detections, img_size):
        """
        detections: List of dicts [{'bbox': [x,y,x,y], 'confidence': 'high'}]
        img_size: (height, width)
        """
        self.step_count += 1
        h, w = img_size
        diag = math.hypot(h, w)

        # Handle simplified input (single dict or None)
        if isinstance(detections, dict):
            detections = [detections] if detections.get('bbox') else []
        elif detections is None:
            detections = []

        used_tracks = set()
        
        # 1. Match Detections to Tracks
        for det in detections:
            bbox = det['bbox']
            if not bbox: continue
            
            best_iou = 0
            best_track_idx = -1
            
            for i, track in enumerate(self.tracks):
                iou = self.compute_iou(bbox, track.ema_bbox)
                if iou > best_iou:
                    best_iou = iou
                    best_track_idx = i
            
            # Match found?
            if best_iou > self.iou_threshold:
                self.tracks[best_track_idx].update(
                    bbox, det.get('confidence', 'low'), self.step_count, diag
                )
                used_tracks.add(best_track_idx)
            else:
                # Create New Track
                new_track = ObjectTrack(bbox, self.step_count)
                # Boost initial score slightly if model is very confident
                if det.get('confidence') == 'high': new_track.score = 0.4
                self.tracks.append(new_track)
                used_tracks.add(len(self.tracks) - 1)

        # 2. Decay Unmatched
        for i, track in enumerate(self.tracks):
            if i not in used_tracks:
                track.decay()

        # 3. Cleanup Dead Tracks
        # Keep if score > 0 OR it was seen very recently (grace period of 1 frame)
        self.tracks = [t for t in self.tracks if t.score > 0.05 or (self.step_count - t.last_seen <= 30)]

    def get_best_target(self):
        """Returns the single best target for navigation."""
        if not self.tracks: return None
        
        # Priority: Confirmed > Score
        candidates = sorted(self.tracks, key=lambda t: (t.confirmed, t.score), reverse=True)
        best = candidates[0]
        
        # Only return if it's decent
        if best.score < 0.2: return None

        status_label = "low"
        if best.score >= 0.8: status_label = "high"
        elif best.score >= 0.5: status_label = "medium"
        
        return {
            "bbox": [int(x) for x in best.ema_bbox],
            "score": round(best.score, 2),
            "status": status_label,
            "confirmed": best.confirmed,
            "side": best.get_side(img_width=640),
            "id": id(best) % 1000 # Short ID for debugging
        }
        
    # def get_3d_coordinates(self, target, depth_img_path, current_pose, fov_deg=90.0):
    #     """
    #     Calculates the global (X, Y, Z) coordinate of a target center.
    #     """
        
    #     bbox = target["bbox"]
        
    #     if not bbox or not os.path.exists(depth_img_path):
    #         return None

    #     try:
    #         # 1. Load Depth
    #         depth_img = np.load(depth_img_path)
    #         h, w = depth_img.shape[:2]
            
    #         # 2. Get Center Pixel of the Bounding Box
    #         cx_pixel = (bbox[1] + bbox[3]) / 2.0
            
    #         ymin, xmin, ymax, xmax = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
            
    #         # Clamp to image size
    #         ymin, xmin = max(0, ymin), max(0, xmin)
    #         ymax, xmax = min(h, ymax), min(w, xmax)
            
    #         # Extract the raw depth block
    #         depth_roi = depth_img[ymin:ymax, xmin:xmax]
            
    #         # Filter bad values (0.0 is nodata, >5.0 is too far)
    #         valid_pixels = depth_roi[(depth_roi > 0.1) & (depth_roi < 5.0)]
            
    #         if len(valid_pixels) == 0: 
    #             return None
            
    #         # if len(valid) == 0: return None
    #         dist = np.median(valid_pixels) # Distance from camera to object
            
    #         # 4. Calculate Angle Offset
    #         x_norm = (cx_pixel - (w / 2.0)) / (w / 2.0)
            
    #         # Angle of object relative to camera center
    #         rel_angle_deg = x_norm * (fov_deg / 2.0)
            
    #         # 5. Calculate Global Position
    #         robot_h = current_pose['heading']
    #         obj_global_h_deg = robot_h - rel_angle_deg 
    #         obj_global_h_rad = math.radians(obj_global_h_deg)
            
    #         # Habitat Coordinate Projection:            
    #         obj_x = current_pose['x'] + (dist * -math.sin(obj_global_h_rad))
    #         obj_z = current_pose['z'] + (dist * -math.cos(obj_global_h_rad))
            
    #         # Y is height (keep floor height approx)
    #         obj_y = current_pose['y']
            
    #         return [obj_x, obj_y, obj_z]

    #     except Exception as e:
    #         print(f"⚠️ Projection failed: {e}")
    #         return None
    
    def get_3d_coordinates(self, target, depth_img_path, current_pose, fov_deg=90.0):
        """
        Calculates the global (X, Y, Z) coordinate of a target center.
        Robust to background noise ("Depth Bleeding").
        """
        
        bbox = target["bbox"]
        
        if not bbox or not os.path.exists(depth_img_path):
            return None

        try:
            # 1. Load Depth
            depth_img = np.load(depth_img_path)
            h, w = depth_img.shape[:2]
            
            # 2. Get Center Pixel of the Bounding Box
            cx_pixel = (bbox[1] + bbox[3]) / 2.0
            
            ymin, xmin, ymax, xmax = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
            
            # Clamp to image size
            ymin, xmin = max(0, ymin), max(0, xmin)
            ymax, xmax = min(h, ymax), min(w, xmax)

            # --- CHANGE 1: SHRINK ROI (Center Focus) ---
            box_h = ymax - ymin
            box_w = xmax - xmin
            
            crop_ymin = int(ymin + box_h * 0.25)
            crop_ymax = int(ymax - box_h * 0.25)
            crop_xmin = int(xmin + box_w * 0.25)
            crop_xmax = int(xmax - box_w * 0.25)
            
            if crop_ymax > crop_ymin and crop_xmax > crop_xmin:
                depth_roi = depth_img[crop_ymin:crop_ymax, crop_xmin:crop_xmax]
            else:
                depth_roi = depth_img[ymin:ymax, xmin:xmax]
            
            # Filter bad values
            valid_pixels = depth_roi[(depth_roi > 0.1) & (depth_roi < 5.0)]
            
            # --- DEBUG: DEPTH STATS ---
            # Check what the raw data actually looks like before we crush it
            if len(valid_pixels) > 0:
                d_min = np.min(valid_pixels)
                d_max = np.max(valid_pixels)
                d_med = np.median(valid_pixels)
                d_20 = np.percentile(valid_pixels, 20)
                d_40 = np.percentile(valid_pixels, 40)
                
                print(f"   📊 Depth Stats ({len(valid_pixels)} px): Min={d_min:.2f} | 20%={d_20:.2f} | 40%={d_40:.2f} | Med={d_med:.2f} | Max={d_max:.2f}")
            else:
                print("   ⚠️ Depth Stats: 0 valid pixels found in ROI.")
                return None
            
            # --- CHANGE 2: USE PERCENTILE (Foreground Lock) ---
            dist = np.percentile(valid_pixels, 40) 
            
            # 4. Calculate Angle Offset
            x_norm = (cx_pixel - (w / 2.0)) / (w / 2.0)
            rel_angle_deg = x_norm * (fov_deg / 2.0)
            
            # 5. Calculate Global Position
            robot_h = current_pose['heading']
            obj_global_h_deg = robot_h - rel_angle_deg 
            obj_global_h_rad = math.radians(obj_global_h_deg)
            
            obj_x = current_pose['x'] + (dist * -math.sin(obj_global_h_rad))
            obj_z = current_pose['z'] + (dist * -math.cos(obj_global_h_rad))
            obj_y = current_pose['y']
            
            return [obj_x, obj_y, obj_z]

        except Exception as e:
            print(f"⚠️ Projection failed: {e}")
            return None
    
    def lock_vision_target(self, target):
        """Locks onto a specific vision target."""
        self.locked_target = target
    
    def unlock_vision_target(self):
        """Unlocks the currently locked vision target."""
        self.locked_target = None
        
    def get_locked_target(self):
        return self.locked_target
    
    def get_tracks(self):
        """Return track list"""
        return self.tracks