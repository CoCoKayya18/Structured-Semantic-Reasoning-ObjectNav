import cv2
import os
import json
import torch
from ultralytics import YOLO, SAM

# --- CONFIG ---
DEVICE = "cuda"
OUTPUT_DIR = "./debug_output/method_2_ultralytics_combined"
IMAGE_DIR = "/home/cocokayya18/pointcloud_visu/00831-yr17PDCnDDW/visuals"

# Use your local model paths
YOLO_PATH = "models/yolov8s.pt"
SAM_PATH = "models/sam_b.pt"
MAX_IMAGES = 50

# --- SETUP ---
print(f"🚀 Loading Ultralytics models...")
yolo = YOLO(YOLO_PATH)
sam = SAM(SAM_PATH)

def process_frame(img_path, frame_id):
    # Load image for saving crops later
    image_bgr = cv2.imread(img_path)
    if image_bgr is None: return
    
    # 1. Run YOLO
    # returns a list of Results objects
    yolo_results = yolo(img_path, device=DEVICE, verbose=False)[0]
    
    boxes = yolo_results.boxes.xyxy # Keep as tensor for SAM
    classes = yolo_results.boxes.cls.cpu().numpy()
    confidences = yolo_results.boxes.conf.cpu().numpy()
    
    if len(boxes) == 0:
        print("  -> YOLO found nothing.")
        return

    # 2. Run SAM (Prompted by YOLO Boxes)
    # Ultralytics SAM can take 'bboxes' directly as an argument!
    sam_results = sam(img_path, bboxes=boxes, device=DEVICE, verbose=False)[0]
    
    # 3. Save Output
    frame_dir = os.path.join(OUTPUT_DIR, f"frame_{frame_id:04d}")
    os.makedirs(frame_dir, exist_ok=True)
    cv2.imwrite(os.path.join(frame_dir, "original.jpg"), image_bgr)
    
    debug_data = []
    print(f"  -> YOLO found {len(boxes)} objects. Segmented with SAM.")

    # Iterate through results
    # Note: sam_results.masks might be None if segmentation failed
    if sam_results.masks is not None:
        masks_data = sam_results.masks.data.cpu().numpy()
        boxes_cpu = boxes.cpu().numpy()
        
        for i, (mask, box) in enumerate(zip(masks_data, boxes_cpu)):
            label_name = yolo.names[int(classes[i])]
            conf = confidences[i]
            
            # Save Crop
            x1, y1, x2, y2 = map(int, box)
            crop = image_bgr[y1:y2, x1:x2]
            
            if crop.size > 0:
                cv2.imwrite(os.path.join(frame_dir, f"obj_{i:02d}_{label_name}.jpg"), crop)

            debug_data.append({
                "id": i,
                "label": label_name,
                "confidence": float(conf),
                "bbox": [float(x) for x in box]
            })

    with open(os.path.join(frame_dir, "data.json"), "w") as f:
        json.dump(debug_data, f, indent=2)

import glob
images = sorted(glob.glob(os.path.join(IMAGE_DIR, "*.jpg")))[:MAX_IMAGES]

for i, img_path in enumerate(images):
    print(f"Processing {i+1}/{len(images)}: {os.path.basename(img_path)}")
    process_frame(img_path, i)