import cv2
import torch
import numpy as np
import open_clip
from PIL import Image
import os
import json
import shutil
import sys
import yaml
from ultralytics import SAM

# --- 1. LOAD CONFIGURATION ---
CONFIG_PATH = "src/sam_clip_debugging/debug_config.yaml"

if not os.path.exists(CONFIG_PATH):
    print(f"❌ Error: Config file not found at {CONFIG_PATH}")
    sys.exit(1)

with open(CONFIG_PATH, 'r') as f:
    cfg = yaml.safe_load(f)

PATHS = cfg['paths']
PARAMS = cfg['params']
DEVICE = PARAMS['device']

# Convert ignore list to a set for fast lookup
IGNORE_CLASSES = set(PARAMS.get('ignore_classes', []))
print(f"🚫 Ignoring classes: {IGNORE_CLASSES}")

# --- 2. CLEANUP & SETUP DIRS ---
OUTPUT_DIR = PATHS['output_dir']

# View 1: RAW (Everything)
DIR_RAW = os.path.join(OUTPUT_DIR, "_VIEW_1_RAW_DEBUG")
# View 2: ACCEPTED (Filtered)
DIR_ACCEPTED = os.path.join(OUTPUT_DIR, "_VIEW_2_ACCEPTED_ONLY")

if os.path.exists(OUTPUT_DIR):
    print(f"🧹 Cleaning old debug directory: {OUTPUT_DIR}")
    shutil.rmtree(OUTPUT_DIR)

os.makedirs(OUTPUT_DIR)
os.makedirs(DIR_RAW)
os.makedirs(DIR_ACCEPTED)

# --- 3. LOAD CLASSES ---
CLASSES_FILE = PATHS['classes_file']
if not os.path.exists(CLASSES_FILE):
    print(f"⚠️ Warning: Class file not found at {CLASSES_FILE}. Using dummy classes.")
    TEXT_CLASSES = ["object", "door", "chair", "table", "wall", "floor", "window"]
else:
    with open(CLASSES_FILE, "r") as f:
        TEXT_CLASSES = [line.strip() for line in f.readlines() if line.strip()]
    if "unknown" not in TEXT_CLASSES:
        TEXT_CLASSES.append("unknown")
    print(f"📋 Loaded {len(TEXT_CLASSES)} classes from {CLASSES_FILE}")

# --- 4. SETUP MODELS ---
print(f"🚀 Loading models on {DEVICE}...")
sam_model = SAM(PATHS['sam_model'])

clip_model, _, clip_preprocess = open_clip.create_model_and_transforms(
    PARAMS['clip_model'], 
    pretrained=PARAMS['clip_pretrained'], 
    device=DEVICE
)
clip_tokenizer = open_clip.get_tokenizer(PARAMS['clip_model'])
clip_model.eval()

# Pre-encode Text
print(f"🔤 Pre-encoding {len(TEXT_CLASSES)} text classes...")
text_tokens = clip_tokenizer(TEXT_CLASSES).to(DEVICE)
with torch.no_grad():
    text_features = clip_model.encode_text(text_tokens)
    text_features /= text_features.norm(dim=-1, keepdim=True)

def draw_label(img, text, x, y, x2, y2, color, thickness=2, font_scale=0.5):
    """Helper function to draw box and label cleanly"""
    cv2.rectangle(img, (x, y), (x2, y2), color, thickness)
    (w_text, h_text), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
    cv2.rectangle(img, (x, y - 20), (x + w_text, y), color, -1)
    
    # White text for dark backgrounds (Red/Blue), Black for bright (Green)
    text_color = (255, 255, 255) if color != (0, 255, 0) else (0, 0, 0)
    cv2.putText(img, text, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_color, 1)

def process_frame(img_path, frame_id):
    image_bgr = cv2.imread(img_path)
    if image_bgr is None: return
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    h_img, w_img, _ = image_bgr.shape

    # 1. Run SAM
    results = sam_model(
        img_path, 
        verbose=False, 
        device=DEVICE,
        conf=PARAMS['sam_conf'],
        iou=PARAMS['sam_iou']
    )
    
    if not results or results[0].masks is None:
        return

    masks_data = results[0].masks.data.cpu().numpy()
    boxes_data = results[0].boxes.xyxy.cpu().numpy()
    
    frame_dir = os.path.join(OUTPUT_DIR, f"frame_{frame_id:04d}")
    os.makedirs(frame_dir, exist_ok=True)
    
    # Create TWO canvases
    canvas_raw = image_bgr.copy()      # For View 1
    canvas_accepted = image_bgr.copy() # For View 2
    
    debug_data = []
    objects_accepted_count = 0

    # 2. Iterate Objects
    for i, (mask, box) in enumerate(zip(masks_data, boxes_data)):
        x1, y1, x2, y2 = map(int, box)
        
        # Crop logic
        pad = 10
        y1_p = max(0, y1 - pad); x1_p = max(0, x1 - pad)
        y2_p = min(h_img, y2 + pad); x2_p = min(w_img, x2 + pad)
        crop_rgb = image_rgb[y1_p:y2_p, x1_p:x2_p]
        pil_crop = Image.fromarray(crop_rgb)

        if pil_crop.size[0] < 10 or pil_crop.size[1] < 10: continue

        # CLIP Classification
        image_input = clip_preprocess(pil_crop).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            image_features = clip_model.encode_image(image_input)
            image_features /= image_features.norm(dim=-1, keepdim=True)
            similarity = (100.0 * image_features @ text_features.T).softmax(dim=-1)
            values, indices = similarity[0].topk(PARAMS['top_k'])

        top_preds = []
        for val, idx in zip(values, indices):
            top_preds.append({"class": TEXT_CLASSES[idx], "conf": float(val)})

        best_class = top_preds[0]["class"]
        best_conf = top_preds[0]["conf"]

        # --- VIEW 1: RAW DRAWING (Draw EVERYTHING) ---
        raw_label = f"{i}: {best_class} ({best_conf:.2f})"
        # Blue for raw to distinguish
        draw_label(canvas_raw, raw_label, x1, y1, x2, y2, (255, 0, 0), font_scale=0.4)

        # --- VIEW 2: ACCEPTED LOGIC ---
        is_ignored = best_class in IGNORE_CLASSES
        is_low_conf = best_conf < PARAMS['clip_conf']
        
        status = "accepted"
        if is_ignored: status = "ignored_class"
        elif is_low_conf: status = "low_conf"

        if status == "accepted":
            objects_accepted_count += 1
            # Green for accepted
            accepted_label = f"{i}: {best_class} ({best_conf:.2f})"
            draw_label(canvas_accepted, accepted_label, x1, y1, x2, y2, (0, 255, 0))
            
            # Save crop (Only for accepted objects to save space?)
            # Or save all? Let's save all but prefix filename
            crop_filename = f"obj_{i:02d}_{best_class}.jpg"
            cv2.imwrite(os.path.join(frame_dir, crop_filename), cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR))

        debug_data.append({
            "id": i,
            "bbox": [x1, y1, x2, y2],
            "predictions": top_preds,
            "status": status
        })

    # Save Canvases to their folders
    filename = f"frame_{frame_id:04d}.jpg"
    cv2.imwrite(os.path.join(DIR_RAW, filename), canvas_raw)
    cv2.imwrite(os.path.join(DIR_ACCEPTED, filename), canvas_accepted)
    
    # Save a copy of the Accepted view into the frame dir for easy access
    cv2.imwrite(os.path.join(frame_dir, "view_accepted.jpg"), canvas_accepted)

    with open(os.path.join(frame_dir, "data.json"), "w") as f:
        json.dump(debug_data, f, indent=4)

    print(f"  -> Frame {frame_id}: Total {len(masks_data)} | Accepted {objects_accepted_count}")

# Run Loop
import glob
images = sorted(glob.glob(os.path.join(PATHS['image_dir'], "*.jpg")))
if not images:
    images = sorted(glob.glob(os.path.join(PATHS['image_dir'], "*.png")))

images = images[:PARAMS['max_images']]
print(f"Found {len(images)} images to process.")

for i, img_path in enumerate(images):
    process_frame(img_path, i)

print(f"\n✅ Done!")
print(f"  📂 RAW View:      {DIR_RAW}")
print(f"  📂 ACCEPTED View: {DIR_ACCEPTED}")