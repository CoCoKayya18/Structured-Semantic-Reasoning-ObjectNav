import pickle
import numpy as np
import os
import torch
import open_clip 

# 1. Load YOLO Classes from file
CLASSES_PATH = "configs/coco_classes.txt"
yolo_classes = []

if os.path.exists(CLASSES_PATH):
    with open(CLASSES_PATH, "r") as f:
        # Read lines and strip whitespace
        yolo_classes = [line.strip() for line in f.readlines()]
    print(f"✅ Loaded {len(yolo_classes)} YOLO classes from {CLASSES_PATH}")
else:
    print(f"⚠️ Warning: Could not find {CLASSES_PATH}. IDs will not be decoded.")

# 2. Setup OpenCLIP
device = "cuda" if torch.cuda.is_available() else "cpu"
model_name = "ViT-B-16"
pretrained = "laion2b_s34b_b88k"

print(f"Loading OpenCLIP model ({model_name})...")
model, _, tokenizer = open_clip.create_model_and_transforms(
    model_name, 
    pretrained=pretrained, 
    device=device
)
model.eval()
tokenizer = open_clip.get_tokenizer(model_name)

# 3. Load Map Objects
map_dir = "data/dualmap/output/maps/00831-yr17PDCnDDW"
pkl_files = [f for f in os.listdir(map_dir) if f.endswith(".pkl")]
print(f"Graph Nodes Found: {len(pkl_files)}")

objects = []
for pkl in pkl_files:
    path = os.path.join(map_dir, pkl)
    try:
        with open(path, 'rb') as f:
            obj = pickle.load(f)
            
            # Check for validity
            if hasattr(obj, 'clip_ft') and obj.clip_ft is not None:
                objects.append(obj)
    except Exception as e:
        print(f"⚠️  Skipping CORRUPTED object {pkl}: {e}")
        continue

# 4. Simulation Config
# You can add any navigation query here to test the map's understanding
nav_queries = [
    "a chair", "a desk", "a cabinet", "a door", 
    "a plant", "a curtain", "a refrigerator", "a shower"
]
text_tokens = tokenizer(nav_queries).to(device)

with torch.no_grad():
    text_features = model.encode_text(text_tokens)
    text_features /= text_features.norm(dim=-1, keepdim=True)

# 5. Semantic Check
print("\n--- Semantic Consistency Check ---")
print(f"{'Object ID':<12} | {'YOLO Label':<20} | {'CLIP Prediction':<20} | {'Conf':<6}")
print("-" * 70)

for obj in objects:
    # 1. Get YOLO Name
    yolo_name = f"ID {obj.class_id}"
    if 0 <= obj.class_id < len(yolo_classes):
        yolo_name = yolo_classes[obj.class_id]

    # 2. Get CLIP Feature
    obj_feat = torch.from_numpy(obj.clip_ft).to(device).float()
    if obj_feat.ndim == 1:
        obj_feat = obj_feat.unsqueeze(0)
    obj_feat /= obj_feat.norm(dim=-1, keepdim=True)
    
    # 3. Compare against Nav Queries
    with torch.no_grad():
        similarity = (100.0 * obj_feat @ text_features.T).softmax(dim=-1)
        
    values, indices = similarity[0].topk(1)
    clip_name = nav_queries[indices[0].item()]
    confidence = values[0].item()

    # 4. Print
    # Shorten ID for cleanliness
    uid_short = str(obj.uid).split('-')[0]
    print(f"{uid_short:<12} | {yolo_name:<20} | {clip_name:<20} | {confidence:.2f}")