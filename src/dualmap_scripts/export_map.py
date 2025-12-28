import os
import glob
import pickle
import open3d as o3d
import numpy as np
from tqdm import tqdm
from scipy.spatial.transform import Rotation as R

# Standard COCO Classes for lookup if class_name is missing
COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush"
]

def export_scene(scene_map_dir):
    print(f"📦 Exporting from: {scene_map_dir}")
    vis_dir = os.path.join(scene_map_dir, "visuals")
    os.makedirs(vis_dir, exist_ok=True)
    
    # 1. Export Layout
    layout_path = os.path.join(scene_map_dir, "layout.pcd")
    if os.path.exists(layout_path):
        layout = o3d.io.read_point_cloud(layout_path)
        if len(layout.points) > 0:
            layout.paint_uniform_color([0.6, 0.6, 0.6]) 
            o3d.io.write_point_cloud(os.path.join(vis_dir, "00_layout.ply"), layout, write_ascii=True)

    # 2. LOAD THE CORRECT CLASS LIST
    # This matches the list CLIP used to generate the IDs
    custom_classes = []
    if os.path.exists("configs/coco_classes.txt"):
        with open("configs/coco_classes.txt", 'r') as f:
            custom_classes = [l.strip() for l in f.readlines() if l.strip()]
    else:
        print("⚠️ Warning: configs/coco_classes.txt not found! Labels may be wrong.")

    # 3. Export Objects
    pkl_files = glob.glob(os.path.join(scene_map_dir, "*.pkl"))
    
    for i, pkl_path in enumerate(tqdm(pkl_files, desc="Exporting")):
        try:
            with open(pkl_path, 'rb') as f:
                obj_data = pickle.load(f)
            
            if hasattr(obj_data, 'pcd') and len(obj_data.pcd.points) > 0:
                obj_pcd = obj_data.pcd
                obj_pcd.paint_uniform_color(np.random.rand(3))
                
                cls_name = "unknown"
                
                # PRIORITY 1: Trust the string name if CLIP saved it
                if hasattr(obj_data, 'class_name') and obj_data.class_name:
                    cls_name = str(obj_data.class_name)
                
                # PRIORITY 2: Map ID using YOUR custom list
                elif hasattr(obj_data, 'class_id') and custom_classes:
                    try:
                        cid = int(obj_data.class_id)
                        if 0 <= cid < len(custom_classes):
                            cls_name = custom_classes[cid]
                    except: pass
                
                cls_name = cls_name.replace(" ", "_").lower()
                safe_name = f"{i+1:03d}_{cls_name}.ply"
                print(f"Object {i}: Using class name from data: {obj_data.class_id} -> {safe_name}")
                
                o3d.io.write_point_cloud(os.path.join(vis_dir, safe_name), obj_pcd, write_ascii=True)
                
        except Exception as e:
            print(f"Error exporting {pkl_path}: {e}")

    print(f"✅ Exported to {vis_dir}")

    print(f"\n✅ Export Complete.")
    print(f"   👉 Download the entire folder '{vis_dir}' to your PC.")

if __name__ == "__main__":
    # Point this to where your runner saves the map
    base_map_dir = "data/dualmap/output/maps" 
    
    # Find all scene subdirectories
    scene_dirs = [d for d in glob.glob(os.path.join(base_map_dir, "*")) if os.path.isdir(d)]
    
    if not scene_dirs:
        print(f"❌ No scene directories found in {base_map_dir}")
    else:
        print(f"🌍 Found {len(scene_dirs)} scenes to export.")
        for scene_dir in scene_dirs:
            print(f"\n🚀 Processing Scene: {os.path.basename(scene_dir)}")
            export_scene(scene_dir)