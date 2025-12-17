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
    print(f"📦 Exporting granular map from: {scene_map_dir}")
    
    # Create a specific folder for the visualizer
    vis_dir = os.path.join(scene_map_dir, "visuals")
    os.makedirs(vis_dir, exist_ok=True)
    
    # 1. Export Layout
    layout_path = os.path.join(scene_map_dir, "layout.pcd")
    if os.path.exists(layout_path):
        layout = o3d.io.read_point_cloud(layout_path)
        if len(layout.points) > 0:
            layout.paint_uniform_color([0.6, 0.6, 0.6]) # Gray
            
            # # Apply Rotation Fix (Y-Up -> Z-Up)
            # rotation_matrix = R.from_euler('x', -90, degrees=True).as_matrix()
            # layout.rotate(rotation_matrix, center=(0, 0, 0))
            
            # Save
            out_name = os.path.join(vis_dir, "00_layout.ply")
            o3d.io.write_point_cloud(out_name, layout, write_ascii=True)
            print(f"   Saved Layout: {out_name}")

    # 2. Export Objects Separately
    pkl_files = glob.glob(os.path.join(scene_map_dir, "*.pkl"))
    print(f"   Processing {len(pkl_files)} objects...")
    
    # Try to load custom classes if available
    local_classes = COCO_CLASSES
    custom_classes_path = "configs/coco_classes.txt"
    if os.path.exists(custom_classes_path):
        with open(custom_classes_path, 'r') as f:
             lines = [l.strip() for l in f.readlines() if l.strip()]
             if lines: local_classes = lines

    for i, pkl_path in enumerate(tqdm(pkl_files, desc="Exporting Objects")):
        try:
            with open(pkl_path, 'rb') as f:
                obj_data = pickle.load(f)
            
            if hasattr(obj_data, 'pcd') and len(obj_data.pcd.points) > 0:
                obj_pcd = obj_data.pcd
                
                # Assign distinct random color
                obj_pcd.paint_uniform_color(np.random.rand(3))
                
                # Rotation Fix
                # rotation_matrix = R.from_euler('x', -90, degrees=True).as_matrix()
                # obj_pcd.rotate(rotation_matrix, center=(0, 0, 0))
                
                # Get Metadata (Robust Class Name Lookup)
                cls_name = "unknown"
                
                # Method A: Object has explicit class_name attribute
                if hasattr(obj_data, 'class_name') and obj_data.class_name:
                    cls_name = str(obj_data.class_name)
                
                # Method B: Object has class_id, look it up in list
                elif hasattr(obj_data, 'class_id'):
                    try:
                        cid = int(obj_data.class_id)
                        if 0 <= cid < len(local_classes):
                            cls_name = local_classes[cid]
                        else:
                            cls_name = str(cid)
                    except:
                        cls_name = str(obj_data.class_id)

                # Clean filename (remove spaces, etc)
                cls_name = cls_name.replace(" ", "_").lower()

                # Filename format: "001_chair_uuid.ply"
                safe_name = f"{i+1:03d}_{cls_name}_{os.path.basename(pkl_path).split('.')[0]}.ply"
                out_path = os.path.join(vis_dir, safe_name)
                
                o3d.io.write_point_cloud(out_path, obj_pcd, write_ascii=True)
                
        except Exception as e:
            print(f"   ⚠️ Error exporting {pkl_path}: {e}")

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