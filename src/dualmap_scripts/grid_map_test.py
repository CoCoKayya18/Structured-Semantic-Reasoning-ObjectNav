import os
import numpy as np
import open3d as o3d
import cv2
import glob
import shutil
from scipy.spatial import KDTree

# Configuration
PCD_ROOT = "data/dualmap/output/maps"
AUDIT_OUTPUT = "data/map_quality_audit"
GRID_RESOLUTION = 0.05
ROBOT_RADIUS = 0.4

def add_label(img, text):
    """Adds a black label on white background for clarity."""
    img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    cv2.putText(img_color, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                0.8, (0, 0, 255), 2, cv2.LINE_AA)
    return img_color

def method_1_manual_seal(grid, robot_radius, res):
    sealed = cv2.dilate(grid, np.ones((7, 7), np.uint8))
    flood_mask = sealed.copy()
    h, w = sealed.shape
    seeds = [(0, 0), (w-1, 0), (0, h-1), (w-1, h-1)]
    for s in seeds:
        if sealed[s[1], s[0]] == 0:
            cv2.floodFill(flood_mask, None, s, 1)
    
    if flood_mask[h//2, w//2] == 0:
        final_grid = cv2.bitwise_or(grid, flood_mask)
    else:
        final_grid = cv2.morphologyEx(grid, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        
    return cv2.dilate(final_grid, np.ones((int(robot_radius/res), int(robot_radius/res)), np.uint8))

def method_2_open3d_voxel(pts, min_x, min_z, grid_w, grid_h, res):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    voxel_grid = o3d.geometry.VoxelGrid.create_from_point_cloud(pcd, voxel_size=res)
    grid = np.zeros((grid_h, grid_w), dtype=np.uint8)
    v_origin = voxel_grid.origin
    
    for voxel in voxel_grid.get_voxels():
        vi = voxel.grid_index
        v_world_x = v_origin[0] + (vi[0] * res)
        v_world_z = v_origin[2] + (vi[2] * res)
        gx = int(np.floor((v_world_x - min_x) / res))
        gz = int(np.floor((v_world_z - min_z) / res))
        if 0 <= gx < grid_w and 0 <= gz < grid_h:
            grid[gz, gx] = 1
    return cv2.dilate(grid, np.ones((7, 7), np.uint8))

def method_3_scipy_density(pts, min_x, min_z, grid_w, grid_h, res):
    tree = KDTree(pts[:, [0, 2]])
    grid = np.zeros((grid_h, grid_w), dtype=np.uint8)
    # Check every 2nd cell for speed
    for r in range(0, grid_h, 2):
        for c in range(0, grid_w, 2):
            wx = min_x + (c * res)
            wz = min_z + (r * res)
            if tree.query_ball_point([wx, wz], r=0.1):
                grid[r:r+2, c:c+2] = 1
    return cv2.dilate(grid, np.ones((7, 7), np.uint8))

def process_all_scenes():
    if os.path.exists(AUDIT_OUTPUT): shutil.rmtree(AUDIT_OUTPUT)
    os.makedirs(AUDIT_OUTPUT, exist_ok=True)
    rotation_fix = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
    
    for folder in glob.glob(os.path.join(PCD_ROOT, "*/")):
        scene_id = os.path.basename(os.path.normpath(folder))
        pcd_path = os.path.join(folder, "layout.pcd")
        if not os.path.exists(pcd_path): continue
        os.makedirs(os.path.join(AUDIT_OUTPUT, scene_id), exist_ok=True)

        pcd_raw = o3d.io.read_point_cloud(pcd_path)
        pts = np.asarray(pcd_raw.points) @ rotation_fix.T
        ground_h = np.percentile(pts[:, 1], 1)
        
        mask = (pts[:, 1] > ground_h + 0.25) & (pts[:, 1] < ground_h + 1.8)
        local_pts = pts[mask]
        min_x, max_x = np.min(local_pts[:, 0]) - 2.0, np.max(local_pts[:, 0]) + 2.0
        min_z, max_z = np.min(local_pts[:, 2]) - 2.0, np.max(local_pts[:, 2]) + 2.0
        grid_w, grid_h = int(np.ceil((max_x - min_x) / 0.05)), int(np.ceil((max_z - min_z) / 0.05))

        base_grid = np.zeros((grid_h, grid_w), dtype=np.uint8)
        ix = np.clip(np.floor((local_pts[:, 0] - min_x) / 0.05).astype(int), 0, grid_w - 1)
        iz = np.clip(np.floor((local_pts[:, 2] - min_z) / 0.05).astype(int), 0, grid_h - 1)
        base_grid[iz, ix] = 1

        # Run Methods
        m1 = method_1_manual_seal(base_grid, ROBOT_RADIUS, 0.05)
        m2 = method_2_open3d_voxel(local_pts, min_x, min_z, grid_w, grid_h, 0.05)
        m3 = method_3_scipy_density(local_pts, min_x, min_z, grid_w, grid_h, 0.05)

        # Create Visualizations with Labels
        h_orig = add_label(cv2.flip(((1 - base_grid) * 255).astype(np.uint8), 0), "ORIGINAL")
        h_m1 = add_label(cv2.flip(((1 - m1) * 255).astype(np.uint8), 0), "SEAL+FILL")
        h_m2 = add_label(cv2.flip(((1 - m2) * 255).astype(np.uint8), 0), "O3D VOXEL")
        h_m3 = add_label(cv2.flip(((1 - m3) * 255).astype(np.uint8), 0), "SCIPY DENSITY")
        
        combined = np.hstack((h_orig, h_m1, h_m2, h_m3))
        cv2.imwrite(os.path.join(AUDIT_OUTPUT, scene_id, "comparison.png"), combined)
        print(f"✅ Scene {scene_id} compared.")

if __name__ == "__main__":
    process_all_scenes()