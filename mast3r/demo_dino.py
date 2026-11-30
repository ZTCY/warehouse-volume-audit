#!/usr/bin/env python3
# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import math
import gradio
import os
import numpy as np
import functools
import trimesh
import copy
from scipy.spatial.transform import Rotation
import tempfile
import shutil
import torch
from PIL import Image
# Ensure cv2 import is at the top level
import cv2 
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

try:
    import open3d as o3d
    has_open3d = True
except ImportError:
    has_open3d = False

from mast3r.cloud_opt.sparse_ga import sparse_global_alignment
from mast3r.cloud_opt.tsdf_optimizer import TSDFPostProcess
from mast3r.geometry_contract import (
    closed_grid_cell_count,
    normalize_dense_points,
    validate_dense_scene_contract,
)
from mast3r.cross_view_target import associate_cross_view_target
from mast3r.image_pairs import make_pairs
try:
    from mast3r.retrieval.processor import Retriever
    has_retrieval = True
except Exception as e:
    has_retrieval = False

import mast3r.utils.path_to_dust3r  # noqa
from dust3r.utils.image import load_images
from dust3r.utils.device import to_numpy
from dust3r.viz import add_scene_cam, CAM_COLORS, OPENGL, pts3d_to_trimesh, cat_meshes
from dust3r.demo import get_args_parser as dust3r_get_args_parser

class SparseGAState:
    """
    Stores and manages state data for the entire 3D reconstruction process 
    (including cache, generated files, and object detection results).
    """
    def __init__(self, sparse_ga, should_delete=False, cache_dir=None, outfile_name=None, pointcloud_bbox=None,
                 bboxes=None, detections=None):
        self.sparse_ga = sparse_ga            # Stores aligned sparse 3D scene
        self.cache_dir = cache_dir            # Cache directory path
        self.outfile_name = outfile_name      # Final generated 3D model file path (e.g. .glb)
        self.should_delete = should_delete    # Whether to automatically delete temporary files on exit
        self.pointcloud_bbox = pointcloud_bbox
        self.bboxes = bboxes                  # Bounding box for each view, compatible with older versions
        self.detections = detections          # Detection results for each view, containing mask and bbox {'mask': (H,W) bool, 'bbox': tuple}
        self.volume_report = None             # Last elevation estimate and validity flags
        self.capture = {}                     # Headless benchmark/debug capture of exported geometry
        self.segmentation_mode = None         # "sam" or "rect"

    def __del__(self):
        # Clean up temporary files when object is garbage collected
        if not self.should_delete:
            return
        if self.cache_dir is not None and os.path.isdir(self.cache_dir):
            shutil.rmtree(self.cache_dir)
        self.cache_dir = None
        if self.outfile_name is not None and os.path.isfile(self.outfile_name):
            os.remove(self.outfile_name)
        self.outfile_name = None

def get_args_parser():
    parser = dust3r_get_args_parser()
    parser.add_argument('--share', action='store_true')
    parser.add_argument('--gradio_delete_cache', default=None, type=int,
                        help='Age/frequency at which gradio removes the file. If >0, matching cache is purged')
    parser.add_argument('--retrieval_model', default=None, type=str, help="Retrieval model to be loaded")

    actions = parser._actions
    for action in actions:
        if action.dest == 'model_name':
            action.choices = ["MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric"]
    parser.prog = 'mast3r demo'
    return parser

GROUNDING_DINO_MODEL_ID = 'IDEA-Research/grounding-dino-base'
GROUNDING_DINO_TEXT_PROMPT = 'cardboard boxes . pallet .'
GROUNDING_DINO_BOX_THRESHOLD = 0.25
GROUNDING_DINO_TEXT_THRESHOLD = 0.25

# SAM Model Configuration
SAM_MODEL_TYPE = 'vit_l'  # ViT-L: Best balance of quality and speed
SAM_CHECKPOINT_URL = 'https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth'
SAM_CHECKPOINT_DIR = os.environ.get(
    'MAST3R_SAM_CACHE',
    os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'checkpoints')),
)
os.makedirs(SAM_CHECKPOINT_DIR, exist_ok=True)
SAM_CHECKPOINT_PATH = os.path.join(SAM_CHECKPOINT_DIR, 'sam_vit_l_0b3195.pth')


def _download_sam_checkpoint():
    """Download SAM checkpoint (if not exists)"""
    if os.path.exists(SAM_CHECKPOINT_PATH):
        return SAM_CHECKPOINT_PATH
    import urllib.request
    print(f'[SAM] Downloading model weights to {SAM_CHECKPOINT_PATH} ...')
    urllib.request.urlretrieve(SAM_CHECKPOINT_URL, SAM_CHECKPOINT_PATH)
    print('[SAM] Download complete')
    return SAM_CHECKPOINT_PATH


def _get_all_detections(image1_path, processor, grounding_model, sam_predictor=None, silent=False):
    """Use Grounding DINO (base) to detect bbox + SAM to generate fine mask.

    Pipeline:
        1. DINO base → Output rectangular bbox
        2. SAM using bbox as prompt → Generate pixel-level fine mask

    Args:
        sam_predictor: SamPredictor instance (already set_image or manually set later)

    Returns:
        detections: list of {'mask': np.ndarray (H,W) bool, 'bbox': (x1,y1,x2,y2)}
        debug_img: PIL Image with visualization
    """
    image = Image.open(image1_path).convert('RGB')
    img_w, img_h = image.size
    img_np = np.array(image)

    # === Step 1: Grounding DINO base → bbox ===
    inputs = processor(images=image, text=GROUNDING_DINO_TEXT_PROMPT, return_tensors='pt')
    model_device = next(grounding_model.parameters()).device
    inputs = {
        key: value.to(model_device) if torch.is_tensor(value) else value
        for key, value in inputs.items()
    }
    with torch.no_grad():
        outputs = grounding_model(**inputs)

    results = processor.post_process_grounded_object_detection(
        outputs, inputs['input_ids'], threshold=GROUNDING_DINO_BOX_THRESHOLD,
        text_threshold=GROUNDING_DINO_TEXT_THRESHOLD, target_sizes=[(img_h, img_w)],
    )

    if not results or results[0].get('boxes') is None or len(results[0].get('boxes')) == 0:
        if not silent:
            print(f'Grounding DINO found nothing for {image1_path}')
        return [], image

    result = results[0]
    boxes = result.get('boxes').detach().cpu().numpy()

    all_detections = []

    # === Step 2: SAM bbox → fine mask ===
    if sam_predictor is not None:
        sam_predictor.set_image(img_np)

        for idx in range(len(boxes)):
            x_min, y_min, x_max, y_max = [int(v) for v in boxes[idx]]
            input_box = np.array([x_min, y_min, x_max, y_max])

            masks, scores, _ = sam_predictor.predict(
                point_coords=None,
                point_labels=None,
                box=input_box[None, :],  # (1, 4)
                multimask_output=True,
            )
            # Select mask with highest score
            best_idx = int(np.argmax(scores))
            mask_binary = masks[best_idx].astype(bool)  # (H, W)

            all_detections.append({
                'mask': mask_binary,
                'bbox': (x_min, y_min, x_max, y_max),
            })

        sam_predictor.reset_image()  # Release image embedding to save VRAM

    else:
        # Fallback: No SAM → use rectangular mask
        if not silent:
            print('[DINO] No SAM predictor, using rectangular masks')
        for idx in range(len(boxes)):
            x_min, y_min, x_max, y_max = [int(v) for v in boxes[idx]]
            mask_binary = np.zeros((img_h, img_w), dtype=bool)
            mask_binary[y_min:y_max, x_min:x_max] = True
            all_detections.append({
                'mask': mask_binary,
                'bbox': (x_min, y_min, x_max, y_max),
            })

    # === Visualization: Red translucent mask overlay ===
    overlay = np.zeros_like(img_np)
    for det in all_detections:
        overlay[det['mask']] = [255, 80, 80]
    blended = cv2.addWeighted(img_np, 0.6, overlay, 0.4, 0)
    debug_img = Image.fromarray(blended)

    if not silent:
        mode = 'DINO+SAM' if sam_predictor else 'DINO (rect)'
        print(f'{mode} found {len(all_detections)} detection(s) for {image1_path}')

    return all_detections, debug_img


# Backwards compatibility alias
_get_all_boxes_xyxy = _get_all_detections

def _crop_mask_to_bbox(mask, bbox):
    if bbox is None:
        return mask

    cropped_mask = np.zeros_like(mask, dtype=bool)
    height, width = mask.shape
    x_min, y_min, x_max, y_max = bbox
    x_min = max(0, min(width, x_min))
    x_max = max(0, min(width, x_max))
    y_min = max(0, min(height, y_min))
    y_max = max(0, min(height, y_max))

    if x_max <= x_min or y_max <= y_min:
        return cropped_mask

    cropped_mask[y_min:y_max, x_min:x_max] = mask[y_min:y_max, x_min:x_max]
    return cropped_mask


def _convert_scene_output_to_glb(outfile, imgs, pts3d, mask, focals, cams2world, cam_size=0.05,
                                 cam_color=None, as_pointcloud=False,
                                 transparent_cams=False, silent=False, visualize_volume=False,
                                 volume_report=None, capture=None, principal_points=None,
                                 dense_depthmaps=None, scene_intrinsics=None):
    pts3d = to_numpy(pts3d)
    imgs = to_numpy(imgs)
    focals = to_numpy(focals)
    cams2world = to_numpy(cams2world)
    mask = to_numpy(mask)
    principal_points = to_numpy(principal_points) if principal_points is not None else None
    if len(cams2world) != len(imgs) or len(focals) != len(imgs):
        raise ValueError(
            f'camera contract mismatch: imgs={len(imgs)}, poses={len(cams2world)}, focals={len(focals)}'
        )
    if principal_points is not None and len(principal_points) != len(imgs):
        raise ValueError(
            f'camera contract mismatch: imgs={len(imgs)}, principal_points={len(principal_points)}'
        )
    validate_dense_scene_contract(imgs, pts3d, mask)

    scene = trimesh.Scene()
    capture_points = None
    capture_colors = None

    # Full pointcloud
    if as_pointcloud:
        pts = np.concatenate([
            p.reshape(-1, 3)[m.ravel()] for p, m in zip(pts3d, mask)
        ]).reshape(-1, 3)
        col = np.concatenate([p[m] for p, m in zip(imgs, mask)]).reshape(-1, 3)
        valid_msk = np.isfinite(pts.sum(axis=1))
        pts = pts[valid_msk]
        col = col[valid_msk]
        if len(pts) == 0:
            raise ValueError('Reconstruction produced no finite foreground points')
        
        if has_open3d:
            try:
                # Create Open3D PointCloud
                pcd = o3d.geometry.PointCloud()
                pcd.points = o3d.utility.Vector3dVector(pts)
                col_valid = col
                pcd.colors = o3d.utility.Vector3dVector(col_valid / 255.0 if col_valid.max() > 1.0 else col_valid)
                
                # Perform DBSCAN: eps set to 0.1 (increase to 0.15 if boxes have holes), min_points to 10
                labels = np.array(pcd.cluster_dbscan(eps=0.1, min_points=10, print_progress=False))
                
                if len(labels) > 0 and labels.max() >= 0:
                    # Find the largest Cluster ID (excluding noise -1)
                    valid_labels = labels[labels >= 0]
                    if len(valid_labels) > 0:
                        largest_cluster_idx = np.bincount(valid_labels).argmax()
                        
                        # Keep only points from the largest Cluster
                        largest_cluster_mask = (labels == largest_cluster_idx)
                        
                        filtered_pts = np.asarray(pcd.points)[largest_cluster_mask]
                        filtered_col = np.asarray(pcd.colors)[largest_cluster_mask]
                        
                        filtered_col = filtered_col * 255.0 if col_valid.max() > 1.0 else filtered_col
                        
                        if not silent:
                            print(f"✅ [DBSCAN] Kept largest cluster (ID: {largest_cluster_idx}) with {len(filtered_pts)} points. Removed {len(pts) - len(filtered_pts)} points.")

                        # The scene is aligned from the fitted floor normal in
                        # get_3D_model_from_scene. A second OBB rotation used to
                        # choose whichever box axis happened to be nearest the
                        # old world Z, preserving arbitrary orientation and
                        # sometimes selecting the longest axis as "up".
                        pct = trimesh.PointCloud(filtered_pts, colors=filtered_col)
                        capture_points = filtered_pts
                        capture_colors = filtered_col

                        # --- Elevation Map (Voxel Grid) Volume Estimation ---
                        # 1. Get true ground height (Z_min)
                        true_ground_z = np.min(filtered_pts[:, 2])
                        
                        # 2. Set grid resolution (Resolution: 5cm x 5cm per cell)
                        # Note: Units depend on MASt3R scale, requires Scale Factor correction later
                        grid_resolution = 0.05  
                        
                        # 3. Discretize X, Y coordinates into grid indices
                        min_x, min_y = np.min(filtered_pts[:, 0]), np.min(filtered_pts[:, 1])
                        grid_x = np.floor((filtered_pts[:, 0] - min_x) / grid_resolution).astype(int)
                        grid_y = np.floor((filtered_pts[:, 1] - min_y) / grid_resolution).astype(int)
                        grid_width = closed_grid_cell_count(
                            np.ptp(filtered_pts[:, 0]), grid_resolution
                        )
                        grid_height = closed_grid_cell_count(
                            np.ptp(filtered_pts[:, 1]), grid_resolution
                        )
                        grid_x = np.minimum(grid_x, grid_width - 1)
                        grid_y = np.minimum(grid_y, grid_height - 1)
                        
                        # 4. Find max height (Z value) in each grid cell (grid_x, grid_y)
                        from collections import defaultdict
                        # Use tuple as key to combine x, y indices
                        max_heights = defaultdict(float)
                        
                        for idx_pts in range(len(filtered_pts)):
                            key = (grid_x[idx_pts], grid_y[idx_pts])
                            # Calculate absolute height relative to "true ground"
                            height_from_ground = filtered_pts[idx_pts, 2] - true_ground_z
                            if height_from_ground > max_heights[key]:
                                max_heights[key] = height_from_ground
                                
                        # 5. Integrate to calculate total volume (summing all column volumes)
                        cell_area = grid_resolution * grid_resolution
                        elevation_volume = sum(h * cell_area for h in max_heights.values())
                        if volume_report is not None:
                            volume_report.update({
                                'status': 'success',
                                'volume_system_units_cubed': float(elevation_volume),
                                'grid_resolution_system_units': float(grid_resolution),
                                'covered_cells': int(len(max_heights)),
                            })
                        
                        if not silent:
                            print("="*40)
                            print(f"🧩 [Elevation Map] Irregular Stack Volume Calculation")
                            print(f"📏 Grid size used: {grid_resolution} x {grid_resolution}")
                            print(f"📦 Number of covered grids: {len(max_heights)} cell(s)")
                            print(f"🧊 Total Integrated Volume: {elevation_volume:.5f} (system units^3)")
                            print("="*40)

                        # --- NEW: Volume Visualization ---
                        if visualize_volume:
                            volume_meshes = []
                            for key, height in max_heights.items():
                                gx, gy = key
                                # Calculate center of the voxel
                                cx = min_x + (gx + 0.5) * grid_resolution
                                cy = min_y + (gy + 0.5) * grid_resolution
                                cz = true_ground_z + (height / 2.0)
                                
                                # Create a box mesh
                                box = trimesh.creation.box(extents=[grid_resolution, grid_resolution, height])
                                box.apply_translation([cx, cy, cz])
                                
                                # Make it red and slightly transparent
                                box.visual.vertex_colors = [255, 0, 0, 150]  # Red color with alpha
                                volume_meshes.append(box)
                            
                            if volume_meshes:
                                volume_mesh_combined = trimesh.util.concatenate(volume_meshes)
                                scene.add_geometry(volume_mesh_combined)
                        # --------------------------------
                    else:
                        pct = trimesh.PointCloud(pts, colors=col_valid)
                        capture_points = pts
                        capture_colors = col_valid
                else:
                    pct = trimesh.PointCloud(pts, colors=col_valid)
                    capture_points = pts
                    capture_colors = col_valid
            except Exception as e:
                if not silent:
                    print(f"DBSCAN failed: {e}")
                pct = trimesh.PointCloud(pts, colors=col_valid)
                capture_points = pts
                capture_colors = col_valid
        else:
            if not silent:
                print("Open3D not found, skipping Outlier Removal.")
            pct = trimesh.PointCloud(pts, colors=col)
            capture_points = pts
            capture_colors = col
            
        scene.add_geometry(pct)
        if capture is not None:
            capture.update(
                {
                    "points": np.asarray(capture_points),
                    "colors": np.asarray(capture_colors),
                    "camera_centers": np.asarray([pose[:3, 3] for pose in cams2world]),
                    "camera_poses": np.asarray(cams2world),
                    "camera_rotations": np.asarray([pose[:3, :3] for pose in cams2world]),
                    "focals": np.asarray(focals),
                    "principal_points": (
                        np.asarray(principal_points)
                        if principal_points is not None
                        else None
                    ),
                    "depthmaps": (
                        np.asarray(dense_depthmaps)
                        if dense_depthmaps is not None
                        else None
                    ),
                    "intrinsics": (
                        np.asarray(scene_intrinsics)
                        if scene_intrinsics is not None
                        else np.asarray(focals)[:, None, None]
                    ),
                }
            )
    else:
        meshes = []
        for i in range(len(imgs)):
            pts3d_i = pts3d[i]
            msk_i = mask[i] & np.isfinite(pts3d_i.sum(axis=-1))
            meshes.append(pts3d_to_trimesh(imgs[i], pts3d_i, msk_i))
        mesh = trimesh.Trimesh(**cat_meshes(meshes))
        
        # 8. Apply SOR (Statistical Outlier Removal) to mesh vertices if possible
        if has_open3d:
            try:
                pcd = o3d.geometry.PointCloud()
                pcd.points = o3d.utility.Vector3dVector(mesh.vertices)
                cl, ind = pcd.remove_statistical_outlier(nb_neighbors=30, std_ratio=3.5)
                
                pcd_filtered = pcd.select_by_index(ind)
                filtered_vertices = np.asarray(pcd_filtered.points)
                
                # Submesh matching the kept vertices
                mask_indices = np.zeros(len(mesh.vertices), dtype=bool)
                mask_indices[ind] = True
                mesh.update_vertices(mask_indices)
                if not silent:
                    print(f"[SOR] Applied Statistical Outlier Removal to Mesh: kept {len(filtered_vertices)} vertices")
            except Exception as e:
                if not silent:
                    print(f"[SOR] Mesh Outlier Removal failed: {e}")

        scene.add_geometry(mesh)

    # Add each camera
    for i, pose_c2w in enumerate(cams2world):
        if isinstance(cam_color, list):
            camera_edge_color = cam_color[i]
        else:
            camera_edge_color = cam_color or CAM_COLORS[i % len(CAM_COLORS)]
        add_scene_cam(scene, pose_c2w, camera_edge_color,
                      None if transparent_cams else imgs[i], focals[i],
                      imsize=imgs[i].shape[1::-1], screen_width=cam_size)

    rot = np.eye(4)
    rot[:3, :3] = Rotation.from_euler('y', np.deg2rad(180)).as_matrix()
    scene.apply_transform(np.linalg.inv(cams2world[0] @ OPENGL @ rot))
    if not silent:
        print('(exporting 3D scene to', outfile, ')')
    scene.export(file_obj=outfile)
    return outfile

def get_3D_model_from_scene(silent, scene_state, min_conf_thr=2, as_pointcloud=False, dino_fusion=False,
                            clean_depth=False, transparent_cams=False, cam_size=0.05, TSDF_thresh=0, visualize_volume=False,
                            single_target_mode=False):
    """
    Generate the final model (Mesh or Point Cloud) from the Sparse GA aligned 3D state.
    This process includes extracting dense point clouds from predicted features and 
    clearing noise or filtering the background based on depth and detection results.
    """
    # Check if scene state or output file path exists
    if scene_state is None:
        return None
    outfile = scene_state.outfile_name
    if outfile is None:
        return None

    scene = scene_state.sparse_ga
        
    rgbimg = scene.imgs
    focals = scene.get_focals().cpu()
    cams2world = scene.get_im_poses().cpu()
    principal_points = scene.get_principal_points().cpu()

    # 1. Get dense aligned 3D coordinates (pts3d) and corresponding confidence values (confs) 
    # This will not modify the original Sparse GA scene object, TSDF fusion process will be used if enabled
    if TSDF_thresh > 0:
        tsdf = TSDFPostProcess(scene, TSDF_thresh=TSDF_thresh)
        pts3d, dense_depthmaps, confs = to_numpy(tsdf.get_dense_pts3d(clean_depth=clean_depth))
    else:
        pts3d, dense_depthmaps, confs = to_numpy(scene.get_dense_pts3d(clean_depth=clean_depth))
    pts3d = normalize_dense_points(pts3d, [image.shape for image in rgbimg])

    # 2. Floor removal mechanism (if clean_depth is enabled) and Ground Plane Alignment
    # We create a hard boolean mask here to determine which pixels to ultimately keep, 
    # no longer using soft attenuation based on conf values
    msk = []
    
    # Pre-calculate RANSAC model
    aligned_floor_plane = None
    alignment_matrix = np.eye(4) # Default no rotation
    
    if clean_depth:
        try:
            from mast3r.volume_estimator import remove_floor_ransac

            all_pts = np.concatenate([p.reshape(-1, 3) for p in pts3d], axis=0)
            all_c_flat = np.concatenate([c.ravel() for c in confs], axis=0)
            valid_mask = (np.isfinite(all_pts).all(axis=-1) & (all_c_flat > min_conf_thr))
            all_valid_pts = all_pts[valid_mask]

            # RANSAC returns: non-floor points, floor points, and (normal, d)
            non_floor, floor_pts, plane_model = remove_floor_ransac(all_valid_pts, distance_threshold=0.02)

            # --- NEW: Ground Plane Alignment ---
            if plane_model is not None:
                plane_normal, plane_offset = plane_model
                plane_normal = np.asarray(plane_normal, dtype=np.float64)
                plane_normal = plane_normal / np.linalg.norm(plane_normal)
                
                # Ensure normal vector points upwards (Z > 0)
                if plane_normal[2] < 0:
                    plane_normal = -plane_normal
                    plane_offset = -plane_offset
                    
                z_axis = np.array([0, 0, 1])
                
                # Calculate rotation matrix to rotate plane normal to Z axis
                v = np.cross(plane_normal, z_axis)
                s = np.linalg.norm(v)
                c_cos = np.dot(plane_normal, z_axis)
                
                if s > 1e-6: # Rotation needed
                    v_skew = np.array([
                        [0, -v[2], v[1]],
                        [v[2], 0, -v[0]],
                        [-v[1], v[0], 0]
                    ])
                    R = np.eye(3) + v_skew + (v_skew @ v_skew) * ((1 - c_cos) / (s ** 2))
                else:
                    R = np.eye(3)
                    
                # Create 4x4 transformation matrix (rotation only, floor height alignment left for Elevation Map)
                alignment_matrix[:3, :3] = R
                # The fitted plane must be expressed in the rotated point-cloud frame.
                aligned_floor_plane = (R @ plane_normal, float(plane_offset))
                
                # Align entire pts3d
                for i in range(len(pts3d)):
                    orig_shape = pts3d[i].shape
                    pts_flat = pts3d[i].reshape(-1, 3)
                    # Apply rotation
                    rotated_pts = (R @ pts_flat.T).T
                    pts3d[i] = rotated_pts.reshape(orig_shape)
                    
                if not silent:
                    print(f"🌍 [Alignment] Aligned point cloud to Ground Plane. Normal: {plane_normal}")
            # -----------------------------------
        except Exception as e:
            if not silent:
                print(f'[floor removal/alignment] skipped: {e}')

    # Mask generation independently for each view
    for i in range(len(confs)):
        h, w = confs[i].shape
        # Initial base mask: higher than min_conf_thr
        base_mask = (confs[i] > min_conf_thr)

        # Apply DINO Fusion Mask (Hard boolean OR)
        union_mask = None
        if dino_fusion and scene_state.detections:
            view_dets = scene_state.detections[i] if i < len(scene_state.detections) else None
            
            if view_dets is not None and len(view_dets) > 0:
                union_mask = np.zeros((h, w), dtype=bool)
                for det in view_dets:
                    m = det['mask']
                    if m.shape != (h, w):
                        m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
                    union_mask |= m
                    
                # Keep points inside DINO Mask
                base_mask &= union_mask
                if not silent:
                    n_foreground = int(union_mask.sum())
                    print(f'   [DINO mask] view {i}: {len(view_dets)} mask(s), '
                          f'{n_foreground} px foreground ({100*n_foreground/(h*w):.1f}%)')
            else:
                if single_target_mode:
                    # A lost target track must fail closed instead of falling
                    # back to unrelated background geometry.
                    base_mask[:] = False

        # Apply the fitted plane residual directly. The previous implementation
        # queried distance to "non-floor" points, which classified arbitrary empty
        # space as floor and removed valid sparse geometry.
        if aligned_floor_plane is not None:
            plane_normal, plane_offset = aligned_floor_plane
            view_pts = pts3d[i].reshape(-1, 3)
            near_floor = (
                np.abs(view_pts @ plane_normal + plane_offset) < 0.02
            ).reshape(h, w)
            if union_mask is not None:
                # Preserve the target object's visible bottom when DINO provides
                # reliable foreground; only remove floor outside the object.
                near_floor &= ~union_mask
            base_mask &= ~near_floor

        msk.append(base_mask)

    # 4. Convert to Numpy array ready for post-processing
    msk = to_numpy(msk)
    volume_report = {
        'status': 'not_computed',
        'metric_scale_verified': False,
        'up_axis_verified': aligned_floor_plane is not None,
    }
    scene_state.volume_report = volume_report
    capture = {}
    scene_state.capture = capture
    if not np.allclose(alignment_matrix, np.eye(4)):
        alignment = torch.as_tensor(
            alignment_matrix,
            dtype=cams2world.dtype,
            device=cams2world.device,
        )
        cams2world = alignment @ cams2world

    return _convert_scene_output_to_glb(outfile, rgbimg, pts3d, msk, focals, cams2world, as_pointcloud=as_pointcloud,
                                        transparent_cams=transparent_cams, cam_size=cam_size, silent=silent,
                                        visualize_volume=visualize_volume, volume_report=volume_report,
                                        capture=capture, principal_points=principal_points,
                                        dense_depthmaps=dense_depthmaps,
                                        scene_intrinsics=to_numpy(scene.intrinsics))

def get_reconstructed_scene(outdir, gradio_delete_cache, model, retrieval_model, device, silent, image_size,
                            current_scene_state, filelist, optim_level, lr1, niter1, lr2, niter2, min_conf_thr,
                            matching_conf_thr, as_pointcloud, dino_fusion, clean_depth, transparent_cams, cam_size,
                            scenegraph_type, winsize, win_cyclic, refid, TSDF_thresh, shared_intrinsics,
                            skip_segmentation=False, capture_only=False, single_target_mode=False, **kw):
    """
    Complete reconstruction and algorithm core startup pipeline:
    1. Load photos, set up image pair strategy (Scenegraph pairs)
    2. If Retrieval model is available, use Retrieval to pull closest photos together
    3. Feed into MASt3R's original Sparse Global Alignment for estimation
    4. Generate masks for target objects using Grounding DINO and SAM
    5. Finally call `get_3D_model_from_scene` to generate Mesh or point cloud
    """
    
    # Load all selected images and scale sizes
    imgs = load_images(filelist, size=image_size, verbose=not silent)
    if len(imgs) == 1:
        # For a single image, duplicate it to maintain compatibility with the system
        imgs = [imgs[0], copy.deepcopy(imgs[0])]
        imgs[1]['idx'] = 1
        filelist = [filelist[0], filelist[0] + '_2']

    # Select scene graph type, define how photos are paired
    scene_graph_params = [scenegraph_type]
    if scenegraph_type in ["swin", "logwin"]:
        scene_graph_params.append(str(winsize))
    elif scenegraph_type == "oneref":
        scene_graph_params.append(str(refid))
    elif scenegraph_type == "retrieval":
        scene_graph_params.append(str(winsize))  
        scene_graph_params.append(str(refid))  

    if scenegraph_type in ["swin", "logwin"] and not win_cyclic:
        scene_graph_params.append('noncyclic')
    scene_graph = '-'.join(scene_graph_params)

    sim_matrix = None
    if 'retrieval' in scenegraph_type:
        # Use Retrieval model to calculate similarity between all images for accurate pairing
        assert has_retrieval
        assert retrieval_model is not None
        retriever = Retriever(retrieval_model, backbone=model, device=device)
        with torch.no_grad():
            sim_matrix = retriever(filelist)
        del retriever
        torch.cuda.empty_cache()

    # Formally connect all image pairs using the selected pairing strategy
    pairs = make_pairs(imgs, scene_graph=scene_graph, prefilter=None, symmetrize=True, sim_mat=sim_matrix)
    if optim_level == 'coarse':
        niter2 = 0
        
    # Determine the directory path for cache files
    if current_scene_state is not None and \
        not current_scene_state.should_delete and \
            current_scene_state.cache_dir is not None:
        cache_dir = current_scene_state.cache_dir
    elif gradio_delete_cache:
        cache_dir = tempfile.mkdtemp(suffix='_cache', dir=outdir)
    else:
        cache_dir = os.path.join(outdir, 'cache')
    os.makedirs(cache_dir, exist_ok=True)
    
    # [Core Engine] Feed into MASt3R's sparse_global_alignment for feature tracking and triangulation matching
    scene = sparse_global_alignment(filelist, pairs, cache_dir,
                                    model, lr1=lr1, niter1=niter1, lr2=lr2, niter2=niter2, device=device,
                                    opt_depth='depth' in optim_level, shared_intrinsics=shared_intrinsics,
                                    matching_conf_thr=matching_conf_thr, **kw)
                                    
    if current_scene_state is not None and \
        not current_scene_state.should_delete and \
            current_scene_state.outfile_name is not None:
        outfile_name = current_scene_state.outfile_name
    else:
        outfile_name = tempfile.mktemp(suffix='_scene.glb', dir=outdir)

    detections_per_view = []  # list of list of {'mask', 'bbox'}
    debug_images = []
    sam_predictor = None
    if skip_segmentation:
        detections_per_view = [None for _ in filelist]
        for img_path in filelist:
            actual_path = img_path[:-2] if img_path.endswith('_2') else img_path
            debug_images.append(Image.open(actual_path).convert('RGB'))
        segmentation_mode = 'skipped'
    else:
        # === Load DINO model once, reuse for all views ===
        processor = AutoProcessor.from_pretrained(GROUNDING_DINO_MODEL_ID)
        grounding_model = AutoModelForZeroShotObjectDetection.from_pretrained(
            GROUNDING_DINO_MODEL_ID
        ).to(device)

        # === Load SAM model once, reuse for all views ===
        try:
            from segment_anything import sam_model_registry, SamPredictor
            sam_checkpoint = _download_sam_checkpoint()
            sam_model = sam_model_registry[SAM_MODEL_TYPE](checkpoint=sam_checkpoint)
            sam_model.to(device)
            sam_predictor = SamPredictor(sam_model)
            if not silent:
                print(f'[SAM] {SAM_MODEL_TYPE} loaded on {device}')
        except Exception as e:
            if not silent:
                print(f'[SAM] Load failed, falling back to rectangular mask: {e}')

        for img_path in filelist:
            actual_path = img_path[:-2] if img_path.endswith('_2') else img_path
            dets, debug_img = _get_all_detections(actual_path, processor, grounding_model,
                                                  sam_predictor=sam_predictor, silent=silent)

            if dets:
                detections_per_view.append(dets)
                debug_images.append(debug_img)
            else:
                detections_per_view.append(None)
                debug_images.append(debug_img)
        segmentation_mode = 'sam' if sam_predictor is not None else 'rect'

    # 向下相容 (backwards compatibility)：擷取 bbox 列表供 volume_estimator 使用（若需要的話）
    bboxes_compat = []
    for view_dets in detections_per_view:
        if view_dets is not None:
            bboxes_compat.append([d['bbox'] for d in view_dets])
        else:
            bboxes_compat.append(None)

    pointcloud_bbox = bboxes_compat[0] if bboxes_compat else None
    all_detections_per_view = detections_per_view
    selected_candidate_counts = tuple(
        len(value or ()) for value in detections_per_view
    )
    target_association = None
    if single_target_mode:
        detector_image_sizes = []
        for img_path in filelist:
            actual_path = img_path[:-2] if img_path.endswith("_2") else img_path
            with Image.open(actual_path) as image:
                detector_image_sizes.append(image.size)
        target_association = associate_cross_view_target(
            detections_per_view,
            image_sizes=detector_image_sizes,
        )
        detections_per_view = [
            list(detections) if detections else None
            for detections in target_association.selected_detections
        ]
        selected_candidate_counts = target_association.candidate_counts
    bboxes_compat = []
    for view_dets in detections_per_view:
        if view_dets is not None:
            bboxes_compat.append([d["bbox"] for d in view_dets])
        else:
            bboxes_compat.append(None)
    pointcloud_bbox = bboxes_compat[0] if bboxes_compat else None
    scene_state = SparseGAState(scene, gradio_delete_cache, cache_dir, outfile_name,
                                 pointcloud_bbox,
                                 bboxes=bboxes_compat,        # 相容舊格式 (old format)
                                 detections=detections_per_view)  # 🆕 mask 格式
    scene_state.segmentation_mode = segmentation_mode
    scene_state.all_detections = all_detections_per_view
    scene_state.selected_candidate_counts = selected_candidate_counts
    scene_state.target_association = (
        target_association.to_dict()
        if target_association is not None
        else None
    )
    scene_state.single_target_mode = bool(single_target_mode)

    if capture_only:
        pts3d, dense_depthmaps, confs = to_numpy(
            scene.get_dense_pts3d(clean_depth=False)
        )
        scene_state.capture = {
            "points": np.concatenate(
                [np.asarray(points).reshape(-1, 3)[::8] for points in pts3d]
            ),
            "camera_centers": to_numpy(scene.get_im_poses())[:, :3, 3],
            "camera_poses": to_numpy(scene.get_im_poses()),
            "camera_rotations": to_numpy(scene.get_im_poses())[:, :3, :3],
            "focals": to_numpy(scene.get_focals()),
            "principal_points": to_numpy(scene.get_principal_points()),
            "depthmaps": np.asarray(dense_depthmaps),
            "intrinsics": to_numpy(scene.intrinsics),
        }
        return scene_state, None, debug_images
    
    outfile = get_3D_model_from_scene(
        silent,
        scene_state,
        min_conf_thr,
        as_pointcloud,
        dino_fusion,
        clean_depth,
        transparent_cams,
        cam_size,
        TSDF_thresh,
        single_target_mode=single_target_mode,
    )
    
    return scene_state, outfile, debug_images

def set_scenegraph_options(inputfiles, win_cyclic, refid, scenegraph_type):
    num_files = len(inputfiles) if inputfiles is not None else 1
    max_winsize, min_winsize = 1, 1
    win_cyclic_old_val = win_cyclic

    winsize = gradio.Slider(visible=False)
    win_cyclic = gradio.Checkbox(visible=False)
    graph_opt = gradio.Column(visible=False)
    refid = gradio.Slider(visible=False)

    if scenegraph_type in ["swin", "logwin"]:
        if scenegraph_type == "swin":
            if win_cyclic_old_val:
                max_winsize = max(1, math.ceil((num_files - 1) / 2))
            else:
                max_winsize = num_files - 1
        else:
            if win_cyclic_old_val:
                half_size = math.ceil((num_files - 1) / 2)
                max_winsize = max(1, math.ceil(math.log(half_size, 2)))
            else:
                max_winsize = max(1, math.ceil(math.log(num_files, 2)))

        winsize = gradio.Slider(label="Scene Graph: Window Size", value=max_winsize,
                                minimum=min_winsize, maximum=max_winsize, step=1, visible=True)
        win_cyclic = gradio.Checkbox(value=win_cyclic_old_val, label="Cyclic sequence", visible=True)
        graph_opt = gradio.Column(visible=True)
        refid = gradio.Slider(visible=False)

    elif scenegraph_type == "retrieval":
        graph_opt = gradio.Column(visible=True)
        winsize = gradio.Slider(label="Retrieval: Num. key images", value=min(20, num_files),
                                minimum=0, maximum=num_files, step=1, visible=True)
        win_cyclic = gradio.Checkbox(visible=False)
        refid = gradio.Slider(label="Retrieval: Num neighbors", value=min(num_files - 1, 10), minimum=1,
                              maximum=num_files - 1, step=1, visible=True)

    elif scenegraph_type == "oneref":
        graph_opt = gradio.Column(visible=True)
        winsize = gradio.Slider(visible=False)
        win_cyclic = gradio.Checkbox(visible=False)
        refid = gradio.Slider(label="Scene Graph: Id", value=0, minimum=0,
                              maximum=num_files - 1, step=1, visible=True)

    return graph_opt, winsize, win_cyclic, refid

def main_demo(tmpdirname, model, retrieval_model, device, image_size, server_name, server_port, silent=False,
              share=False, gradio_delete_cache=False):
    """
    建立並啟動 Gradio Web 介面。設定了各個輸入區塊、下拉式選單與按鈕綁定邏輯。
    """
    if not silent:
        print('Outputing stuff in', tmpdirname)

    # 偏函數(Partial)綁定，把一些非 UI 輸入的固定參數先存進去，避免 UI 回呼時重複指定
    recon_fun = functools.partial(get_reconstructed_scene, tmpdirname, gradio_delete_cache, model,
                                  retrieval_model, device, silent, image_size)
    model_from_scene_fun = functools.partial(get_3D_model_from_scene, silent)

    # 以下定義圖形對映的選項有：「全互相對映」、「滑動視窗配對」、「對映單張參考圖」
    available_scenegraph_type = [("complete: all possible image pairs", "complete"),
                                 ("swin: sliding window", "swin"),
                                 ("logwin: sliding window with long range", "logwin"),
                                 ("oneref: match one image with all", "oneref")]
    if retrieval_model is not None:
        available_scenegraph_type.insert(1, ("retrieval: connect views based on similarity", "retrieval"))

    def get_context(delete_cache):
        css = """.gradio-container {margin: 0 !important; min-width: 100%};"""
        title = "MASt3R-Reconstruction-with-DINO-Background-Filter-and-Voxelization"
        if delete_cache:
            return gradio.Blocks(css=css, title=title, delete_cache=(delete_cache, delete_cache))
        else:
            return gradio.Blocks(css=css, title="MASt3R-Reconstruction-with-DINO-Background-Filter-and-Voxelization")

    with get_context(gradio_delete_cache) as demo:
        scene = gradio.State(None)
        gradio.Markdown("# NovaSense 3DC\n3D Reconstruction with DINO Background Filtering")
        with gradio.Column():
            inputfiles = gradio.File(file_count="multiple")

            gradio.Markdown("### Reconstruction Settings")
            with gradio.Row():
                with gradio.Column():
                    with gradio.Row():
                        lr1 = gradio.Slider(label="Coarse LR", value=0.07, minimum=0.01, maximum=0.2, step=0.01)
                        niter1 = gradio.Slider(value=300, minimum=0, maximum=1000, step=1,
                                               label="Iterations", info="For coarse alignment")
                        lr2 = gradio.Slider(label="Fine LR", value=0.01, minimum=0.005, maximum=0.05, step=0.001)
                        niter2 = gradio.Slider(value=300, minimum=0, maximum=1000, step=1,
                                               label="Iterations", info="For refinement")
                        optim_level = gradio.Dropdown(["coarse", "refine", "refine+depth"],
                                                      value='refine+depth', label="OptLevel",
                                                      info="Optimization level")
                    with gradio.Row():
                        matching_conf_thr = gradio.Slider(label="Matching Confidence Thr", value=0.,
                                                          minimum=0., maximum=30., step=0.1,
                                                          info="Before Fallback to Regr3D!")
                        shared_intrinsics = gradio.Checkbox(value=False, label="Shared intrinsics",
                                                            info="Only optimize one set of intrinsics for all views")
                        scenegraph_type = gradio.Dropdown(available_scenegraph_type,
                                                          value='complete', label="Scenegraph",
                                                          info="Define how to make pairs",
                                                          interactive=True)
                        with gradio.Column(visible=False) as graph_opt:
                            winsize = gradio.Slider(label="Scene Graph: Window Size", value=1,
                                                    minimum=1, maximum=1, step=1)
                            win_cyclic = gradio.Checkbox(value=False, label="Cyclic sequence")
                            refid = gradio.Slider(label="Scene Graph: Id", value=0,
                                                  minimum=0, maximum=0, step=1, visible=False)

            run_btn = gradio.Button("Run Reconstruction")

            gradio.Markdown("### Visualization Settings")
            with gradio.Row():
                min_conf_thr = gradio.Slider(label="min_conf_thr", value=1.5, minimum=0.0, maximum=10, step=0.1)
                cam_size = gradio.Slider(label="cam_size", value=0.2, minimum=0.001, maximum=1.0, step=0.001)
                TSDF_thresh = gradio.Slider(label="TSDF Threshold", value=0., minimum=0., maximum=1., step=0.01)
            with gradio.Row():
                as_pointcloud = gradio.Checkbox(value=True, label="As pointcloud")
                dino_fusion = gradio.Checkbox(value=False, label="DINO Fusion (Filter Background)")
                clean_depth = gradio.Checkbox(value=True, label="Clean-up depthmaps")
                transparent_cams = gradio.Checkbox(value=False, label="Transparent cameras")
            btn_volume = gradio.Button("Calculate Volume (Elevation Map)")
            volume_output = gradio.Textbox(label="Volume Results", interactive=False)

    # === 設定輸出視覺區塊 ===
            outmodel = gradio.Model3D()
            # Gallery 用來顯示 DINO 和 SAM 切出的 2D 遮罩圖
            dino_gallery = gradio.Gallery(label="DINO + SAM 2D Mask", columns=3, object_fit="contain", interactive=False)
            
            # === 事件綁定 (Events logic) ===
            # 當改變配對策略 (Scenegraph options) 時更動滑桿及選項顯示
            scenegraph_type.change(set_scenegraph_options,
                                   inputs=[inputfiles, win_cyclic, refid, scenegraph_type],
                                   outputs=[graph_opt, winsize, win_cyclic, refid])
            inputfiles.change(set_scenegraph_options,
                              inputs=[inputfiles, win_cyclic, refid, scenegraph_type],
                              outputs=[graph_opt, winsize, win_cyclic, refid])
            win_cyclic.change(set_scenegraph_options,
                              inputs=[inputfiles, win_cyclic, refid, scenegraph_type],
                              outputs=[graph_opt, winsize, win_cyclic, refid])

            # 按下 "Run" 按鈕時，觸發完整的 `recon_fun` (也就是 `get_reconstructed_scene`)，負責主線所有的測量以及生成
            run_btn.click(fn=recon_fun,
                          inputs=[scene, inputfiles, optim_level, lr1, niter1, lr2, niter2, min_conf_thr, matching_conf_thr,
                                  as_pointcloud, dino_fusion, clean_depth, transparent_cams, cam_size,
                                  scenegraph_type, winsize, win_cyclic, refid, TSDF_thresh, shared_intrinsics],
                          outputs=[scene, outmodel, dino_gallery])

            # Add the click event for volume calculation
            def on_calc_volume(scene_state, min_conf, as_pc, dino, clean, transp, cam_sz, tsdf):
                if scene_state is None:
                    return None, "No scene found. Please run reconstruction first."
                
                # Here we force visualize_volume=True
                outfile = get_3D_model_from_scene(
                    silent, scene_state, min_conf, as_pc, dino, clean, transp, cam_sz, tsdf, visualize_volume=True
                )
                report = getattr(scene_state, 'volume_report', None) or {}
                if report.get('status') != 'success':
                    return outfile, (
                        "Volume visualization requested, but no valid elevation estimate was produced. "
                        "Check the log for camera, mask, or point-cloud failures."
                    )
                up_status = 'verified from fitted floor' if report.get('up_axis_verified') else 'UNVERIFIED'
                return outfile, (
                    f"Elevation volume: {report['volume_system_units_cubed']:.6f} system-units^3. "
                    f"Up axis: {up_status}. Metric scale: not calibrated. "
                    "This is the elevation baseline, not a finalized metric volume."
                )

            btn_volume.click(fn=on_calc_volume,
                             inputs=[scene, min_conf_thr, as_pointcloud, dino_fusion, clean_depth, transparent_cams, cam_size, TSDF_thresh],
                             outputs=[outmodel, volume_output])

            # 其他的 Slider 和選項如果更動，只要不重新生對齊資料，只需跑一次後處理的 `model_from_scene_fun` 渲染即可 
            # 注意：下面的 slider 回調函數只返回 outmodel，所以 Gallery 不會受影響而報錯
            min_conf_thr.release(fn=model_from_scene_fun,
                                 inputs=[scene, min_conf_thr, as_pointcloud, dino_fusion,
                                         clean_depth, transparent_cams, cam_size, TSDF_thresh],
                                 outputs=outmodel)
            cam_size.change(fn=model_from_scene_fun,
                            inputs=[scene, min_conf_thr, as_pointcloud, dino_fusion,
                                    clean_depth, transparent_cams, cam_size, TSDF_thresh],
                            outputs=outmodel)
            TSDF_thresh.change(fn=model_from_scene_fun,
                               inputs=[scene, min_conf_thr, as_pointcloud, dino_fusion,
                                       clean_depth, transparent_cams, cam_size, TSDF_thresh],
                               outputs=outmodel)
            as_pointcloud.change(fn=model_from_scene_fun,
                                 inputs=[scene, min_conf_thr, as_pointcloud, dino_fusion,
                                         clean_depth, transparent_cams, cam_size, TSDF_thresh],
                                 outputs=outmodel)
            dino_fusion.change(fn=model_from_scene_fun,
                            inputs=[scene, min_conf_thr, as_pointcloud, dino_fusion,
                                    clean_depth, transparent_cams, cam_size, TSDF_thresh],
                            outputs=outmodel)
            clean_depth.change(fn=model_from_scene_fun,
                               inputs=[scene, min_conf_thr, as_pointcloud, dino_fusion,
                                       clean_depth, transparent_cams, cam_size, TSDF_thresh],
                               outputs=outmodel)
            transparent_cams.change(model_from_scene_fun,
                                    inputs=[scene, min_conf_thr, as_pointcloud, dino_fusion,
                                            clean_depth, transparent_cams, cam_size, TSDF_thresh],
                                    outputs=outmodel)
    demo.launch(share=share, server_name=server_name, server_port=server_port)


if __name__ == '__main__':
    import argparse
    import os
    import tempfile

    parser = argparse.ArgumentParser(description='NovaSense 3DC Demo')
    parser.add_argument('--model', type=str,
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                            '..', 'checkpoints',
                                            'MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth'),
                        help='Path to MASt3R model checkpoint')
    parser.add_argument('--retrieval_model', type=str, default=None,
                        help='Path to retrieval model (optional)')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to run on (cuda/cpu)')
    parser.add_argument('--image_size', type=int, default=512,
                        help='Input image size')
    parser.add_argument('--server_name', type=str, default='0.0.0.0',
                        help='Server name for Gradio')
    parser.add_argument('--server_port', type=int, default=7860,
                        help='Server port for Gradio')
    parser.add_argument('--silent', action='store_true',
                        help='Silent mode')
    parser.add_argument('--share', action='store_true',
                        help='Create public Gradio share link')
    parser.add_argument('--gradio_delete_cache', type=int, default=0,
                        help='Delete Gradio cache (0=no, 1=yes)')
    parser.add_argument('--tmpdirname', type=str, default=None,
                        help='Temporary directory for outputs (default: auto)')
    args = parser.parse_args()

    if args.tmpdirname is None:
        tmpdirname = tempfile.mkdtemp()
    else:
        tmpdirname = args.tmpdirname
        os.makedirs(tmpdirname, exist_ok=True)

    main_demo(
        tmpdirname=tmpdirname,
        model=args.model,
        retrieval_model=args.retrieval_model,
        device=args.device,
        image_size=args.image_size,
        server_name=args.server_name,
        server_port=args.server_port,
        silent=args.silent,
        share=args.share,
        gradio_delete_cache=args.gradio_delete_cache,
    )
