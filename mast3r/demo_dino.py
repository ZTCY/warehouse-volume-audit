#!/usr/bin/env python3
# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).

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
# 確保 cv2 導入在頂層
import cv2 
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from mast3r.cloud_opt.sparse_ga import sparse_global_alignment
from mast3r.cloud_opt.tsdf_optimizer import TSDFPostProcess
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
    def __init__(self, sparse_ga, should_delete=False, cache_dir=None, outfile_name=None, pointcloud_bbox=None, bboxes=None):
        self.sparse_ga = sparse_ga
        self.cache_dir = cache_dir
        self.outfile_name = outfile_name
        self.should_delete = should_delete
        self.pointcloud_bbox = pointcloud_bbox
        self.bboxes = bboxes

    def __del__(self):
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
                        help='age/frequency at which gradio removes the file. If >0, matching cache is purged')
    parser.add_argument('--retrieval_model', default=None, type=str, help="retrieval_model to be loaded")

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

def _get_best_box_xyxy(image1_path, silent=False):
    image = Image.open(image1_path).convert('RGB')
    processor = AutoProcessor.from_pretrained(GROUNDING_DINO_MODEL_ID)
    grounding_model = AutoModelForZeroShotObjectDetection.from_pretrained(GROUNDING_DINO_MODEL_ID)

    inputs = processor(images=image, text=GROUNDING_DINO_TEXT_PROMPT, return_tensors='pt')
    with torch.no_grad():
        outputs = grounding_model(**inputs)

    results = processor.post_process_grounded_object_detection(
        outputs, inputs.input_ids, threshold=GROUNDING_DINO_BOX_THRESHOLD,
        text_threshold=GROUNDING_DINO_TEXT_THRESHOLD, target_sizes=[image.size[::-1]],
    )

    if not results or results[0].get('boxes') is None or len(results[0].get('boxes')) == 0:
        if not silent: print(f'Grounding DINO found no boxes for {image1_path}')
        return None, image # 返回沒有框的原圖 (PIL 格式)

    result = results[0]
    boxes = result.get('boxes')
    scores = result.get('scores')
    scores_np = scores.detach().cpu().numpy()
    best_idx = int(np.argmax(scores_np))
    best_box = boxes[best_idx].detach().cpu().numpy()
    x_min, y_min, x_max, y_max = [int(v) for v in best_box]

    # === 畫紅框 ===
    img_np = np.array(image)
    cv2.rectangle(img_np, (x_min, y_min), (x_max, y_max), (255, 0, 0), 5)
    # 將 Numpy Array 轉回 PIL Image 格式，確保 Gradio Gallery 百分之百能解析
    debug_img = Image.fromarray(img_np)

    if not silent:
        print(f'Grounding DINO best bbox for {image1_path}: {[x_min, y_min, x_max, y_max]}')
    
    return (x_min, y_min, x_max, y_max), debug_img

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
                                 transparent_cams=False, silent=False):
    assert len(pts3d) == len(mask) <= len(imgs) <= len(cams2world) == len(focals)
    pts3d = to_numpy(pts3d)
    imgs = to_numpy(imgs)
    focals = to_numpy(focals)
    cams2world = to_numpy(cams2world)

    scene = trimesh.Scene()

    # full pointcloud
    if as_pointcloud:
        pts = np.concatenate([p[m.ravel()] for p, m in zip(pts3d, mask)]).reshape(-1, 3)
        col = np.concatenate([p[m] for p, m in zip(imgs, mask)]).reshape(-1, 3)
        valid_msk = np.isfinite(pts.sum(axis=1))
        pct = trimesh.PointCloud(pts[valid_msk], colors=col[valid_msk])
        scene.add_geometry(pct)
    else:
        meshes = []
        for i in range(len(imgs)):
            pts3d_i = pts3d[i].reshape(imgs[i].shape)
            msk_i = mask[i] & np.isfinite(pts3d_i.sum(axis=-1))
            meshes.append(pts3d_to_trimesh(imgs[i], pts3d_i, msk_i))
        mesh = trimesh.Trimesh(**cat_meshes(meshes))
        scene.add_geometry(mesh)

    # add each camera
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

def fusion(scene, bboxes):
    res = copy.deepcopy(scene)
    for i in range(len(res.imgs)):
        h, w = res.imgs[i].shape[:2]
        # 1. 取得這張 2D 原圖背景遮罩（一個二維的 Boolean 矩陣，預設全為背景 = True）
        bg_mask = np.ones((h, w), dtype=bool)
        
        bbox = bboxes[i] if (bboxes and i < len(bboxes)) else None
        if bbox is not None:
            x_min, y_min, x_max, y_max = bbox
            x_min, x_max = max(0, min(w, x_min)), max(0, min(w, x_max))
            y_min, y_max = max(0, min(h, y_min)), max(0, min(h, y_max))
            # 框內設為前景 (False)
            bg_mask[y_min:y_max, x_min:x_max] = False
            
        # 2. 將 3D 點雲地圖對應像素的「置信度 (Confidence)」直接歸零！
        if hasattr(res, 'im_conf'):
            conf = res.im_conf[i]
            if isinstance(conf, torch.Tensor):
                mask_tensor = torch.from_numpy(bg_mask).to(conf.device)
                # 使用 copy 就已經是獨立物件，這裡直接 inplace 修改
                conf[mask_tensor] = 0
                res.im_conf[i] = conf
            else:
                conf[bg_mask] = 0
                res.im_conf[i] = conf
        
        # 3. 也需要將回傳的 confidence list 給歸零 (如果有的話)
        if hasattr(res, 'conf') and res.conf is not None:
            conf_flat = res.conf[i]
            if isinstance(conf_flat, torch.Tensor):
                mask_tensor_flat = torch.from_numpy(bg_mask.ravel()).to(conf_flat.device)
                conf_flat[mask_tensor_flat] = 0
                res.conf[i] = conf_flat
            else:
                conf_flat[bg_mask.ravel()] = 0
                res.conf[i] = conf_flat

    return res

def get_3D_model_from_scene(silent, scene_state, min_conf_thr=2, as_pointcloud=False, dino_fusion=False,
                            clean_depth=False, transparent_cams=False, cam_size=0.05, TSDF_thresh=0):
    if scene_state is None:
        return None
    outfile = scene_state.outfile_name
    if outfile is None:
        return None

    scene = scene_state.sparse_ga
        
    rgbimg = scene.imgs
    focals = scene.get_focals().cpu()
    cams2world = scene.get_im_poses().cpu()

    # 1. Extract the aligned dense points and confidences WITHOUT modifying the scene object
    if TSDF_thresh > 0:
        tsdf = TSDFPostProcess(scene, TSDF_thresh=TSDF_thresh)
        pts3d, _, confs = to_numpy(tsdf.get_dense_pts3d(clean_depth=clean_depth))
    else:
        pts3d, _, confs = to_numpy(scene.get_dense_pts3d(clean_depth=clean_depth))

    # 2. Apply Soft Attenuation based on DINO bounding boxes
    if dino_fusion and scene_state.bboxes:
        attenuation_factor = 0.1  # Softly suppress background instead of hard zeroing
        for i in range(len(confs)):
            bbox = scene_state.bboxes[i] if i < len(scene_state.bboxes) else None
            
            if bbox is not None:
                x_min, y_min, x_max, y_max = bbox
                h, w = confs[i].shape
                
                # Boundary safety
                x_min, x_max = max(0, min(w, x_min)), max(0, min(w, x_max))
                y_min, y_max = max(0, min(h, y_min)), max(0, min(h, y_max))
                
                # Create an attenuated copy of the confidence map
                attenuated_conf = confs[i] * attenuation_factor
                
                # Restore original high confidence ONLY inside the bounding box
                attenuated_conf[y_min:y_max, x_min:x_max] = confs[i][y_min:y_max, x_min:x_max]
                
                confs[i] = attenuated_conf
            else:
                # If no bbox found, attenuate the entire image
                confs[i] = confs[i] * attenuation_factor

    # 3. Create the final mask using the default MASt3R thresholding logic
    # Background confidences are now 10% of their original value, likely falling below min_conf_thr
    msk = to_numpy([c > min_conf_thr for c in confs])

    return _convert_scene_output_to_glb(outfile, rgbimg, pts3d, msk, focals, cams2world, as_pointcloud=as_pointcloud,
                                        transparent_cams=transparent_cams, cam_size=cam_size, silent=silent)

def get_reconstructed_scene(outdir, gradio_delete_cache, model, retrieval_model, device, silent, image_size,
                            current_scene_state, filelist, optim_level, lr1, niter1, lr2, niter2, min_conf_thr,
                            matching_conf_thr, as_pointcloud, dino_fusion, clean_depth, transparent_cams, cam_size,
                            scenegraph_type, winsize, win_cyclic, refid, TSDF_thresh, shared_intrinsics, **kw):
    imgs = load_images(filelist, size=image_size, verbose=not silent)
    if len(imgs) == 1:
        imgs = [imgs[0], copy.deepcopy(imgs[0])]
        imgs[1]['idx'] = 1
        filelist = [filelist[0], filelist[0] + '_2']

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
        assert has_retrieval
        assert retrieval_model is not None
        retriever = Retriever(retrieval_model, backbone=model, device=device)
        with torch.no_grad():
            sim_matrix = retriever(filelist)
        del retriever
        torch.cuda.empty_cache()

    pairs = make_pairs(imgs, scene_graph=scene_graph, prefilter=None, symmetrize=True, sim_mat=sim_matrix)
    if optim_level == 'coarse':
        niter2 = 0
        
    if current_scene_state is not None and \
        not current_scene_state.should_delete and \
            current_scene_state.cache_dir is not None:
        cache_dir = current_scene_state.cache_dir
    elif gradio_delete_cache:
        cache_dir = tempfile.mkdtemp(suffix='_cache', dir=outdir)
    else:
        cache_dir = os.path.join(outdir, 'cache')
    os.makedirs(cache_dir, exist_ok=True)
    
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

    # === 新增：預計算並收集所有視角的 DINO 預測結果 ===
    bboxes = []
    debug_images = []
    
    for img_path in filelist:
        actual_path = img_path[:-2] if img_path.endswith('_2') else img_path
        bbox_result = _get_best_box_xyxy(actual_path, silent=silent)
        
        if bbox_result[0] is not None:
            box, debug_img = bbox_result
            bboxes.append(box)
            debug_images.append(debug_img)
        else:
            bboxes.append(None)
            debug_images.append(bbox_result[1])

    pointcloud_bbox = bboxes[0] if bboxes else None
    scene_state = SparseGAState(scene, gradio_delete_cache, cache_dir, outfile_name, pointcloud_bbox, bboxes=bboxes)
    
    outfile = get_3D_model_from_scene(silent, scene_state, min_conf_thr, as_pointcloud, dino_fusion,
                                      clean_depth, transparent_cams, cam_size, TSDF_thresh)
    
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
    if not silent:
        print('Outputing stuff in', tmpdirname)

    recon_fun = functools.partial(get_reconstructed_scene, tmpdirname, gradio_delete_cache, model,
                                  retrieval_model, device, silent, image_size)
    model_from_scene_fun = functools.partial(get_3D_model_from_scene, silent)

    available_scenegraph_type = [("complete: all possible image pairs", "complete"),
                                 ("swin: sliding window", "swin"),
                                 ("logwin: sliding window with long range", "logwin"),
                                 ("oneref: match one image with all", "oneref")]
    if retrieval_model is not None:
        available_scenegraph_type.insert(1, ("retrieval: connect views based on similarity", "retrieval"))

    def get_context(delete_cache):
        css = """.gradio-container {margin: 0 !important; min-width: 100%};"""
        title = "MASt3R Demo"
        if delete_cache:
            return gradio.Blocks(css=css, title=title, delete_cache=(delete_cache, delete_cache))
        else:
            return gradio.Blocks(css=css, title="MASt3R Demo")  

    with get_context(gradio_delete_cache) as demo:
        scene = gradio.State(None)
        gradio.HTML('<h2 style="text-align: center;">MASt3R Demo</h2>')
        with gradio.Column():
            inputfiles = gradio.File(file_count="multiple")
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

            run_btn = gradio.Button("Run")

            with gradio.Row():
                min_conf_thr = gradio.Slider(label="min_conf_thr", value=1.5, minimum=0.0, maximum=10, step=0.1)
                cam_size = gradio.Slider(label="cam_size", value=0.2, minimum=0.001, maximum=1.0, step=0.001)
                TSDF_thresh = gradio.Slider(label="TSDF Threshold", value=0., minimum=0., maximum=1., step=0.01)
            with gradio.Row():
                as_pointcloud = gradio.Checkbox(value=True, label="As pointcloud")
                dino_fusion = gradio.Checkbox(value=False, label="DINO Fusion (Filter Background)")
                clean_depth = gradio.Checkbox(value=True, label="Clean-up depthmaps")
                transparent_cams = gradio.Checkbox(value=False, label="Transparent cameras")

            outmodel = gradio.Model3D()
            # Gallery 已修改為 interactive=False 且不允許上傳
            dino_gallery = gradio.Gallery(label="DINO 2D Bounding Boxes", columns=3, object_fit="contain", interactive=False)
            
            # events
            scenegraph_type.change(set_scenegraph_options,
                                   inputs=[inputfiles, win_cyclic, refid, scenegraph_type],
                                   outputs=[graph_opt, winsize, win_cyclic, refid])
            inputfiles.change(set_scenegraph_options,
                              inputs=[inputfiles, win_cyclic, refid, scenegraph_type],
                              outputs=[graph_opt, winsize, win_cyclic, refid])
            win_cyclic.change(set_scenegraph_options,
                              inputs=[inputfiles, win_cyclic, refid, scenegraph_type],
                              outputs=[graph_opt, winsize, win_cyclic, refid])
            run_btn.click(fn=recon_fun,
                          inputs=[scene, inputfiles, optim_level, lr1, niter1, lr2, niter2, min_conf_thr, matching_conf_thr,
                                  as_pointcloud, dino_fusion, clean_depth, transparent_cams, cam_size,
                                  scenegraph_type, winsize, win_cyclic, refid, TSDF_thresh, shared_intrinsics],
                          outputs=[scene, outmodel, dino_gallery])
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