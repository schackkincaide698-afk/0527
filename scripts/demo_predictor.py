"""Demo script for standalone Predictor inference and visualization."""
import os

import cv2
import yaml
import numpy as np
import torch
from PIL import Image
from transformers import (SegformerFeatureExtractor,
                          SegformerForSemanticSegmentation)

from pedgen.model.predictor_model import PredictorModel
from pedgen.utils.rot import depth_to_3d


PREDICTOR_CKPT_PATH = "experiments/predictor/with_context/ckpts/last.ckpt"
PREDICTOR_CFG_PATH = "predictor_with_context.yaml"
INIT_POS = [0.5, 0.5, 5.0]
IMAGE_PATH = "scripts/demo_input.png"
OUTPUT_PATH = "/root/autodl-tmp/PedGen/output/pred_goal_vis.png"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DEPTH_MODEL_PATH = "/root/autodl-tmp/PedGen/ZoeDepth"
SEG_MODEL_PATH = "/root/autodl-tmp/PedGen/segformer-b5-finetuned-cityscapes-1024-1024"


def build_intrinsics(width: int, height: int) -> np.ndarray:
    f = (width**2 + height**2)**0.5
    cx = 0.5 * width
    cy = 0.5 * height
    intrinsics = np.eye(3, dtype=np.float32)
    intrinsics[0, 0] = f
    intrinsics[1, 1] = f
    intrinsics[0, 2] = cx
    intrinsics[1, 2] = cy
    return intrinsics


def project_points(points_xyz: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    z = np.clip(points_xyz[:, 2], 1e-4, None)
    u = intrinsics[0, 0] * points_xyz[:, 0] / z + intrinsics[0, 2]
    v = intrinsics[1, 1] * points_xyz[:, 1] / z + intrinsics[1, 2]
    return np.stack([u, v], axis=-1)


def build_scene_tokens(depth_3d, grid_size, scene_voxel_points, scene_token_points):
    points = depth_3d.reshape(-1, 4)
    valid = torch.isfinite(points).all(dim=-1)
    valid = valid & (points[:, 2] > 1e-5)
    points = points[valid]
    if points.shape[0] == 0:
        return torch.zeros((scene_token_points, 4), dtype=torch.float32)

    grid_size = torch.tensor(grid_size, dtype=torch.float32)
    voxel_points = torch.tensor(scene_voxel_points, dtype=torch.float32)
    voxel_size = torch.tensor([
        (grid_size[1] - grid_size[0]) / voxel_points[0],
        (grid_size[3] - grid_size[2]) / voxel_points[1],
        (grid_size[5] - grid_size[4]) / voxel_points[2],
    ],
                              dtype=torch.float32)
    grid_lower_bound = torch.tensor([grid_size[0], grid_size[2], grid_size[4]],
                                    dtype=torch.float32)
    grid_mask = ((points[:, 0] >= grid_size[0]) & (points[:, 0] < grid_size[1])
                 & (points[:, 1] >= grid_size[2])
                 & (points[:, 1] < grid_size[3]) & (points[:, 2] >= grid_size[4])
                 & (points[:, 2] < grid_size[5]))
    points = points[grid_mask]
    if points.shape[0] == 0:
        points = torch.zeros((1, 4), dtype=torch.float32)

    indices = ((points[:, :3] - grid_lower_bound.unsqueeze(0)) /
               voxel_size.unsqueeze(0)).floor().long()
    indices[:, 0] = indices[:, 0].clamp(0, int(scene_voxel_points[0]) - 1)
    indices[:, 1] = indices[:, 1].clamp(0, int(scene_voxel_points[1]) - 1)
    indices[:, 2] = indices[:, 2].clamp(0, int(scene_voxel_points[2]) - 1)
    voxel_hash = (
        indices[:, 0] * int(scene_voxel_points[1] * scene_voxel_points[2]) +
        indices[:, 1] * int(scene_voxel_points[2]) + indices[:, 2])

    unique_hash, inverse = torch.unique(voxel_hash,
                                        sorted=False,
                                        return_inverse=True)
    num_voxels = unique_hash.shape[0]

    xyz_sum = torch.zeros((num_voxels, 3), dtype=torch.float32)
    xyz_sum.index_add_(0, inverse, points[:, :3])
    counts = torch.bincount(inverse,
                            minlength=num_voxels).float().unsqueeze(-1).clamp(
                                min=1.0)
    xyz_mean = xyz_sum / counts

    semantic_idx = points[:, 3].long().clamp(min=0, max=18)
    semantic_count = torch.zeros((num_voxels, 19), dtype=torch.float32)
    semantic_count.index_put_((inverse, semantic_idx),
                              torch.ones_like(semantic_idx, dtype=torch.float32),
                              accumulate=True)
    semantic_mode = torch.argmax(semantic_count, dim=-1).float().unsqueeze(-1)
    scene_tokens = torch.cat([xyz_mean, semantic_mode], dim=-1)

    if scene_tokens.shape[0] > scene_token_points:
        distances = torch.norm(scene_tokens[:, :3], dim=-1)
        topk_idx = torch.topk(distances,
                              k=scene_token_points,
                              largest=False).indices
        scene_tokens = scene_tokens[topk_idx]
    elif scene_tokens.shape[0] < scene_token_points:
        pad_num = scene_token_points - scene_tokens.shape[0]
        pad_tokens = scene_tokens[:1].repeat(pad_num, 1)
        scene_tokens = torch.cat([scene_tokens, pad_tokens], dim=0)
    return scene_tokens


def main():
    output_dir = os.path.dirname(OUTPUT_PATH)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    with open(PREDICTOR_CFG_PATH, "r") as f:
        predictor_cfg = yaml.safe_load(f)

    predictor_model_conf = predictor_cfg["model"]
    grid_size = predictor_cfg["data"]["grid_size"]
    scene_voxel_points = predictor_cfg["data"].get("scene_voxel_points", [16, 12, 16])
    scene_token_points = predictor_cfg["data"].get("scene_token_points", 1024)

    image = Image.open(IMAGE_PATH).convert("RGB")

    # repo = "isl-org/ZoeDepth"
    # model_zoe_nk = torch.hub.load(repo, "ZoeD_NK",
    #                               pretrained=True).to(DEVICE).eval()
    # depth = model_zoe_nk.infer_pil(image)
    # depth = depth.astype(np.float32)

    # image_processor = SegformerFeatureExtractor.from_pretrained(
    #     "nvidia/segformer-b5-finetuned-cityscapes-1024-1024")
    # model_seg = SegformerForSemanticSegmentation.from_pretrained(
    #     "nvidia/segformer-b5-finetuned-cityscapes-1024-1024").to(DEVICE)
    model_zoe_nk = torch.hub.load(
        DEPTH_MODEL_PATH,
        "ZoeD_NK",
        source="local",
        pretrained=True,
        ).to(DEVICE).eval()
    depth = model_zoe_nk.infer_pil(image)
    depth = depth.astype(np.float32)

    image_processor = SegformerFeatureExtractor.from_pretrained(
        SEG_MODEL_PATH,
        local_files_only=True,
    )
    model_seg = SegformerForSemanticSegmentation.from_pretrained(
        SEG_MODEL_PATH,
        local_files_only=True,
    ).to(DEVICE).eval()

    inputs = image_processor(images=image, return_tensors="pt").to(DEVICE)
    pred = model_seg(**inputs)
    logits = pred.logits
    logits = torch.nn.functional.interpolate(
        logits,
        size=image.size[::-1],
        mode="bilinear",
        align_corners=False)
    segmentation = logits.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
    segmentation = segmentation.astype(np.float32)

    intrinsics = build_intrinsics(image.size[0], image.size[1])
    tt = lambda x: torch.from_numpy(x).float()
    depth_3d_predictor = depth_to_3d(depth, intrinsics)
    depth_3d_predictor = tt(depth_3d_predictor)
    semantic_raw = tt(segmentation).unsqueeze(-1)
    depth_3d_predictor = torch.cat([depth_3d_predictor, semantic_raw], dim=-1)
    scene_tokens = build_scene_tokens(depth_3d_predictor, grid_size,
                                      scene_voxel_points, scene_token_points)

    predictor_batch = {
        "scene_tokens": scene_tokens.unsqueeze(0).to(DEVICE),
        "gt_init_pos": torch.Tensor(INIT_POS).unsqueeze(0).to(DEVICE),
    }

    print(f"Using predictor checkpoint: {PREDICTOR_CKPT_PATH}")
    model = PredictorModel.load_from_checkpoint(
        PREDICTOR_CKPT_PATH,
        map_location=DEVICE,
        **predictor_model_conf,
    )
    model = model.to(DEVICE)
    model.eval()

    with torch.no_grad():
        out_dict = model.eval_step(predictor_batch)

    pred_goal_rel_seq = out_dict["pred_goal_rel_seq"].detach().cpu().numpy()
    start_xyz = np.array(INIT_POS, dtype=np.float32)
    goal_pos_seq = []
    cur = start_xyz.copy()
    for rel in pred_goal_rel_seq[0]:
        cur = cur + rel.astype(np.float32)
        goal_pos_seq.append(cur.copy())
    goal_pos_seq = np.stack(goal_pos_seq, axis=0)

    bg = cv2.imread(IMAGE_PATH, cv2.IMREAD_COLOR)
    if bg is None:
        raise FileNotFoundError(f"Cannot read background image: {IMAGE_PATH}")
    h, w = bg.shape[:2]
    intrinsics = build_intrinsics(w, h)
    points_xyz = np.stack([start_xyz] + [x.copy() for x in goal_pos_seq], axis=0)
    points_xy = project_points(points_xyz, intrinsics)
    vis = bg.copy()
    for idx, p in enumerate(points_xy):
        color = (0, 255, 0) if idx == 0 else (0, 120, 255)
        cv2.circle(vis, (int(p[0]), int(p[1])), 7, color, -1)
        tag = "start" if idx == 0 else f"goal{idx}"
        cv2.putText(vis, tag, (int(p[0]) + 8, int(p[1]) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        if idx > 0:
            p0 = (int(points_xy[idx - 1][0]), int(points_xy[idx - 1][1]))
            p1 = (int(p[0]), int(p[1]))
            cv2.arrowedLine(vis, p0, p1, (255, 255, 0), 2, tipLength=0.15)
    cv2.imwrite(OUTPUT_PATH, vis)

    print("goal_pos_seq:")
    print(goal_pos_seq)
    print(f"Saved visualization to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()