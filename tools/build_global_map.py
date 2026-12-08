"""Build a single world-aligned global BEV map from multiple ScanNet frames.

Usage (from project root):
  python -m tools.build_global_map --scene_dir datasets/ScanNet/scene0000_00 \
      --device cuda --index 0 --count 10

Uses the user's pretrained ADE20K floor LR-ASPP model. Requires the existing:
  data/scannet_dataset.py
  models/lraspp.py
  tools/visualize_scannet_bev.py (register_depth_to_color)
  planning/global_mapping.py
"""
import argparse
import csv
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.scannet_dataset import ScanNetDataset
from models.lraspp import build_lraspp
from tools.visualize_scannet_bev import register_depth_to_color
from planning.global_mapping import (
    MappingConfig, transform_points, estimate_global_plane,
    fuse_global_map, colorize_costmap, draw_trajectory,
)


def parse_args():
    p = argparse.ArgumentParser(description='Fuse ScanNet RGB-D into world-aligned global BEV')
    p.add_argument('--scene_dir', '--scene-dir', required=True)
    p.add_argument('--checkpoint', default='outputs/lraspp_mobilenetv3_baseline/best.pth')
    p.add_argument('--output_dir', '--output-dir', default='outputs/evaluation/scannet_global_map')
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--index', type=int, default=0)
    p.add_argument('--count', type=int, default=10)
    p.add_argument('--frame_step', '--frame-step', type=int, default=1,
                   help='Dataset index step. Use >1 for wider camera motion')
    p.add_argument('--height', type=int, default=240)
    p.add_argument('--width', type=int, default=320)
    p.add_argument('--max_depth', '--max-depth', type=float, default=5.0)
    p.add_argument('--depth_stride', '--depth-stride', type=int, default=1)
    p.add_argument('--resolution', type=float, default=0.04)
    p.add_argument('--margin', type=float, default=0.5)
    p.add_argument('--max_cells', '--max-cells', type=int, default=2000000)
    p.add_argument('--up_axis', '--up-axis', choices=['x', 'y', 'z'], default='z')
    p.add_argument('--plane_threshold', '--plane-threshold', type=float, default=0.06)
    p.add_argument('--floor_tol', '--floor-tol', type=float, default=0.07)
    p.add_argument('--obstacle_min_height', '--obstacle-min-height', type=float, default=0.10)
    p.add_argument('--obstacle_max_height', '--obstacle-max-height', type=float, default=0.55)
    p.add_argument('--dropoff_threshold', '--dropoff-threshold', type=float, default=0.10)
    p.add_argument('--min_floor_votes', '--min-floor-votes', type=int, default=2)
    p.add_argument('--min_obstacle_votes', '--min-obstacle-votes', type=int, default=1)
    p.add_argument('--inflation_radius', '--inflation-radius', type=float, default=0.18)
    p.add_argument('--seed', type=int, default=42)
    return p.parse_args()


def resolve_path(value):
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


def load_model(checkpoint, device):
    obj = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if not isinstance(obj, dict):
        raise ValueError('Checkpoint should be a state dict or a dict containing model')
    state = obj.get('model', obj.get('state_dict', obj))
    model = build_lraspp(num_classes=2, pretrained_backbone=False)
    model.load_state_dict(state)
    return model.to(device).eval()


def collect_frames(dataset, model, device, args):
    """Return RGB-aligned metric 3D points in WORLD, floor votes, and poses."""
    indices = list(range(args.index, len(dataset), args.frame_step))[:args.count]
    if not indices:
        raise ValueError('No frames selected')
    frames = []
    floor_clouds = []
    failed = []
    for idx in tqdm(indices, desc='Projecting RGB-D frames'):
        frame_id = dataset.frames[idx][0].stem
        try:
            sample = dataset[idx]
            with torch.inference_mode():
                logits = model(sample['image'].unsqueeze(0).to(device))['out']
                predicted = logits.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
            xyz_camera = register_depth_to_color(sample, args.max_depth, args.depth_stride)
            xyz_flat = xyz_camera.reshape(-1, 3)
            valid = np.isfinite(xyz_flat).all(axis=1) & (xyz_flat[:, 2] > 0)
            if valid.sum() < 50:
                raise ValueError(f'Only {valid.sum()} depth-aligned pixels')
            T = np.asarray(sample['T_world_color'], dtype=np.float64)
            pts_world = transform_points(xyz_flat[valid], T)
            rgb = sample['rgb'].reshape(-1, 3)[valid]
            floor = (predicted.reshape(-1)[valid] == 1)
            frames.append({
                'xyz_world': pts_world, 'rgb': rgb, 'floor': floor,
                'T_world_color': T, 'frame_id': frame_id,
            })
            if floor.sum() >= 20:
                floor_clouds.append(pts_world[floor])
        except (ValueError, OSError, np.linalg.LinAlgError) as error:
            failed.append({'frame_id': frame_id, 'error': str(error)})
            print(f'  [SKIP] Frame {frame_id}: {error}')
    if not frames:
        raise ValueError('No usable frames after RGB-D registration')
    if not floor_clouds:
        raise ValueError('No predicted floor points found. Choose a scene with visible indoor floor.')
    return frames, np.concatenate(floor_clouds, axis=0), failed


def main():
    args = parse_args()
    if args.index < 0 or args.count < 1 or args.frame_step < 1:
        raise ValueError('index >= 0, count >= 1, frame_step >= 1 required')
    if args.height <= 0 or args.width <= 0 or args.depth_stride < 1 or args.max_depth <= 0:
        raise ValueError('Invalid image size / depth stride / max_depth')
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; try --device cpu')
    cfg = MappingConfig(
        resolution=args.resolution, margin=args.margin, max_cells=args.max_cells,
        min_floor_votes=args.min_floor_votes,
        min_obstacle_votes=args.min_obstacle_votes,
        floor_tol=args.floor_tol,
        obstacle_min_height=args.obstacle_min_height,
        obstacle_max_height=args.obstacle_max_height,
        dropoff_threshold=args.dropoff_threshold,
        inflation_radius=args.inflation_radius,
        up_axis=args.up_axis,
    )
    cfg.validate()
    scene_dir = resolve_path(args.scene_dir)
    dataset = ScanNetDataset(scene_dir, (args.height, args.width))
    if args.index >= len(dataset):
        raise IndexError(f'index {args.index} outside dataset length {len(dataset)}')
    model = load_model(resolve_path(args.checkpoint), torch.device(args.device))
    frames, floor_cloud, skipped = collect_frames(dataset, model, torch.device(args.device), args)
    centers = np.stack([f['T_world_color'][:3, 3] for f in frames])
    normal, d, plane_stats = estimate_global_plane(
        floor_cloud, centers, cfg, threshold=args.plane_threshold, seed=args.seed
    )
    result = fuse_global_map(frames, normal, d, cfg)
    out_dir = resolve_path(args.output_dir) / scene_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)
    grid = result['grid']
    np.save(out_dir / 'global_map.npy', grid)
    np.save(out_dir / 'global_rgb_bev.npy', result['rgb'])
    np.save(out_dir / 'floor_count.npy', result['floor_count'])
    np.save(out_dir / 'obstacle_count.npy', result['obstacle_count'])
    Image.fromarray(grid).save(out_dir / 'global_map_raw.png')
    Image.fromarray(colorize_costmap(grid)).save(out_dir / 'global_map.png')
    Image.fromarray(result['rgb']).save(out_dir / 'global_rgb_bev.png')
    trajectory_img = draw_trajectory(colorize_costmap(grid), result['trajectory'], result['bounds'])
    Image.fromarray(trajectory_img).save(out_dir / 'camera_trajectory.png')
    meta = {
        'scene': scene_dir.name,
        'frame_ids': [f['frame_id'] for f in frames],
        'skipped': skipped,
        'ground_plane_world': {'normal': normal.tolist(), 'd': float(d), **plane_stats},
        'mapping_config': asdict(cfg),
        'basis': result['basis'],
        'bounds': result['bounds'],
        'trajectory': result['trajectory'],
        'statistics': result['stats'],
        'cell_codes': {'free': 0, 'inflated': 80, 'occupied': 100, 'unknown': 255},
        'warning': ('Map uses a floor plane inferred from model predictions, '
                    'not ground-truth floor. Observed non-floor is not necessarily occupied. '
                    'Not safe for autonomous operation without validation.'),
    }
    (out_dir / 'global_map_metadata.json').write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf-8'
    )
    with (out_dir / 'summary.csv').open('w', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=['frame_id', 'points_in_grid', 'floor_votes', 'obstacle_votes'])
        writer.writeheader()
        writer.writerows(result['frame_stats'])
    print('\nGlobal BEV fusion completed')
    print('Global plane normal:', np.round(normal, 4), 'd:', round(d, 4))
    print('Grid (W x H):', result['bounds']['width'], 'x', result['bounds']['height'])
    print('Frames fused:', len(frames), 'Skipped:', len(skipped))
    print('Classes:', result['stats'])
    print('Saved to:', out_dir.resolve())


if __name__ == '__main__':
    main()
