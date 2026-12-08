"""Build a conservative height-aware ScanNet RGB-D BEV costmap.

Run from project root:
python -m tools.build_costmap --scene_dir datasets/ScanNet/scene0000_00 --device cuda --index 0 --count 5

Depends on existing:
    data.scannet_dataset.ScanNetDataset
    models.lraspp.build_lraspp
    tools.visualize_scannet_bev.register_depth_to_color / fit_floor_plane
    planning.costmap
"""
import argparse
import csv
import json
import sys
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.scannet_dataset import ScanNetDataset
from models.lraspp import build_lraspp
from planning.costmap import (
    CostmapConfig, create_costmap, colorize_costmap,
)
from tools.visualize_scannet_bev import (
    fit_floor_plane, register_depth_to_color,
)


def parse_args():
    p = argparse.ArgumentParser(description='Build height-aware costmap from ScanNet RGB-D')
    p.add_argument('--scene_dir', '--scene-dir', required=True)
    p.add_argument('--checkpoint', default='outputs/lraspp_mobilenetv3_baseline/best.pth')
    p.add_argument('--output_dir', '--output-dir', default='outputs/evaluation/scannet_costmap')
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--index', type=int, default=0)
    p.add_argument('--count', type=int, default=5)
    p.add_argument('--height', type=int, default=240)
    p.add_argument('--width', type=int, default=320)
    p.add_argument('--max_depth', type=float, default=5.0)
    p.add_argument('--depth_stride', type=int, default=1)
    p.add_argument('--plane_threshold', type=float, default=0.06)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--x_min', type=float, default=0.0)
    p.add_argument('--x_max', type=float, default=4.0)
    p.add_argument('--y_min', type=float, default=-2.0)
    p.add_argument('--y_max', type=float, default=2.0)
    p.add_argument('--resolution', type=float, default=0.04)
    p.add_argument('--floor_height_tol', type=float, default=0.07)
    p.add_argument('--obstacle_min_height', type=float, default=0.10)
    p.add_argument('--obstacle_max_height', type=float, default=0.55)
    p.add_argument('--dropoff_threshold', type=float, default=0.10)
    p.add_argument('--min_floor_points', type=int, default=2)
    p.add_argument('--min_obstacle_points', type=int, default=1)
    p.add_argument('--inflation_radius', type=float, default=0.18)
    p.add_argument('--alpha', type=float, default=0.4)
    return p.parse_args()


def resolve(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def load_model(checkpoint, device):
    obj = torch.load(checkpoint, map_location='cpu', weights_only=True)
    state = obj.get('model', obj.get('state_dict', obj)) if isinstance(obj, dict) else obj
    model = build_lraspp(num_classes=2, pretrained_backbone=False)
    model.load_state_dict(state)
    return model.to(device).eval()


def overlay_floor(rgb, pred, alpha):
    result = rgb.astype(np.float32).copy()
    m = pred == 1
    result[m] = ((1 - alpha) * result[m] + alpha * np.array([32, 184, 121]))
    return np.clip(result, 0, 255).astype(np.uint8)


def make_panel(camera_overlay, costmap_rgb):
    side, top, bottom = 420, 42, 65
    canvas = Image.new('RGB', (2 * side, top + side + bottom), 'white')
    d = ImageDraw.Draw(canvas)
    for index, (name, image, nearest) in enumerate([
        ('Camera + Floor Prediction', camera_overlay, False),
        ('Height-aware Costmap', costmap_rgb, True),
    ]):
        p = Image.fromarray(image)
        scale = min(side / p.width, side / p.height)
        p = p.resize((max(1, round(scale * p.width)), max(1, round(scale * p.height))),
                     Image.Resampling.NEAREST if nearest else Image.Resampling.BILINEAR)
        x0 = index * side
        canvas.paste(p, (x0 + (side - p.width) // 2, top + (side - p.height) // 2))
        d.text((x0 + 10, 15), name, fill='black')
    d.text((12, top + side + 10), 'Green=FREE   Red=OCCUPIED   Orange=INFLATED   Gray=UNKNOWN', fill='black')
    d.text((12, top + side + 33), 'Conservative experimental map; NOT validated for autonomous driving.', fill='black')
    return canvas


def process_frame(model, sample, args, device, config, out_dir):
    with torch.inference_mode():
        pred = model(sample['image'].unsqueeze(0).to(device))['out']\
            .argmax(dim=1)[0].cpu().numpy().astype(np.uint8)

    xyz = register_depth_to_color(sample, args.max_depth, args.depth_stride)
    valid = np.isfinite(xyz).all(axis=2)
    # Same floor plane estimation as prior full-BEV visualization.
    floor_pts = xyz[(pred == 1) & valid]
    normal, distance, plane_stats = fit_floor_plane(
        floor_pts, args.plane_threshold, args.seed
    )

    result = create_costmap(xyz, pred, normal, distance, config)
    tag = sample['frame_id']
    costmap = result['grid']
    colors = colorize_costmap(costmap)
    camera = overlay_floor(sample['rgb'], pred, args.alpha)

    np.save(out_dir / f'{tag}_costmap.npy', costmap)
    Image.fromarray(costmap).save(out_dir / f'{tag}_costmap_raw.png')
    Image.fromarray(colors).save(out_dir / f'{tag}_costmap.png')
    np.save(out_dir / f'{tag}_observed_count.npy', result['observed_count'])
    np.save(out_dir / f'{tag}_floor_count.npy', result['floor_count'])
    np.save(out_dir / f'{tag}_obstacle_count.npy', result['obstacle_count'])
    make_panel(camera, colors).save(out_dir / f'{tag}_panel.png')

    # Camera-to-world matrix is real ScanNet pose, not an AGV base_link pose.
    twc = sample['T_world_color']
    rot, trans = twc[:3, :3], twc[:3, 3]
    metadata = {
        'frame_id': tag,
        'cell_codes': {'free': 0, 'inflated': 80, 'occupied': 100, 'unknown': 255},
        'costmap_config': asdict(config),
        'floor_plane': {'normal_color': normal.tolist(), 'd': float(distance), **plane_stats},
        'basis': {
            'origin_color': result['origin_camera'].tolist(),
            'forward_color': result['forward_camera'].tolist(),
            'left_color': result['left_camera'].tolist(),
            'origin_world': (rot @ result['origin_camera'] + trans).tolist(),
            'forward_world': (rot @ result['forward_camera']).tolist(),
            'left_world': (rot @ result['left_camera']).tolist(),
        },
        'statistics': result['stats'],
        'K_color': sample['K_color'].tolist(),
        'T_world_color': twc.tolist(),
        'warning': ('Unknown is not free. A non-floor pixel is not necessarily an obstacle. '
                    'Geometry relies on a floor plane estimated from predicted Floor points. '
                    'This grid is camera-relative, not robot base_link, and is not safety rated.'),
    }
    (out_dir / f'{tag}_metadata.json').write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding='utf-8'
    )
    return {'frame_id': tag, 'status': 'ok', **result['stats'], **plane_stats}


def main():
    args = parse_args()
    if args.index < 0 or args.count < 1 or args.depth_stride < 1:
        raise ValueError('index>=0; count and depth_stride>=1 are required')
    if args.height <= 0 or args.width <= 0 or args.max_depth <= 0 or args.plane_threshold <= 0:
        raise ValueError('Invalid image or depth/plane parameters')
    if not 0 <= args.alpha <= 1:
        raise ValueError('alpha must be within [0,1]')
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; try --device cpu')

    config = CostmapConfig(
        x_min=args.x_min, x_max=args.x_max, y_min=args.y_min, y_max=args.y_max,
        resolution=args.resolution, floor_height_tol=args.floor_height_tol,
        obstacle_min_height=args.obstacle_min_height,
        obstacle_max_height=args.obstacle_max_height,
        dropoff_threshold=args.dropoff_threshold,
        min_floor_points=args.min_floor_points,
        min_obstacle_points=args.min_obstacle_points,
        inflation_radius=args.inflation_radius,
    )
    config.validate()
    device = torch.device(args.device)
    dataset = ScanNetDataset(resolve(args.scene_dir), (args.height, args.width))
    model = load_model(resolve(args.checkpoint), device)
    out_dir = resolve(args.output_dir) / dataset.root.name
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.index >= len(dataset):
        raise IndexError(f'index={args.index} is outside dataset size={len(dataset)}')
    report = []
    for idx in range(args.index, min(len(dataset), args.index + args.count)):
        tag = dataset.frames[idx][0].stem
        print(f'Frame {tag} ({idx}/{len(dataset)-1})')
        try:
            sample = dataset[idx]
            row = process_frame(model, sample, args, device, config, out_dir)
            print('  FREE={free_cells}, OCCUPIED={occupied_cells}, INFLATED={inflated_cells}, UNKNOWN={unknown_cells}'.format(**row))
        except (ValueError, np.linalg.LinAlgError, cv2.error) as error:
            row = {'frame_id': tag, 'status': 'failed', 'error': str(error)}
            print(f'  FAILED: {error}')
        report.append(row)
    columns = sorted(set().union(*(row.keys() for row in report)))
    with (out_dir / 'summary.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(report)
    print('Saved:', out_dir.resolve())


if __name__ == '__main__':
    main()
