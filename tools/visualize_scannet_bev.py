"""ScanNet RGB-D -> full-scene top-down projection and floor overlay.

Reuses pretrained ADE20K LR-ASPP checkpoint and ScanNetDataset.

- Registers ScanNet depth in resized RGB camera coordinates.
- Fits a ground plane using predicted floor 3D points (RANSAC).
- Projects ALL valid RGB-D points orthographically onto that plane.
- Separately visualizes floor-vote cells and the observed area.

Caution: Vertical surfaces and furniture are flattened onto the ground plane.
This is NOT a free-space or obstacle occupancy map.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.scannet_dataset import ScanNetDataset
from models.lraspp import build_lraspp

FLOOR_COLOR = np.array([32, 184, 121], dtype=np.float32)
UNKNOWN_COLOR = (85, 85, 85)


def options():
    p = argparse.ArgumentParser(description='ScanNet full RGB-D projection to BEV')
    p.add_argument('--scene_dir', '--scene-dir', required=True)
    p.add_argument('--checkpoint', default='outputs/lraspp_mobilenetv3_baseline/best.pth')
    p.add_argument('--output_dir', '--output-dir', default='outputs/evaluation/scannet_bev')
    p.add_argument('--index', type=int, default=0)
    p.add_argument('--count', type=int, default=5)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--height', type=int, default=240)
    p.add_argument('--width', type=int, default=320)
    p.add_argument('--resolution', type=float, default=0.04)
    p.add_argument('--x_min', type=float, default=0.0)
    p.add_argument('--x_max', type=float, default=4.0)
    p.add_argument('--y_min', type=float, default=-2.0)
    p.add_argument('--y_max', type=float, default=2.0)
    p.add_argument('--max_depth', type=float, default=5.0)
    p.add_argument('--depth_stride', type=int, default=1)
    p.add_argument('--plane_threshold', type=float, default=0.06)
    p.add_argument('--alpha', type=float, default=0.4)
    p.add_argument('--seed', type=int, default=42)
    return p.parse_args()


def path_from_root(value):
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


def load_model(checkpoint, device):
    obj = torch.load(checkpoint, map_location='cpu', weights_only=True)
    state = obj.get('model', obj.get('state_dict', obj)) if isinstance(obj, dict) else obj
    model = build_lraspp(num_classes=2, pretrained_backbone=False)
    model.load_state_dict(state)
    return model.to(device).eval()


def register_depth_to_color(sample, max_depth, stride):
    """Z-buffer depth->resized RGB registration; returns HxWx3 optical XYZ."""
    depth = sample['depth_m']
    h, w = sample['rgb'].shape[:2]
    dh, dw = depth.shape
    yy, xx = np.mgrid[0:dh:stride, 0:dw:stride]
    z_depth = depth[::stride, ::stride].reshape(-1).astype(np.float64)
    px, py = xx.reshape(-1), yy.reshape(-1)
    good = np.isfinite(z_depth) & (z_depth > 0.1) & (z_depth <= max_depth)
    z_depth, px, py = z_depth[good], px[good], py[good]
    registered = np.full((h, w, 3), np.nan, dtype=np.float32)
    if len(z_depth) == 0:
        return registered
    kd = sample['K_depth']
    rays = np.linalg.inv(kd) @ np.stack([px, py, np.ones_like(px)], axis=0)
    pts_depth = rays * z_depth[None, :]
    t = sample['T_color_depth']
    pts_color = t[:3, :3] @ pts_depth + t[:3, 3:4]
    z_color = pts_color[2]
    front = z_color > 0.1
    pts_color, z_color = pts_color[:, front], z_color[front]
    if pts_color.shape[1] == 0:
        return registered
    pix = sample['K_color'] @ pts_color
    u = np.rint(pix[0] / pix[2]).astype(np.int32)
    v = np.rint(pix[1] / pix[2]).astype(np.int32)
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    u, v, z_color = u[inside], v[inside], z_color[inside]
    pts_color = pts_color[:, inside].T
    # Furthest first, so closest overwrites duplicates (z-buffer).
    order = np.argsort(z_color)[::-1]
    registered[v[order], u[order]] = pts_color[order].astype(np.float32)
    return registered


def fit_floor_plane(points, threshold, seed=42):
    """Robust floor estimate: n @ point + d = 0, n points toward camera."""
    if len(points) < 60:
        raise ValueError(f'Not enough predicted floor pixels with depth: {len(points)}')
    rng = np.random.default_rng(seed)
    pts = points.astype(np.float64)
    if len(pts) > 15000:
        pts = pts[rng.choice(len(pts), 15000, replace=False)]
    best = None
    best_count = 0
    for _ in range(350):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(b - a, c - a)
        length = np.linalg.norm(n)
        if length < 1e-8:
            continue
        n /= length
        d = -float(n @ a)
        inliers = np.abs(pts @ n + d) < threshold
        count = int(inliers.sum())
        if count > best_count:
            best_count = count
            best = n, d
    if best is None or best_count < 50 or best_count / len(pts) < 0.25:
        raise ValueError('Floor plane RANSAC failed: select a frame with visible floor')
    n, d = best
    inliers = np.abs(pts @ n + d) < threshold
    center = pts[inliers].mean(axis=0)
    _, _, vh = np.linalg.svd(pts[inliers] - center, full_matrices=False)
    n = vh[-1] / np.linalg.norm(vh[-1])
    d = -float(n @ center)
    if d < 0:  # Camera at (0, 0, 0) should lie above the fitted floor.
        n, d = -n, -d
    rms = float(np.sqrt(np.mean((pts[inliers] @ n + d) ** 2)))
    return n, d, {
        'inlier_ratio': float(inliers.mean()),
        'rms_m': rms,
        'camera_height_estimate_m': float(d),
    }


def build_bev_all_points(sample, xyz, floor_mask, n, d, args):
    """Project *all* depth-valid RGB points onto the fitted ground plane.

    BEV +X = forward (camera optical Z projected onto plane),
        +Y = left, up is plane normal.

    Per-cell RGB = average of all points arriving at cell.
    Per-cell floor flag = any predicted floor point in cell.
    Unknown (255) = no 3D point projected to cell.
    """
    h = int(np.ceil((args.x_max - args.x_min) / args.resolution))
    w = int(np.ceil((args.y_max - args.y_min) / args.resolution))
    if h * w > 20_000_000:
        raise ValueError('BEV grid is too large')

    forward = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    forward -= (forward @ n) * n
    forward_norm = np.linalg.norm(forward)
    if forward_norm < 0.05:
        raise ValueError('Forward axis ambiguous (optical axis almost vertical)')
    forward /= forward_norm
    left = np.cross(n, forward)
    left /= np.linalg.norm(left)
    origin = -d * n  # Camera projection onto the plane.

    xyz_flat = xyz.reshape(-1, 3).astype(np.float64)
    rgb_flat = sample['rgb'].reshape(-1, 3)
    floor_flat = (floor_mask.reshape(-1) == 1)

    # IMPORTANT: no floor / plane-distance filtering here.
    valid = np.isfinite(xyz_flat).all(axis=1)
    xyz_valid = xyz_flat[valid]
    rgb_valid = rgb_flat[valid]
    floor_valid = floor_flat[valid]
    if len(xyz_valid) == 0:
        raise ValueError('No valid registered RGB-D points')

    rel = xyz_valid - origin
    x = rel @ forward
    y = rel @ left
    height_above_floor = rel @ n

    row = np.floor((args.x_max - x) / args.resolution).astype(np.int32)
    col = np.floor((args.y_max - y) / args.resolution).astype(np.int32)
    in_grid = (row >= 0) & (row < h) & (col >= 0) & (col < w)
    row, col = row[in_grid], col[in_grid]
    rgb_valid = rgb_valid[in_grid]
    floor_valid = floor_valid[in_grid]
    heights = height_above_floor[in_grid]

    flat_index = row * w + col
    n_cells = h * w
    counts = np.bincount(flat_index, minlength=n_cells)
    floor_counts = np.bincount(flat_index[floor_valid], minlength=n_cells)
    observed = counts > 0
    floor_cells = floor_counts > 0

    # Entire observed image projected, independent of segmentation.
    rgb_out = np.zeros((n_cells, 3), dtype=np.uint8)
    for channel in range(3):
        summed = np.bincount(
            flat_index, weights=rgb_valid[:, channel], minlength=n_cells
        )
        rgb_out[observed, channel] = np.clip(
            summed[observed] / counts[observed], 0, 255
        ).astype(np.uint8)
    bev_rgb = rgb_out.reshape(h, w, 3)

    # 0=observed but no predicted floor, 1=any floor vote, 255=unobserved.
    bev_floor = np.full(n_cells, 255, dtype=np.uint8)
    bev_floor[observed] = 0
    bev_floor[floor_cells] = 1
    bev_floor = bev_floor.reshape(h, w)
    bev_visible = (observed.reshape(h, w).astype(np.uint8) * 255)

    t_world_color = sample['T_world_color']
    origin_world = t_world_color[:3, :3] @ origin + t_world_color[:3, 3]
    forward_world = t_world_color[:3, :3] @ forward
    left_world = t_world_color[:3, :3] @ left

    geometry = {
        'origin_world': origin_world.tolist(),
        'forward_world': forward_world.tolist(),
        'left_world': left_world.tolist(),
        'floor_normal_color': n.tolist(),
        'bev_size': [w, h],
        'total_registered_points': int(valid.sum()),
        'projected_points': int(len(flat_index)),
        'projected_floor_points': int(floor_valid.sum()),
        'observed_bev_fraction': float(observed.mean()),
        'floor_bev_fraction': float(floor_cells.mean()),
        'observed_cell_count': int(observed.sum()),
        'floor_cell_count': int(floor_cells.sum()),
        'height_above_floor_range_m': (
            [float(np.min(heights)), float(np.max(heights))]
            if len(heights) else None
        ),
    }
    return bev_rgb, bev_floor, bev_visible, geometry


def overlay_floor(rgb, mask, alpha=0.4):
    out = rgb.astype(np.float32).copy()
    floor = mask == 1
    out[floor] = (1.0 - alpha) * out[floor] + alpha * FLOOR_COLOR
    return np.clip(out, 0, 255).astype(np.uint8)


def colorize_visible_floor(visible, floor):
    out = np.zeros((*floor.shape, 3), dtype=np.uint8)
    out[visible > 0] = (125, 125, 125)
    out[floor == 1] = FLOOR_COLOR.astype(np.uint8)
    return out


def save_panels(images, titles, output_path):
    side = 340
    canvas = Image.new('RGB', (4 * side, side + 92), 'white')
    draw = ImageDraw.Draw(canvas)
    for i, (arr, title) in enumerate(zip(images, titles)):
        im = Image.fromarray(arr)
        scale = min(side / im.width, side / im.height)
        resampling = Image.Resampling.NEAREST if i == 2 else Image.Resampling.BILINEAR
        im = im.resize(
            (max(1, round(im.width * scale)), max(1, round(im.height * scale))),
            resampling,
        )
        canvas.paste(im, (i * side + (side - im.width) // 2,
                          39 + (side - im.height) // 2))
        draw.text((i * side + 9, 11), title, fill='black')
    draw.text((11, side + 53),
              'BEV: all valid depth pixels projected; green = floor prediction; gray = other observed',
              fill='black')
    draw.text((11, side + 71),
              'Overhead projection collapses walls/furniture onto ground (NOT a safe free-space map).',
              fill='black')
    canvas.save(output_path)


def process_one(model, sample, args, device, out_dir):
    with torch.inference_mode():
        x = sample['image'].unsqueeze(0).to(device)
        pred = model(x)['out'].argmax(dim=1)[0].cpu().numpy().astype(np.uint8)

    aligned_xyz = register_depth_to_color(sample, args.max_depth, args.depth_stride)
    aligned_valid = np.isfinite(aligned_xyz).all(axis=2)
    floor_xyz = aligned_xyz[(pred == 1) & aligned_valid]
    n, d, plane = fit_floor_plane(floor_xyz, args.plane_threshold, args.seed)

    bev_rgb, bev_floor, bev_visible, geometry = build_bev_all_points(
        sample, aligned_xyz, pred, n, d, args
    )
    cam_overlay = overlay_floor(sample['rgb'], pred, args.alpha)
    bev_overlay = overlay_floor(bev_rgb, bev_floor, args.alpha)
    bev_overlay[bev_visible == 0] = UNKNOWN_COLOR
    visible_color = colorize_visible_floor(bev_visible, bev_floor)

    tag = sample['frame_id']
    save_panels(
        [cam_overlay, bev_rgb, visible_color, bev_overlay],
        ['Camera + floor', 'Full projected RGB', 'Visible / floor regions', 'Full RGB + floor'],
        out_dir / f'{tag}_panel.png',
    )
    Image.fromarray(bev_rgb).save(out_dir / f'{tag}_bev_rgb.png')
    Image.fromarray(bev_floor).save(out_dir / f'{tag}_bev_mask.png')
    Image.fromarray(bev_visible).save(out_dir / f'{tag}_bev_visible.png')
    Image.fromarray(bev_overlay).save(out_dir / f'{tag}_bev_overlay.png')

    metadata = {
        'frame_id': tag,
        'plane': plane,
        'geometry': geometry,
        'K_color': sample['K_color'].tolist(),
        'K_depth': sample['K_depth'].tolist(),
        'T_color_depth': sample['T_color_depth'].tolist(),
        'T_world_color': sample['T_world_color'].tolist(),
        'limits_m': {'x': [args.x_min, args.x_max], 'y': [args.y_min, args.y_max]},
        'resolution_m': args.resolution,
        'projection_type': 'all_valid_depth_points_orthographically_flattened',
        'warning': (
            'Color projection contains walls/objects flattened onto the floor plane. '
            'Do NOT interpret observed cells as safe drivable free space. '
            'The floor plane is inferred from the segmentation predictions.'
        ),
    }
    (out_dir / f'{tag}_metadata.json').write_text(
        json.dumps(metadata, indent=2), encoding='utf-8'
    )
    return {
        'frame_id': tag,
        'status': 'ok',
        **plane,
        **{k: geometry[k] for k in (
            'observed_bev_fraction', 'floor_bev_fraction',
            'projected_points', 'projected_floor_points',
        )},
    }


def main():
    args = options()
    if args.count <= 0 or args.index < 0 or args.depth_stride < 1:
        raise ValueError('count and depth_stride must be positive; index nonnegative')
    if args.resolution <= 0 or args.max_depth <= 0 or args.plane_threshold <= 0:
        raise ValueError('resolution, max_depth and plane_threshold must be positive')
    if args.x_max <= args.x_min or args.y_max <= args.y_min:
        raise ValueError('Invalid BEV bounds')
    if not (0.0 <= args.alpha <= 1.0):
        raise ValueError('alpha must be in [0, 1]')
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; run with --device cpu')

    device = torch.device(args.device)
    ds = ScanNetDataset(path_from_root(args.scene_dir), (args.height, args.width))
    model = load_model(path_from_root(args.checkpoint), device)
    out_dir = path_from_root(args.output_dir) / ds.root.name
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for idx in range(args.index, min(len(ds), args.index + args.count)):
        sample = ds[idx]
        print(f'Processing frame={sample["frame_id"]} dataset_index={idx}')
        try:
            result = process_one(model, sample, args, device, out_dir)
            print(f'  observed={result["observed_bev_fraction"]:.1%}, '
                  f'floor={result["floor_bev_fraction"]:.1%}, '
                  f'points={result["projected_points"]}')
        except (ValueError, np.linalg.LinAlgError, cv2.error) as exc:
            result = {'frame_id': sample['frame_id'], 'status': 'failed', 'error': str(exc)}
            print(f'  FAILED: {exc}')
        rows.append(result)

    if not rows:
        raise ValueError('No frames selected; check --index / --count')
    csv_keys = sorted(set().union(*(r.keys() for r in rows)))
    with (out_dir / 'summary.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=csv_keys)
        writer.writeheader()
        writer.writerows(rows)
    print('Results saved:', out_dir.resolve())


if __name__ == '__main__':
    main()
