"""Fuse aligned ScanNet RGB-D observations into a world-aligned 2D BEV map.

The map uses a single scene-wide estimated ground plane.  Every depth-valid
point is projected vertically to that plane; floor/obstacle votes are counted
per cell. Unobserved and ambiguous cells stay UNKNOWN. This is a prototype,
not a collision-certified occupancy grid.
"""
from dataclasses import dataclass
import cv2
import numpy as np

FREE = np.uint8(0)
INFLATED = np.uint8(80)
OCCUPIED = np.uint8(100)
UNKNOWN = np.uint8(255)


@dataclass
class MappingConfig:
    resolution: float = 0.04
    margin: float = 0.5
    max_cells: int = 2_000_000
    min_floor_votes: int = 2
    min_obstacle_votes: int = 1
    floor_tol: float = 0.07
    obstacle_min_height: float = 0.10
    obstacle_max_height: float = 0.55
    dropoff_threshold: float = 0.10
    inflation_radius: float = 0.18
    max_slope_deg: float = 35.0
    up_axis: str = 'z'  # ScanNet world pose is usually gravity-aligned with +Z up.

    def validate(self):
        if self.resolution <= 0 or self.margin < 0 or self.max_cells < 1:
            raise ValueError('Invalid grid resolution / margin / max_cells')
        if self.min_floor_votes < 1 or self.min_obstacle_votes < 1:
            raise ValueError('Votes must be positive')
        if not 0 <= self.floor_tol < self.obstacle_min_height < self.obstacle_max_height:
            raise ValueError('Invalid floor and obstacle height thresholds')
        if self.dropoff_threshold <= 0 or self.inflation_radius < 0:
            raise ValueError('Invalid dropoff or inflation settings')
        if self.up_axis not in ('x', 'y', 'z'):
            raise ValueError('up_axis must be x, y, or z')


def transform_points(points_cam, T_world_cam):
    """Nx3 camera-optical XYZ -> Nx3 world XYZ. Invalid rows remain NaN."""
    p = np.asarray(points_cam, dtype=np.float64)
    T = np.asarray(T_world_cam, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3 or T.shape != (4, 4):
        raise ValueError('Expected Nx3 points and a 4x4 pose')
    if not np.isfinite(T).all():
        raise ValueError('Non-finite pose')
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p).all(axis=1) & (p[:, 2] > 0)
    out[ok] = p[ok] @ T[:3, :3].T + T[:3, 3]
    return out


def _up_vector(axis):
    u = np.zeros(3, dtype=np.float64)
    u['xyz'.index(axis)] = 1.0
    return u


def estimate_global_plane(floor_points_world, camera_centers_world,
                          cfg, threshold=0.06, iterations=400, seed=42):
    """RANSAC plane on pooled predicted-floor points; constrain normal to world up.

    Uses ScanNet's gravity-aligned world-frame hypothesis. Inspect estimated
    normal and change --up_axis if scene pose convention differs.
    """
    pts = np.asarray(floor_points_world, dtype=np.float64)
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) < 100:
        raise ValueError(f'Not enough floor points for global plane: {len(pts)}')
    rng = np.random.default_rng(seed)
    if len(pts) > 30000:
        pts = pts[rng.choice(len(pts), 30000, replace=False)]
    up = _up_vector(cfg.up_axis)
    min_alignment = np.cos(np.deg2rad(cfg.max_slope_deg))
    best_count = 0
    best = None
    for _ in range(iterations):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(b - a, c - a)
        length = np.linalg.norm(n)
        if length < 1e-9:
            continue
        n /= length
        alignment = n @ up
        if abs(alignment) < min_alignment:
            continue
        if alignment < 0:
            n = -n
        d = -float(n @ a)
        inliers = np.abs(pts @ n + d) <= threshold
        count = int(inliers.sum())
        if count > best_count:
            best_count = count
            best = (n, d)
    if best is None or best_count < 80 or best_count / len(pts) < 0.15:
        raise ValueError('Global ground-plane fit failed (no dominant horizontal floor)')
    n, d = best
    selected = pts[np.abs(pts @ n + d) <= threshold]
    center = selected.mean(axis=0)
    _, _, vt = np.linalg.svd(selected - center, full_matrices=False)
    normal = vt[-1]
    normal /= np.linalg.norm(normal)
    if normal @ up < 0:
        normal = -normal
    if normal @ up < min_alignment:
        raise ValueError('Refined plane is too steep; check up-axis and floor predictions')
    distance = -float(normal @ center)
    cameras = np.asarray(camera_centers_world, dtype=np.float64)
    above = cameras @ normal + distance
    if np.median(above) <= 0:
        raise ValueError('Camera centers below estimated floor: check world up-axis / plane')
    inliers = np.abs(pts @ normal + distance) <= threshold
    return normal, distance, {
        'floor_points_for_fit': int(len(pts)),
        'inlier_ratio': float(inliers.mean()),
        'plane_rms_m': float(np.sqrt(np.mean((pts[inliers] @ normal + distance) ** 2))),
        'median_camera_height_m': float(np.median(above)),
    }


def build_basis(normal, d, first_pose):
    """Fixed world basis: +X forward of first camera projected onto ground;
    +Y left; +Z plane normal. Origin is first camera projected to ground.
    """
    n = np.asarray(normal, dtype=np.float64)
    n = n / np.linalg.norm(n)
    T = np.asarray(first_pose, dtype=np.float64)
    optical_forward_world = T[:3, :3] @ np.array([0., 0., 1.])
    fwd = optical_forward_world - (optical_forward_world @ n) * n
    if np.linalg.norm(fwd) < 0.1:
        # If the camera looks nearly straight down, use its optical up axis.
        alternate = T[:3, :3] @ np.array([0., -1., 0.])
        fwd = alternate - (alternate @ n) * n
    norm = np.linalg.norm(fwd)
    if norm < 0.1:
        raise ValueError('Cannot define fixed forward basis from first pose')
    fwd /= norm
    left = np.cross(n, fwd)
    left /= np.linalg.norm(left)
    c = T[:3, 3]
    origin = c - (n @ c + d) * n
    return origin, fwd, left


def projected_coords(points_world, origin, forward, left, normal):
    rel = np.asarray(points_world, dtype=np.float64) - origin
    return rel @ forward, rel @ left, rel @ normal


def fuse_global_map(frames, normal, plane_d, cfg):
    """frames: list of {'xyz_world':Nx3, 'rgb':Nx3, 'floor':N bool,
       'T_world_color':4x4, 'frame_id':str}. All arrays aligned per frame.
    """
    cfg.validate()
    if not frames:
        raise ValueError('No valid input frames')
    origin, fwd, left = build_basis(normal, plane_d, frames[0]['T_world_color'])
    n = np.asarray(normal, dtype=np.float64)
    n /= np.linalg.norm(n)
    coords = []
    trajectory = []
    for frame in frames:
        pts = np.asarray(frame['xyz_world'])
        rgb = np.asarray(frame['rgb'])
        floor = np.asarray(frame['floor']).astype(bool)
        if len(pts) != len(rgb) or len(pts) != len(floor):
            raise ValueError('Frame point/color/floor lengths do not match')
        ok = np.isfinite(pts).all(axis=1)
        if not ok.any():
            raise ValueError(f"Frame {frame['frame_id']} has no valid depth points")
        x, y, h = projected_coords(pts[ok], origin, fwd, left, n)
        coords.append((x, y, h, rgb[ok], floor[ok]))
        c = frame['T_world_color'][:3, 3]
        tx, ty, _ = projected_coords(c[None, :], origin, fwd, left, n)
        trajectory.append((float(tx[0]), float(ty[0]), frame['frame_id']))
    if not coords:
        raise ValueError('No valid world-space points')
    all_x = np.concatenate([p[0] for p in coords] + [np.array([t[0] for t in trajectory])])
    all_y = np.concatenate([p[1] for p in coords] + [np.array([t[1] for t in trajectory])])
    x_min, x_max = float(all_x.min() - cfg.margin), float(all_x.max() + cfg.margin)
    y_min, y_max = float(all_y.min() - cfg.margin), float(all_y.max() + cfg.margin)
    height = max(1, int(np.ceil((x_max - x_min) / cfg.resolution)))
    width = max(1, int(np.ceil((y_max - y_min) / cfg.resolution)))
    if width * height > cfg.max_cells:
        raise ValueError(f'Global BEV too large ({width}x{height}); use --resolution 0.08 or reduce --max_depth')
    size = width * height
    count = np.zeros(size, np.int32)
    floor_count = np.zeros(size, np.int32)
    obstacle_count = np.zeros(size, np.int32)
    rgb_sum = np.zeros((size, 3), np.float64)
    per_frame = []
    for frame, (x, y, h, rgb, floor) in zip(frames, coords):
        # Using x_max/y_max makes image +X up and +Y left.
        row = np.floor((x_max - x) / cfg.resolution).astype(np.int64)
        col = np.floor((y_max - y) / cfg.resolution).astype(np.int64)
        inside = (row >= 0) & (row < height) & (col >= 0) & (col < width)
        ids = row[inside] * width + col[inside]
        hh, ff, cc = h[inside], floor[inside], rgb[inside]
        floor_vote = ff & (np.abs(hh) <= cfg.floor_tol)
        obstacle_vote = ((hh >= cfg.obstacle_min_height) &
                         (hh <= cfg.obstacle_max_height)) | (hh < -cfg.dropoff_threshold)
        count += np.bincount(ids, minlength=size).astype(np.int32)
        floor_count += np.bincount(ids[floor_vote], minlength=size).astype(np.int32)
        obstacle_count += np.bincount(ids[obstacle_vote], minlength=size).astype(np.int32)
        for channel in range(3):
            rgb_sum[:, channel] += np.bincount(ids, weights=cc[:, channel], minlength=size)
        per_frame.append({'frame_id': frame['frame_id'], 'points_in_grid': int(len(ids)),
                          'floor_votes': int(floor_vote.sum()), 'obstacle_votes': int(obstacle_vote.sum())})
    occupied = obstacle_count >= cfg.min_obstacle_votes
    free = (floor_count >= cfg.min_floor_votes) & ~occupied
    grid = np.full(size, UNKNOWN, dtype=np.uint8)
    grid[free] = FREE
    grid[occupied] = OCCUPIED
    grid = grid.reshape(height, width)
    occupied_2d = occupied.reshape(height, width)
    if occupied.any() and cfg.inflation_radius > 0:
        distances = cv2.distanceTransform((~occupied_2d).astype(np.uint8),
                                          cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        inflated = ((distances * cfg.resolution) <= cfg.inflation_radius) & ~occupied_2d
        grid[inflated] = INFLATED
    observed = count > 0
    avg = np.zeros((size, 3), np.uint8)
    avg[observed] = np.clip(rgb_sum[observed] / count[observed, None], 0, 255).astype(np.uint8)
    return {
        'grid': grid,
        'rgb': avg.reshape(height, width, 3),
        'observed': observed.reshape(height, width),
        'floor_count': floor_count.reshape(height, width),
        'obstacle_count': obstacle_count.reshape(height, width),
        'trajectory': trajectory,
        'frame_stats': per_frame,
        'basis': {'origin_world': origin.tolist(), 'forward_world': fwd.tolist(),
                  'left_world': left.tolist(), 'up_world': n.tolist()},
        'bounds': {'x_min': x_min, 'x_max': x_max, 'y_min': y_min, 'y_max': y_max,
                   'resolution': cfg.resolution, 'width': width, 'height': height},
        'stats': {'frames': len(frames), 'observed_cells': int(observed.sum()),
                  'free_cells': int((grid == FREE).sum()),
                  'occupied_cells': int((grid == OCCUPIED).sum()),
                  'inflated_cells': int((grid == INFLATED).sum()),
                  'unknown_cells': int((grid == UNKNOWN).sum())},
    }


def colorize_costmap(grid):
    out = np.zeros((*grid.shape, 3), np.uint8)
    out[grid == FREE] = (32, 184, 121)
    out[grid == OCCUPIED] = (239, 68, 68)
    out[grid == INFLATED] = (245, 158, 11)
    out[grid == UNKNOWN] = (105, 110, 120)
    return out


def draw_trajectory(rgb, trajectory, bounds, scale=1):
    out = np.asarray(rgb).copy()
    h, w = out.shape[:2]
    xy = []
    for x, y, _ in trajectory:
        r = int(np.floor((bounds['x_max'] - x) / bounds['resolution']))
        c = int(np.floor((bounds['y_max'] - y) / bounds['resolution']))
        if 0 <= r < h and 0 <= c < w:
            xy.append((c, r))
    for i in range(1, len(xy)):
        cv2.line(out, xy[i - 1], xy[i], (30, 100, 255), max(1, scale))
    for i, pt in enumerate(xy):
        cv2.circle(out, pt, max(2, 2 * scale), (255, 255, 255), -1)
        cv2.circle(out, pt, max(1, scale), (30, 100, 255), -1)
        if i in (0, len(xy)-1):
            cv2.putText(out, 'S' if i == 0 else 'E', (pt[0]+4, pt[1]-4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
    return out
