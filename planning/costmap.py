"""Conservative height-aware occupancy costmap from registered RGB-D points.

Input points and their predicted floor flags are in one camera optical frame.
The ground plane is n.dot(p) + d = 0, with unit normal n pointing upward
(toward the camera). This module NEVER infers free space from absence of points.

Cell codes:
    0   = FREE (sufficient predicted-floor evidence, no obstacle evidence)
    80  = INFLATED (near an obstacle; do not traverse)
    100 = OCCUPIED (obstacle evidence)
    255 = UNKNOWN (everything else, including unobserved)

This is experimental geometry, NOT a safety-rated navigation costmap.
"""
from dataclasses import dataclass
from typing import Dict, Tuple

import cv2
import numpy as np

FREE = np.uint8(0)
INFLATED = np.uint8(80)
OCCUPIED = np.uint8(100)
UNKNOWN = np.uint8(255)


@dataclass(frozen=True)
class CostmapConfig:
    x_min: float = 0.0
    x_max: float = 4.0
    y_min: float = -2.0
    y_max: float = 2.0
    resolution: float = 0.04
    floor_height_tol: float = 0.07
    obstacle_min_height: float = 0.10
    obstacle_max_height: float = 0.55
    dropoff_threshold: float = 0.10
    min_floor_points: int = 2
    min_obstacle_points: int = 1
    inflation_radius: float = 0.18
    max_cells: int = 2_000_000

    def validate(self):
        if not (self.x_max > self.x_min and self.y_max > self.y_min):
            raise ValueError('Invalid costmap XY range')
        if self.resolution <= 0 or self.max_cells < 1:
            raise ValueError('Invalid resolution or maximum grid size')
        if not (0 <= self.floor_height_tol < self.obstacle_min_height):
            raise ValueError('Require 0 <= floor_height_tol < obstacle_min_height')
        if self.obstacle_max_height <= self.obstacle_min_height:
            raise ValueError('obstacle_max_height must exceed obstacle_min_height')
        if self.dropoff_threshold <= 0 or self.inflation_radius < 0:
            raise ValueError('Invalid dropoff or inflation threshold')
        if self.min_floor_points < 1 or self.min_obstacle_points < 1:
            raise ValueError('Minimum vote counts must be >= 1')


def ground_axes(n: np.ndarray, d: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Define +X as horizontal camera optical forward and +Y as left."""
    n = np.asarray(n, dtype=np.float64).reshape(3)
    length = np.linalg.norm(n)
    if not np.isfinite(length) or length < 1e-8:
        raise ValueError('Invalid ground normal')
    n = n / length
    forward = np.array([0., 0., 1.], dtype=np.float64)
    forward -= (forward @ n) * n
    norm = np.linalg.norm(forward)
    if norm < 0.05:
        raise ValueError('Camera forward nearly perpendicular to ground')
    forward /= norm
    left = np.cross(n, forward)
    left /= np.linalg.norm(left)
    # d in n@p + d=0 is defined for unit n.
    origin = -float(d) / length * n
    return origin, forward, left


def create_costmap(
    xyz: np.ndarray,
    floor_mask: np.ndarray,
    plane_normal: np.ndarray,
    plane_d: float,
    config: CostmapConfig,
) -> Dict[str, np.ndarray]:
    """Aggregate ground-floor and obstacle observations into BEV cells.

    xyz: HxWx3 registered metric points in *color camera optical* coordinates;
         invalid pixels must be NaN.
    floor_mask: HxW 0/1 segmentation output.
    """
    config.validate()
    if xyz.ndim != 3 or xyz.shape[2] != 3 or xyz.shape[:2] != floor_mask.shape:
        raise ValueError('xyz must be HxWx3, floor_mask must be HxW')
    if not np.isfinite(plane_d):
        raise ValueError('Invalid plane distance')

    h = int(np.ceil((config.x_max - config.x_min) / config.resolution))
    w = int(np.ceil((config.y_max - config.y_min) / config.resolution))
    if h * w > config.max_cells:
        raise ValueError(f'Grid too large ({h*w} cells)')

    origin, forward, left = ground_axes(plane_normal, plane_d)
    n = np.asarray(plane_normal, dtype=np.float64)
    n /= np.linalg.norm(n)
    pts = xyz.reshape(-1, 3).astype(np.float64)
    seg = floor_mask.reshape(-1)
    valid = np.isfinite(pts).all(axis=1) & (pts[:, 2] > 0)
    if not np.any(valid):
        raise ValueError('No registered depth points')
    pts, seg = pts[valid], seg[valid]
    rel = pts - origin
    bx = rel @ forward
    by = rel @ left
    elevation = rel @ n
    # x increases upward in image; y increases to left in image
    rows = np.floor((config.x_max - bx) / config.resolution).astype(np.int32)
    cols = np.floor((config.y_max - by) / config.resolution).astype(np.int32)
    in_grid = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
    rows, cols, elevation, seg = (
        rows[in_grid], cols[in_grid], elevation[in_grid], seg[in_grid]
    )
    ids = rows.astype(np.int64) * w + cols.astype(np.int64)
    size = h * w

    # Only geometrically plausible floor pixels corroborated by the floor model
    floor_evidence = (seg == 1) & (np.abs(elevation) <= config.floor_height_tol)
    # Elevated points within the robot collision height, or negative dropoff evidence
    obstacle_evidence = (
        ((elevation >= config.obstacle_min_height) &
         (elevation <= config.obstacle_max_height))
        | (elevation < -config.dropoff_threshold)
    )

    observed_count = np.bincount(ids, minlength=size).reshape(h, w).astype(np.int32)
    floor_count = np.bincount(ids[floor_evidence], minlength=size).reshape(h, w).astype(np.int32)
    obstacle_count = np.bincount(ids[obstacle_evidence], minlength=size).reshape(h, w).astype(np.int32)
    # Counts for non-floor points at ground height are not obstacles by themselves.
    occupied = obstacle_count >= config.min_obstacle_points
    free = (floor_count >= config.min_floor_points) & ~occupied

    grid = np.full((h, w), UNKNOWN, dtype=np.uint8)
    grid[free] = FREE
    grid[occupied] = OCCUPIED

    # Inflation only from occupied cells; no promotion of UNKNOWN to FREE.
    if config.inflation_radius > 0 and np.any(occupied):
        # distanceTransform computes Euclidean distance (in px) to a zero pixel.
        # Occupied cells are zeros, all others ones.
        free_binary = (~occupied).astype(np.uint8)
        distances = cv2.distanceTransform(free_binary, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        # Conservative: mark nearby UNKNOWN as inflated too, not traversable.
        inflated = (distances * config.resolution <= config.inflation_radius) & ~occupied
        grid[inflated] = INFLATED
    else:
        inflated = np.zeros((h, w), dtype=bool)

    return {
        'grid': grid,
        'observed_count': observed_count,
        'floor_count': floor_count,
        'obstacle_count': obstacle_count,
        'origin_camera': origin,
        'forward_camera': forward,
        'left_camera': left,
        'stats': {
            'grid_width': w,
            'grid_height': h,
            'registered_pixels': int(valid.sum()),
            'in_grid_points': int(ids.size),
            'observed_cells': int(np.count_nonzero(observed_count)),
            'floor_vote_cells': int(np.count_nonzero(floor_count)),
            'obstacle_vote_cells': int(np.count_nonzero(obstacle_count)),
            'free_cells': int(np.count_nonzero(grid == FREE)),
            'occupied_cells': int(np.count_nonzero(grid == OCCUPIED)),
            'inflated_cells': int(np.count_nonzero(grid == INFLATED)),
            'unknown_cells': int(np.count_nonzero(grid == UNKNOWN)),
        },
    }


def colorize_costmap(grid: np.ndarray) -> np.ndarray:
    """RGB visualization: green free, red occupied, orange inflation, gray unknown."""
    img = np.zeros((*grid.shape, 3), dtype=np.uint8)
    img[grid == UNKNOWN] = (105, 110, 120)
    img[grid == FREE] = (32, 184, 121)
    img[grid == OCCUPIED] = (239, 68, 68)
    img[grid == INFLATED] = (245, 158, 11)
    return img
