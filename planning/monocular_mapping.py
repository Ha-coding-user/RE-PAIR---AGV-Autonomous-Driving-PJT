"""Experimental monocular floor-mask -> local ground-plane candidate costmap.

NO depth, NO obstacle detection, NO robot control. Unknown is blocked.
Coordinates: base +X forward, +Y left, +Z up. Images are optical +X right,
+Y down, +Z forward. Flat floor z=0 and calibrated camera pose are REQUIRED.
"""
from dataclasses import dataclass
import numpy as np
import cv2

FREE, INFLATED, OCCUPIED, UNKNOWN = 0, 80, 100, 255


@dataclass
class CameraCalibration:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    height_m: float
    pitch_deg: float
    x_m: float = 0.0
    y_m: float = 0.0
    # Roll/Yaw assumed zero. Rectified pinhole image assumed.

    @classmethod
    def from_dict(cls, data):
        return cls(**data)

    def validate(self):
        if self.width < 16 or self.height < 16 or self.fx <= 0 or self.fy <= 0:
            raise ValueError('Camera image size/focal length invalid')
        if not (0.03 < self.height_m < 5.0):
            raise ValueError('Camera height_m must be physically measured, in meters')
        if not (-80 < self.pitch_deg < 80):
            raise ValueError('Pitch out of reasonable test range')


@dataclass
class LocalMapConfig:
    x_min: float = 0.0
    x_max: float = 3.0
    y_min: float = -1.0
    y_max: float = 1.0
    resolution: float = 0.03
    clearance_m: float = 0.15


def local_from_floor(rgb, floor_mask, calib, config):
    """Project *BEV ground-cell centers* back onto the camera image.

    A visible pixel predicted floor provides free-candidate evidence ONLY.
    All other pixels, invalid geometry and camera blind spots stay unknown.
    clearance_m erodes floor candidate boundary, not measured obstacle inflation.
    """
    calib.validate()
    if rgb.shape != (calib.height, calib.width, 3) or floor_mask.shape != rgb.shape[:2]:
        raise ValueError('Frame and mask must match calibrated pixel dimensions')
    if config.resolution <= 0 or config.x_max <= config.x_min or config.y_max <= config.y_min:
        raise ValueError('Invalid grid geometry')
    if config.clearance_m < 0:
        raise ValueError('clearance_m must be >= 0')
    h = int(np.ceil((config.x_max - config.x_min) / config.resolution))
    w = int(np.ceil((config.y_max - config.y_min) / config.resolution))
    if h*w > 1_000_000:
        raise ValueError('Grid too large')

    rr, cc = np.indices((h, w), dtype=np.float64)
    xb = config.x_max - (rr + 0.5) * config.resolution
    yb = config.y_max - (cc + 0.5) * config.resolution
    pb = np.stack([xb-calib.x_m, yb-calib.y_m, -calib.height_m*np.ones_like(xb)], axis=-1)

    pitch = np.deg2rad(calib.pitch_deg)
    cp, sp = np.cos(pitch), np.sin(pitch)
    r_pitch = np.array([[cp,0,sp],[0,1,0],[-sp,0,cp]], dtype=np.float64)
    r_level = np.array([[0,0,1],[-1,0,0],[0,-1,0]], dtype=np.float64)
    r_base_optical = r_pitch @ r_level
    pc = pb @ r_base_optical  # row-vector: base->optical
    front = pc[..., 2] > 1e-5
    z = np.where(front, pc[..., 2], 1.0)
    u = calib.fx * pc[...,0] / z + calib.cx
    v = calib.fy * pc[...,1] / z + calib.cy
    valid = front & (u >= 0.5) & (u < calib.width-0.5) & (v >= 0.5) & (v < calib.height-0.5)
    map_u = np.where(valid, u, -1).astype(np.float32)
    map_v = np.where(valid, v, -1).astype(np.float32)

    bev_rgb = cv2.remap(rgb, map_u, map_v, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0))
    label = cv2.remap(floor_mask.astype(np.uint8), map_u, map_v, cv2.INTER_NEAREST,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    candidate = valid & (label == 1)
    # Distance to any non-floor / unknown cell OR map border.
    padded = np.pad(candidate.astype(np.uint8), 1, constant_values=0)
    dist_cells = cv2.distanceTransform(padded, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1,1:-1]
    safe = candidate & ((dist_cells * config.resolution) > config.clearance_m)
    grid = np.full((h,w), UNKNOWN, dtype=np.uint8)
    grid[candidate & ~safe] = INFLATED
    grid[safe] = FREE
    bounds = dict(x_min=config.x_min, x_max=config.x_max, y_min=config.y_min,
                  y_max=config.y_max, resolution=config.resolution,
                  width=w, height=h)
    return dict(grid=grid, rgb=bev_rgb, valid=valid, floor_candidate=candidate, bounds=bounds,
                stats=dict(valid_cells=int(valid.sum()), floor_candidate_cells=int(candidate.sum()),
                           free_cells=int(safe.sum()), inflated_cells=int((grid==INFLATED).sum()),
                           unknown_cells=int((grid==UNKNOWN).sum())))
