"""Load extracted ScanNet frames, actual intrinsics/extrinsics and poses."""
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class ScanNetDataset(Dataset):
    def __init__(self, scene_dir, image_size=(240, 320)):
        self.root = Path(scene_dir)
        self.height, self.width = image_size
        metadata_path = self.root / 'metadata.json'
        if not metadata_path.exists():
            raise FileNotFoundError(
                f'{metadata_path} missing. Use prepare_scannet.py on a .sens file.')
        self.meta = json.loads(metadata_path.read_text(encoding='utf-8'))
        intrinsic_dir = self.root / 'intrinsic'
        self.K_color_native = np.loadtxt(intrinsic_dir / 'intrinsic_color.txt')[:3, :3]
        self.K_depth_native = np.loadtxt(intrinsic_dir / 'intrinsic_depth.txt')[:3, :3]
        self.T_sensor_color = np.loadtxt(intrinsic_dir / 'extrinsic_color.txt')
        self.T_sensor_depth = np.loadtxt(intrinsic_dir / 'extrinsic_depth.txt')
        for key, value in [('K_color', self.K_color_native),
                           ('K_depth', self.K_depth_native)]:
            if value.shape != (3, 3) or not np.isfinite(value).all() or value[0, 0] <= 0 or value[1, 1] <= 0:
                raise ValueError(f'Invalid {key}')
        for key, value in [('T_sensor_color', self.T_sensor_color),
                           ('T_sensor_depth', self.T_sensor_depth)]:
            if value.shape != (4, 4) or not np.isfinite(value).all() or abs(np.linalg.det(value[:3, :3])) < 1e-8:
                raise ValueError(f'Invalid {key}; cannot align depth and RGB')
        # ScanNet sensor extrinsics transform color/depth cameras into sensor coordinates.
        self.T_color_depth = np.linalg.inv(self.T_sensor_color) @ self.T_sensor_depth
        self.frames = []
        for p in sorted((self.root / 'color').glob('*.jpg'), key=lambda q: int(q.stem)):
            dep = self.root / 'depth' / (p.stem + '.png')
            pose = self.root / 'pose' / (p.stem + '.txt')
            if dep.exists() and pose.exists():
                self.frames.append((p, dep, pose))
        if not self.frames:
            raise RuntimeError(f'No complete RGB/depth/pose triplets at {self.root}')

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, idx):
        color_path, depth_path, pose_path = self.frames[idx]
        bgr = cv2.imread(str(color_path), cv2.IMREAD_COLOR)
        depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
        if bgr is None or depth is None or depth.ndim != 2 or depth.dtype != np.uint16:
            raise ValueError(f'Cannot load RGB or uint16 depth: {color_path}')
        raw_h, raw_w = bgr.shape[:2]
        expected = self.meta['color_size']
        if (raw_w, raw_h) != tuple(expected):
            raise ValueError(f'Color frame size {raw_w}x{raw_h} differs from metadata {expected}')
        depth_w, depth_h = self.meta['depth_size']
        if depth.shape != (depth_h, depth_w):
            raise ValueError('Depth frame shape differs from metadata')
        rgb = cv2.cvtColor(cv2.resize(bgr, (self.width, self.height)), cv2.COLOR_BGR2RGB)
        K_color = self.K_color_native.copy()
        K_color[0, :] *= self.width / raw_w
        K_color[1, :] *= self.height / raw_h
        # Keep original depth pixels and their native depth K for correct calibration.
        meters = depth.astype(np.float32) / float(self.meta['depth_shift'])
        pose = np.loadtxt(pose_path)
        if pose.shape != (4, 4) or not np.isfinite(pose).all() or abs(np.linalg.det(pose[:3, :3])) < 1e-8:
            raise ValueError(f'Invalid camera-to-world pose: {pose_path}')
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        tensor = torch.from_numpy(((rgb.astype(np.float32) / 255 - mean) / std).transpose(2, 0, 1).copy())
        return dict(image=tensor, rgb=rgb, depth_m=meters,
                    K_color=K_color, K_depth=self.K_depth_native.copy(),
                    T_color_depth=self.T_color_depth.copy(),
                    T_world_color=pose, frame_id=color_path.stem)
