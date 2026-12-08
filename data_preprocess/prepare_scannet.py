"""Extract a small subset of frames from an official ScanNet v2 .sens file.

Supports the common ScanNet v2 JPEG color + zlib uint16 depth streams.
This is a Python 3 minimal extractor; no legacy Python 2 dependencies.
"""
import argparse
import json
import struct
import zlib
from pathlib import Path

import cv2
import numpy as np


def read_exact(f, n):
    result = f.read(n)
    if len(result) != n:
        raise EOFError(f"Unexpected end of .sens: wanted {n} bytes")
    return result


def unpack(f, fmt):
    return struct.unpack('<' + fmt, read_exact(f, struct.calcsize('<' + fmt)))


def read_mat4(f):
    return np.array(unpack(f, '16f'), dtype=np.float64).reshape(4, 4)


def read_header(f):
    version, = unpack(f, 'I')
    if version != 4:
        raise ValueError(f"Expected ScanNet .sens version 4, got {version}")
    name_bytes, = unpack(f, 'Q')
    if name_bytes > 4096:
        raise ValueError('Invalid sensor-name length')
    name = read_exact(f, name_bytes).decode('utf-8', errors='replace')
    mats = {key: read_mat4(f) for key in (
        'intrinsic_color', 'extrinsic_color', 'intrinsic_depth', 'extrinsic_depth'
    )}
    color_compression, depth_compression = unpack(f, '2i')
    color_w, color_h, depth_w, depth_h = unpack(f, '4I')
    depth_shift, = unpack(f, 'f')
    frame_count, = unpack(f, 'Q')
    if color_compression != 2 or depth_compression != 1:
        raise NotImplementedError(
            f'Only JPEG color (2) and zlib uint16 depth (1) supported; '
            f'found {color_compression}, {depth_compression}'
        )
    if not (0 < depth_shift < 100000):
        raise ValueError(f'Invalid depth shift {depth_shift}')
    return dict(name=name, mats=mats, color_width=color_w, color_height=color_h,
                depth_width=depth_w, depth_height=depth_h, depth_shift=depth_shift,
                frame_count=frame_count)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sens', required=True, help='Path to sceneXXXX_XX.sens')
    ap.add_argument('--output_dir', default=None,
                    help='Default: datasets/ScanNet/<scene_name>')
    ap.add_argument('--stride', type=int, default=30,
                    help='Extract every N-th frame')
    ap.add_argument('--count', type=int, default=20,
                    help='Maximum number of extracted frames')
    ap.add_argument('--start', type=int, default=0)
    args = ap.parse_args()
    if args.stride <= 0 or args.count <= 0 or args.start < 0:
        ap.error('stride and count must be positive, start must be nonnegative')
    src = Path(args.sens).resolve()
    if not src.is_file():
        raise FileNotFoundError(src)
    root = Path(__file__).resolve().parents[1]
    out = (Path(args.output_dir) if args.output_dir else
           root / 'datasets' / 'ScanNet' / src.stem).resolve()
    for folder in ('color', 'depth', 'pose', 'intrinsic'):
        (out / folder).mkdir(parents=True, exist_ok=True)

    with src.open('rb') as f:
        h = read_header(f)
        for key, mat in h['mats'].items():
            np.savetxt(out / 'intrinsic' / (key + '.txt'), mat, fmt='%.10g')
        exported = []
        for i in range(h['frame_count']):
            pose = read_mat4(f)
            time_color, time_depth, color_size, depth_size = unpack(f, '4Q')
            selected = i >= args.start and (i - args.start) % args.stride == 0
            if selected and len(exported) < args.count:
                jpg_bytes = read_exact(f, color_size)
                compressed_depth = read_exact(f, depth_size)
                image = cv2.imdecode(np.frombuffer(jpg_bytes, np.uint8), cv2.IMREAD_COLOR)
                if image is None or image.shape[:2] != (h['color_height'], h['color_width']):
                    raise ValueError(f'Could not decode RGB frame {i}')
                depth_bytes = zlib.decompress(compressed_depth)
                depth = np.frombuffer(depth_bytes, dtype='<u2').reshape(
                    h['depth_height'], h['depth_width'])
                if not cv2.imwrite(str(out / 'color' / f'{i}.jpg'), image):
                    raise IOError(f'Cannot save RGB frame {i}')
                if not cv2.imwrite(str(out / 'depth' / f'{i}.png'), depth):
                    raise IOError(f'Cannot save depth frame {i}')
                np.savetxt(out / 'pose' / f'{i}.txt', pose, fmt='%.10g')
                exported.append(i)
                print(f'Exported {i} ({len(exported)}/{args.count})')
                if len(exported) >= args.count:
                    break
            else:
                f.seek(color_size + depth_size, 1)

    metadata = dict(scene_id=src.stem, source=str(src), sensor=h['name'],
                    color_size=[h['color_width'], h['color_height']],
                    depth_size=[h['depth_width'], h['depth_height']],
                    depth_shift=h['depth_shift'], frame_ids=exported,
                    pose_convention='camera_to_world',
                    note='Color/depth need registration; do not resize depth as RGB.')
    (out / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(f'Finished: {len(exported)} frames at {out}')


if __name__ == '__main__':
    main()
