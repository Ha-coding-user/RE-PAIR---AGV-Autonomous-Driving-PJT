"""Click four measured floor corners on a saved, full 320x240 camera JPG.
Run on Windows with a desktop (OpenCV GUI). No Jetson dependencies.
"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--image', required=True)
    p.add_argument('--output', default='jetank/configs/bev_calibration.json')
    p.add_argument('--near', type=float, required=True, help='near edge distance forward (meters)')
    p.add_argument('--far', type=float, required=True, help='far edge distance forward (meters)')
    p.add_argument('--half-width', type=float, required=True, help='distance from centerline to each lateral corner in meters')
    p.add_argument('--resolution', type=float, default=0.05)
    p.add_argument('--forward-range', type=float, default=2.0)
    p.add_argument('--lateral-range', type=float, default=1.5, help='half of lateral map span, meters')
    args = p.parse_args()
    if not (0 < args.near < args.far <= args.forward_range and
            0 < args.half_width <= args.lateral_range and args.resolution > 0):
        p.error('Require 0 < near < far <= forward-range, 0 < half-width <= lateral-range, resolution > 0')
    image = cv2.imread(args.image)
    if image is None:
        p.error('Cannot read image: {}'.format(args.image))
    if image.shape[:2] != (240, 320):
        p.error('Expected 320x240 image; got {}x{}'.format(image.shape[1], image.shape[0]))
    names = ['NEAR-LEFT', 'NEAR-RIGHT', 'FAR-RIGHT', 'FAR-LEFT']
    points = []
    def click(event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append([float(x), float(y)])
    cv2.namedWindow('BEV calibration')
    cv2.setMouseCallback('BEV calibration', click)
    print('Mark FOUR physically measured coplanar floor points in order:')
    print('1 NEAR-LEFT, 2 NEAR-RIGHT, 3 FAR-RIGHT, 4 FAR-LEFT')
    print('Left/right are relative to robot heading; press R to reset, Enter to save, Esc to cancel.')
    while True:
        view = image.copy()
        for i, pt in enumerate(points):
            xy = tuple(int(a) for a in pt)
            cv2.circle(view, xy, 4, (0, 255, 255), -1)
            cv2.putText(view, str(i+1), (xy[0]+5, xy[1]-5), cv2.FONT_HERSHEY_SIMPLEX, .5, (0,0,255), 1)
        label = names[len(points)] if len(points) < 4 else 'Press Enter to save'
        cv2.putText(view, label, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, .43, (0,0,0), 3)
        cv2.putText(view, label, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, .43, (255,255,255), 1)
        cv2.imshow('BEV calibration', view)
        key = cv2.waitKey(50) & 0xff
        if key in (27, ord('q')):
            cv2.destroyAllWindows(); raise SystemExit('Cancelled')
        if key in (ord('r'), ord('R')):
            points[:] = []
        if key in (10, 13) and len(points) == 4:
            break
    cv2.destroyAllWindows()
    # world axes: x forward, y LEFT, both meters relative to the robot ground origin.
    world = [[args.near, args.half_width], [args.near, -args.half_width],
             [args.far, -args.half_width], [args.far, args.half_width]]
    source = np.array(points, dtype=np.float32)
    destination = np.array(world, dtype=np.float32)
    H = cv2.getPerspectiveTransform(source, destination)
    if not np.isfinite(H).all() or abs(np.linalg.det(H)) < 1e-12:
        raise RuntimeError('Degenerate points. Select a non-self-crossing floor quadrilateral.')
    reproj = cv2.perspectiveTransform(source.reshape(-1,1,2), H).reshape(-1,2)
    error = np.max(np.linalg.norm(reproj - destination, axis=1))
    print('Corner reprojection residual: {:.6f} m (does not verify physical measurement accuracy)'.format(error))
    result = {
        'image_width': 320, 'image_height': 240,
        'pixel_corners': points,
        'world_corners_m': world,
        'homography_image_to_ground_xy': H.tolist(),
        'resolution_m_per_cell': args.resolution,
        'forward_range_m': args.forward_range,
        'lateral_half_range_m': args.lateral_range,
        'notes': 'Use only while camera mounting and image size are unchanged. No obstacle clearance guaranteed.'
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print('Saved:', out.resolve())

if __name__ == '__main__':
    main()
