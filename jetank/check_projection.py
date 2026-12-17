"""Verify held-out floor marks. CSV rows: u_px,v_px,x_forward_m,y_left_m."""
import argparse
import json

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv")
    parser.add_argument("--calibration", default="configs/bev_calibration.json")
    args = parser.parse_args()
    with open(args.calibration) as f:
        cfg = json.load(f)
    points = np.loadtxt(args.csv, delimiter=",", ndmin=2)
    if points.shape[1] != 4 or not np.isfinite(points).all():
        parser.error("Expected finite u,v,x,y")
    pixels = np.column_stack((points[:, :2], np.ones(len(points))))
    q = pixels.dot(np.asarray(cfg["homography_image_to_ground_xy"]).T)
    xy = q[:, :2] / q[:, 2:]
    errors = np.linalg.norm(xy - points[:, 2:], axis=1)
    for prediction, error in zip(xy, errors):
        print("xy={} error={:.1f}cm".format(prediction, error*100))
    print("max={:.1f}cm".format(errors.max()*100))
    return int(not np.all(errors <= .05))


if __name__ == "__main__":
    raise SystemExit(main())
