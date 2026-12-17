"""Calibrated flat-floor homography -> local BEV; does NOT classify obstacles."""
import json
import cv2
import numpy as np


class FloorBEV(object):
    def __init__(self, calibration_path):
        with open(calibration_path, 'r') as f:
            cfg = json.load(f)
        self.width_img = int(cfg['image_width'])
        self.height_img = int(cfg['image_height'])
        self.res = float(cfg['resolution_m_per_cell'])
        self.forward = float(cfg['forward_range_m'])
        self.half_width = float(cfg['lateral_half_range_m'])
        self.rows = int(round(self.forward / self.res))
        self.cols = int(round(2 * self.half_width / self.res))
        if (abs(self.rows*self.res-self.forward) > 1e-6 or
                abs(self.cols*self.res-2*self.half_width) > 1e-6):
            raise ValueError('Choose whole-cell map dimensions')
        if min(self.rows, self.cols) <= 0 or self.rows * self.cols > 1000000:
            raise ValueError('Unsafe BEV grid dimensions')
        img_to_xy = np.array(cfg['homography_image_to_ground_xy'], dtype=np.float64)
        if img_to_xy.shape != (3, 3) or not np.isfinite(img_to_xy).all():
            raise ValueError('Bad homography')
        # Ground x increases FORWARD; world y increases LEFT.
        # BEV image pixel x (column) increases toward robot RIGHT; row increases toward robot REAR.
        xy_to_grid = np.array([[0., -1./self.res, self.half_width/self.res],
                               [-1./self.res, 0., self.forward/self.res],
                               [0., 0., 1.]], dtype=np.float64)
        xy_to_grid[:2, 2] -= .5
        self.H = np.dot(xy_to_grid, img_to_xy)
        corners = np.asarray(cfg['pixel_corners'], dtype=np.float32)
        if corners.shape != (4, 2):
            raise ValueError('Expected four pixel corners')
        self.roi = np.zeros((self.height_img, self.width_img), dtype=np.uint8)
        cv2.fillConvexPoly(self.roi, np.round(corners).astype(np.int32), 255)
        # Limit this first calibration stage to measured floor quadrilateral.
        self.grid_roi = cv2.warpPerspective(self.roi, self.H, (self.cols, self.rows),
                                             flags=cv2.INTER_NEAREST, borderValue=0) != 0

    def project(self, mask):
        if not np.isin(mask, [0, 1]).all():
            raise ValueError('Expected binary 0/1 floor mask')
        if mask.shape != (self.height_img, self.width_img):
            raise ValueError('Mask size does not match calibration')
        # 255 unknown; 128 visible but not floor (NOT confirmed occupied); 0 observed floor.
        projected = cv2.warpPerspective(mask.astype(np.uint8), self.H, (self.cols, self.rows),
                                        flags=cv2.INTER_NEAREST, borderValue=0)
        grid = np.full((self.rows, self.cols), 255, dtype=np.uint8)
        grid[self.grid_roi] = 128
        grid[self.grid_roi & (projected == 1)] = 0
        return grid

    def render(self, grid, width=320, height=240):
        bgr = np.zeros((self.rows, self.cols, 3), dtype=np.uint8)
        bgr[grid == 255] = (64, 64, 64)  # unknown
        bgr[grid == 128] = (0, 190, 230)  # not-floor evidence; no occupancy assertion
        bgr[grid == 0] = (60, 175, 60)  # observed floor
        bgr = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_NEAREST)
        # Robot at rear center, looking UP
        cx, cy = width//2, height-1
        cv2.circle(bgr, (cx, cy), 5, (255,255,255), -1)
        cv2.arrowedLine(bgr, (cx, cy-5), (cx, max(0, cy-37)), (255,255,255), 1, tipLength=0.3)
        cv2.putText(bgr, 'Floor=Green  NotFloor=Yellow', (5, 14),
                    cv2.FONT_HERSHEY_SIMPLEX, .33, (255,255,255), 1)
        cv2.putText(bgr, 'Unknown=Gray', (5, 28), cv2.FONT_HERSHEY_SIMPLEX, .35, (255,255,255), 1)
        cv2.putText(bgr, '0-{:.1f}m ahead'.format(self.forward), (5, height-10),
                    cv2.FONT_HERSHEY_SIMPLEX, .43, (255,255,255), 1)
        return bgr
