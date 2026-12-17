"""Metric planar odometry from matched floor pixels. Pose maps body to world."""
import math
import cv2
import numpy as np


def rotation(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s], [s, c]])


class FloorMotion:
    def __init__(self, bev):
        self.bev = bev
        self.previous = None

    def update(self, frame, mask):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        valid = cv2.erode((mask == 1).astype(np.uint8) * self.bev.roi,
                          np.ones((5, 5), np.uint8))
        points = cv2.goodFeaturesToTrack(gray, 200, .015, 5, mask=valid)
        if points is None or len(points) < 10:
            return None
        old = self.previous
        self.previous = gray, points
        if old is None:
            return np.zeros(2), 0.
        image, a = old
        b, ok, _ = cv2.calcOpticalFlowPyrLK(image, gray, a, None)
        if b is None:
            return None
        back, good, _ = cv2.calcOpticalFlowPyrLK(gray, image, b, None)
        if back is None:
            return None
        x, y = np.rint(b[:, 0]).astype(int).T
        use = (ok[:, 0] & good[:, 0]).astype(bool)
        use &= np.linalg.norm((back-a)[:, 0], axis=1) < 1.
        use &= (x >= 0) & (x < gray.shape[1]) & (y >= 0) & (y < gray.shape[0])
        use[use] = valid[y[use], x[use]] > 0
        if use.sum() < 10:
            return None

        def ground(p):
            grid = cv2.perspectiveTransform(p[use], self.bev.H)[:, 0]
            return np.array([self.bev.forward, self.bev.half_width]) - (
                grid[:, ::-1] + .5) * self.bev.res

        # Static floor landmarks transform from current to previous body frame.
        src, dst = ground(b), ground(a)
        m, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                                ransacReprojThreshold=.018)
        if m is None or inliers.sum() < max(8, .7*len(src)):
            return None
        keep = inliers[:, 0].astype(bool)
        yaw = math.atan2(m[1, 0], m[0, 0])
        delta = np.median(dst[keep] - src[keep].dot(rotation(yaw).T), axis=0)
        if (not .96 < np.linalg.norm(m[:, 0]) < 1.04 or abs(yaw) > .25 or
                not np.linalg.norm(delta) < .12 or
                np.linalg.norm(np.ptp(src[keep], axis=0)) < .12):
            return None
        return delta, yaw
