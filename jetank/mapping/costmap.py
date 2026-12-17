import cv2
import numpy as np
import math

FREE = 0
INFLATED = 80
BLOCKED = 100
UNKNOWN = 255


def build_costmap(bev, resolution, robot_radius, safety_margin):
    if bev.ndim != 2:
        raise ValueError("BEV must be a 2D grid")

    if resolution <= 0 or robot_radius <= 0 or safety_margin < 0:
        raise ValueError("Invalid footprint parameters")

    if not np.isin(bev, [0, 128, 255]).all():
        raise ValueError("Unexpected BEV values")

    costmap = np.full(bev.shape, UNKNOWN, dtype=np.uint8)

    costmap[bev == 0] = FREE
    costmap[bev == 128] = BLOCKED

    # Inflate non-floor and unknown regions.
    radius = int(math.ceil(
        (robot_radius + safety_margin) / resolution
    ))

    blocked = (costmap != FREE).astype(np.uint8)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (2 * radius + 1, 2 * radius + 1)
    )

    inflated = cv2.dilate(
        blocked,
        kernel,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=1
    )

    costmap[(costmap == FREE) & (inflated > 0)] = INFLATED

    return costmap


def visualize_costmap(costmap):
    h, w = costmap.shape
    image = np.zeros((h, w, 3), dtype=np.uint8)

    image[costmap == FREE] = (70, 180, 70)
    image[costmap == INFLATED] = (0, 165, 255)
    image[costmap == BLOCKED] = (0, 0, 220)
    image[costmap == UNKNOWN] = (65, 65, 65)

    return image