import math

import cv2
import numpy as np


FREE = 0
INFLATED = 80
BLOCKED = 100
UNKNOWN = 255


def build_costmap(
    bev,
    resolution,
    robot_radius,
    safety_margin=0.03
):
    if bev.ndim != 2:
        raise ValueError("BEV must be a 2D grid")

    if resolution <= 0:
        raise ValueError("Invalid resolution")

    if robot_radius <= 0 or safety_margin < 0:
        raise ValueError("Invalid footprint parameters")

    if not np.isin(bev, [0, 128, 255]).all():
        raise ValueError(
            "Unexpected BEV values: {}".format(np.unique(bev))
        )

    # Initialize costmap
    costmap = np.full(
        bev.shape,
        UNKNOWN,
        dtype=np.uint8
    )

    # BEV -> Costmap
    costmap[bev == 0] = FREE
    costmap[bev == 128] = BLOCKED
    costmap[bev == 255] = UNKNOWN

    # Conservative inflation radius, including cell extent
    inflation_radius = robot_radius + safety_margin

    radius_cells = int(
        math.ceil(inflation_radius / resolution + math.sqrt(2))
    )

    # Non-floor and unknown are not traversable
    blocked = (costmap != FREE).astype(np.uint8)

    # Inflation kernel
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (
            radius_cells * 2 + 1,
            radius_cells * 2 + 1
        )
    )

    inflated = cv2.dilate(
        blocked,
        kernel,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=1
    )

    inflation_mask = (
        (costmap == FREE) &
        (inflated > 0)
    )

    costmap[inflation_mask] = INFLATED

    return costmap


def visualize_costmap(costmap):
    h, w = costmap.shape

    image = np.zeros(
        (h, w, 3),
        dtype=np.uint8
    )

    # BGR colors
    image[costmap == FREE] = (70, 180, 70)
    image[costmap == INFLATED] = (0, 165, 255)
    image[costmap == BLOCKED] = (0, 0, 220)
    image[costmap == UNKNOWN] = (65, 65, 65)

    return image