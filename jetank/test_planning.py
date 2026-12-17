import argparse
import json
import os
import math

import cv2
import numpy as np

from mapping.costmap import build_costmap
from mapping.costmap import visualize_costmap
from planning.astar import astar


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--bev", required=True)
    parser.add_argument(
        "--calibration",
        default="configs/bev_calibration.json"
    )

    parser.add_argument("--robot-width", type=float, required=True)
    parser.add_argument("--robot-length", type=float, required=True)
    parser.add_argument("--safety-margin", type=float, default=0.03)

    parser.add_argument("--start-x", type=float, default=0.0)
    parser.add_argument("--start-y", type=float, default=0.0)

    parser.add_argument("--goal-x", type=float, default=0.75)
    parser.add_argument("--goal-y", type=float, default=0.0)

    parser.add_argument("--output", default="outputs/planning")

    args = parser.parse_args()

    with open(args.calibration, "r") as f:
        config = json.load(f)

    resolution = config["resolution_m_per_cell"]
    forward_range = config["forward_range_m"]
    lateral_range = config["lateral_half_range_m"]

    bev = np.load(args.bev)

    h, w = bev.shape

    print("[BEV SHAPE]", bev.shape)
    print("[BEV VALUES]", np.unique(bev))

    if args.robot_width <= 0 or args.robot_length <= 0:
        raise ValueError("Invalid robot dimensions")

    # Conservative circular footprint.
    robot_radius = math.hypot(
        args.robot_width / 2,
        args.robot_length / 2
    )

    costmap = build_costmap(
        bev,
        resolution,
        robot_radius,
        args.safety_margin
    )

    def world_to_grid(x, y):
        # X: forward, Y: left
        # Assumes far = top, left = left.
        row = h - 1 - int(math.floor(x / resolution))
        col = int(math.floor((lateral_range - y) / resolution))

        return row, col

    start = world_to_grid(
        args.start_x,
        args.start_y
    )

    goal = world_to_grid(
        args.goal_x,
        args.goal_y
    )

    print("[RESOLUTION]", resolution)
    print("[FORWARD RANGE]", forward_range)
    print("[ROBOT RADIUS]", robot_radius)
    print("[START]", start)
    print("[GOAL]", goal)

    path = astar(costmap, start, goal)

    image = visualize_costmap(costmap)

    scale = 12

    image = cv2.resize(
        image,
        (w * scale, h * scale),
        interpolation=cv2.INTER_NEAREST
    )

    def pixel(node):
        r, c = node

        return (
            c * scale + scale // 2,
            r * scale + scale // 2
        )

    if path:
        print("[PATH FOUND] cells={}".format(len(path)))

        distance = 0.0

        for i in range(len(path) - 1):
            cv2.line(
                image,
                pixel(path[i]),
                pixel(path[i + 1]),
                (255, 255, 255),
                3
            )

            distance += math.hypot(
                path[i + 1][0] - path[i][0],
                path[i + 1][1] - path[i][1]
            ) * resolution

        print("[PATH LENGTH] {:.3f} m".format(distance))

    else:
        print("[NO_PATH] Start/goal blocked or disconnected")

    for node, color in [
        (start, (255, 255, 0)),
        (goal, (255, 0, 255))
    ]:
        r, c = node

        if 0 <= r < h and 0 <= c < w:
            cv2.circle(
                image,
                pixel(node),
                5,
                color,
                -1
            )

    os.makedirs(args.output, exist_ok=True)

    np.save(
        os.path.join(args.output, "costmap.npy"),
        costmap
    )

    np.save(
        os.path.join(args.output, "path.npy"),
        np.asarray(path, dtype=np.int32).reshape(-1, 2)
    )

    cv2.imwrite(
        os.path.join(args.output, "planning.png"),
        image
    )

    print("[SAVE]", args.output)


if __name__ == "__main__":
    main()