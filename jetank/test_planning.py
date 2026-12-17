import argparse
import json
import math
import os

import cv2
import numpy as np

from mapping.costmap import build_costmap
from mapping.costmap import visualize_costmap
from path_planning.astar import astar


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--bev",
        required=True
    )

    parser.add_argument(
        "--calibration",
        default="configs/bev_calibration.json"
    )

    parser.add_argument(
        "--robot-width",
        type=float,
        required=True
    )

    parser.add_argument(
        "--robot-length",
        type=float,
        required=True
    )

    parser.add_argument(
        "--safety-margin",
        type=float,
        default=0.03
    )

    parser.add_argument(
        "--start-x",
        type=float,
        default=0.0
    )

    parser.add_argument(
        "--start-y",
        type=float,
        default=0.0
    )

    parser.add_argument(
        "--goal-x",
        type=float,
        default=0.75
    )

    parser.add_argument(
        "--goal-y",
        type=float,
        default=0.0
    )

    parser.add_argument(
        "--output",
        default="outputs/planning"
    )

    return parser.parse_args()


def world_to_grid(x, y, h, resolution, lateral_range):
    # X: Forward
    # Y: Left
    # Row: Far -> Near
    # Col: Left -> Right

    row = h - 1 - int(
        math.floor(x / resolution)
    )

    col = int(
        math.floor(
            (lateral_range - y) / resolution
        )
    )

    return row, col


def grid_to_world(row, col, h, resolution, lateral_range):
    x = (
        h - 1 - row + 0.5
    ) * resolution

    y = lateral_range - (
        col + 0.5
    ) * resolution

    return x, y


def path_length(path, resolution):
    distance = 0.0

    for i in range(len(path) - 1):
        dr = path[i + 1][0] - path[i][0]
        dc = path[i + 1][1] - path[i][1]

        distance += (
            math.hypot(dr, dc) * resolution
        )

    return distance


def draw_planning(costmap, path, start, goal):
    h, w = costmap.shape

    scale = 16

    image = visualize_costmap(costmap)

    image = cv2.resize(
        image,
        (w * scale, h * scale),
        interpolation=cv2.INTER_NEAREST
    )

    def to_pixel(node):
        r, c = node

        return (
            c * scale + scale // 2,
            r * scale + scale // 2
        )

    def in_bounds(node):
        r, c = node

        return (
            0 <= r < h and
            0 <= c < w
        )

    # Draw path
    for i in range(len(path) - 1):
        cv2.line(
            image,
            to_pixel(path[i]),
            to_pixel(path[i + 1]),
            (255, 255, 255),
            3,
            cv2.LINE_AA
        )

    # Draw start
    if in_bounds(start):
        cv2.circle(
            image,
            to_pixel(start),
            6,
            (255, 255, 0),
            -1
        )

    # Draw goal
    if in_bounds(goal):
        cv2.circle(
            image,
            to_pixel(goal),
            6,
            (255, 0, 255),
            -1
        )

    # Add status and legend
    image = cv2.copyMakeBorder(
        image,
        45,
        85,
        0,
        0,
        cv2.BORDER_CONSTANT,
        value=(30, 30, 30)
    )

    status = "PATH FOUND" if path else "NO PATH"

    status_color = (
        (70, 220, 70)
        if path
        else (0, 0, 255)
    )

    cv2.putText(
        image,
        status,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        status_color,
        2
    )

    legend_y = image.shape[0] - 65

    legends = [
        ("Free", (70, 180, 70)),
        ("Inflation", (0, 165, 255)),
        ("Blocked", (0, 0, 220)),
        ("Unknown", (65, 65, 65)),
        ("Start", (255, 255, 0)),
        ("Goal", (255, 0, 255))
    ]

    for i, (name, color) in enumerate(legends):
        x = 10 + (i % 3) * (image.shape[1] // 3)
        y = legend_y + (i // 3) * 30

        cv2.rectangle(
            image,
            (x, y),
            (x + 12, y + 12),
            color,
            -1
        )

        cv2.putText(
            image,
            name,
            (x + 18, y + 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1
        )

    return image


def main():
    args = parse_args()

    if args.robot_width <= 0 or args.robot_length <= 0:
        raise ValueError("Invalid robot dimensions")

    if args.safety_margin < 0:
        raise ValueError("Invalid safety margin")

    if not os.path.isfile(args.bev):
        raise FileNotFoundError(args.bev)

    # Load calibration
    with open(args.calibration, "r") as f:
        config = json.load(f)

    resolution = config["resolution_m_per_cell"]
    forward_range = config["forward_range_m"]
    lateral_range = config["lateral_half_range_m"]

    # Load BEV
    bev = np.load(args.bev)

    if bev.ndim != 2:
        raise ValueError("BEV must be a 2D grid")

    h, w = bev.shape

    expected_shape = (
        int(round(forward_range / resolution)),
        int(round(2 * lateral_range / resolution))
    )

    if bev.shape != expected_shape:
        raise ValueError(
            "BEV shape mismatch: {} != {}".format(
                bev.shape,
                expected_shape
            )
        )

    print("=" * 50)
    print("[BEV SHAPE]", bev.shape)
    print("[BEV VALUES]", np.unique(bev))
    print("[RESOLUTION]", resolution)
    print("[FORWARD RANGE]", forward_range)
    print("[LATERAL RANGE]", lateral_range)

    # Conservative circular footprint
    # Assumes the robot reference point is its center
    robot_radius = math.hypot(
        args.robot_width / 2.0,
        args.robot_length / 2.0
    )

    print("[ROBOT WIDTH]", args.robot_width)
    print("[ROBOT LENGTH]", args.robot_length)
    print("[ROBOT RADIUS]", robot_radius)
    print("[SAFETY MARGIN]", args.safety_margin)

    # Generate costmap
    costmap = build_costmap(
        bev,
        resolution,
        robot_radius,
        args.safety_margin
    )

    total = costmap.size

    for name, value in [
        ("FREE", 0),
        ("INFLATED", 80),
        ("BLOCKED", 100),
        ("UNKNOWN", 255)
    ]:
        ratio = (
            np.count_nonzero(costmap == value)
            / float(total)
            * 100.0
        )

        print(
            "[{}] {:.2f}%".format(
                name,
                ratio
            )
        )

    # Convert metric coordinates to grid coordinates
    start = world_to_grid(
        args.start_x,
        args.start_y,
        h,
        resolution,
        lateral_range
    )

    goal = world_to_grid(
        args.goal_x,
        args.goal_y,
        h,
        resolution,
        lateral_range
    )

    print("[START GRID]", start)
    print("[GOAL GRID]", goal)

    # A* path planning
    path = astar(
        costmap,
        start,
        goal
    )

    # Convert grid path to metric path
    path_world = []

    for r, c in path:
        x, y = grid_to_world(
            r,
            c,
            h,
            resolution,
            lateral_range
        )

        path_world.append([x, y])

    if path:
        print("[PATH FOUND]")
        print("[PATH POINTS]", len(path))
        print(
            "[PATH LENGTH] {:.3f} m".format(
                path_length(path, resolution)
            )
        )

    else:
        print("[NO_PATH]")

    # Visualization
    image = draw_planning(
        costmap,
        path,
        start,
        goal
    )

    # Save outputs
    os.makedirs(
        args.output,
        exist_ok=True
    )

    np.save(
        os.path.join(args.output, "costmap.npy"),
        costmap
    )

    np.save(
        os.path.join(args.output, "path.npy"),
        np.asarray(
            path,
            dtype=np.int32
        ).reshape(-1, 2)
    )

    np.save(
        os.path.join(args.output, "path_world.npy"),
        np.asarray(
            path_world,
            dtype=np.float32
        ).reshape(-1, 2)
    )

    cv2.imwrite(
        os.path.join(args.output, "planning.png"),
        image
    )

    result = {
        "status": "PATH_FOUND" if path else "NO_PATH",
        "start_grid": list(start),
        "goal_grid": list(goal),
        "path_length_m": path_length(path, resolution),
        "path_grid": [list(node) for node in path],
        "path_world_m": path_world
    }

    with open(
        os.path.join(args.output, "result.json"),
        "w"
    ) as f:
        json.dump(result, f, indent=4)

    print("[SAVE]", args.output)
    print("=" * 50)


if __name__ == "__main__":
    main()