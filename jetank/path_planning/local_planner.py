import math
import json

import numpy as np

from mapping.costmap import build_costmap
from path_planning.astar import astar


class LocalPlanner:

    def __init__(self, calibration_path, planning_path):

        with open(calibration_path, "r") as f:
            self.calibration = json.load(f)

        with open(planning_path, "r") as f:
            self.config = json.load(f)

        self.resolution = self.calibration[
            "resolution_m_per_cell"
        ]

        self.forward_range = self.calibration[
            "forward_range_m"
        ]

        self.lateral_range = self.calibration[
            "lateral_half_range_m"
        ]

        self.height = int(round(
            self.forward_range / self.resolution
        ))

        self.width = int(round(
            2 * self.lateral_range / self.resolution
        ))

        self.robot_width = self.config["robot_width_m"]
        self.robot_length = self.config["robot_length_m"]
        self.safety_margin = self.config["safety_margin_m"]

        self.robot_radius = math.hypot(
            self.robot_width / 2.0,
            self.robot_length / 2.0
        )

    def world_to_grid(self, x, y):

        row = self.height - 1 - int(
            math.floor(x / self.resolution)
        )

        col = int(math.floor(
            (self.lateral_range - y) / self.resolution
        ))

        return row, col

    def grid_to_world(self, row, col):

        x = (
            self.height - 1 - row + 0.5
        ) * self.resolution

        y = self.lateral_range - (
            col + 0.5
        ) * self.resolution

        return x, y

    def in_bounds(self, node):

        row, col = node

        return (
            0 <= row < self.height
            and 0 <= col < self.width
        )

    def get_path_length(self, path):

        length = 0.0

        for i in range(len(path) - 1):

            dr = path[i + 1][0] - path[i][0]
            dc = path[i + 1][1] - path[i][1]

            length += math.hypot(
                dr, dc
            ) * self.resolution

        return length

    def plan(self, bev, start_xy=None, goal_xy=None):

        if bev.shape != (self.height, self.width):
            raise ValueError(
                "Invalid BEV shape: {}".format(bev.shape)
            )

        if start_xy is None:
            start_xy = (
                self.config["start_x_m"],
                self.config["start_y_m"]
            )

        if goal_xy is None:
            goal_xy = (
                self.config["goal_x_m"],
                self.config["goal_y_m"]
            )

        costmap = build_costmap(
            bev,
            self.resolution,
            self.robot_radius,
            self.safety_margin
        )

        start = self.world_to_grid(*start_xy)
        goal = self.world_to_grid(*goal_xy)

        path = []
        status = "NO_PATH"

        if not self.in_bounds(start):

            status = "START_OUT_OF_BOUNDS"

        elif not self.in_bounds(goal):

            status = "GOAL_OUT_OF_BOUNDS"

        elif costmap[start] != 0:

            status = "START_BLOCKED"

        elif costmap[goal] != 0:

            status = "GOAL_BLOCKED"

        else:

            path = astar(costmap, start, goal)

            if path:
                status = "PATH_FOUND"

        path_world = [
            self.grid_to_world(r, c)
            for r, c in path
        ]

        return {
            "status": status,
            "costmap": costmap,
            "start": start,
            "goal": goal,
            "path": path,
            "path_world": path_world,
            "path_length_m": self.get_path_length(path),
            "free_ratio": float(
                np.count_nonzero(costmap == 0)
            ) / costmap.size
        }