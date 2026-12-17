"""Persistent camera BEV in metres, x forward and y left at yaw zero."""
import math
from pathlib import Path

import cv2
import numpy as np

from control.pure_pursuit import arc_free, pursuit
from mapping.costmap import build_costmap, visualize_costmap
from mapping.floor_motion import FloorMotion, rotation
from path_planning.astar import astar


class Navigation:
    def __init__(self, bev, planner, cfg, start, end, yaw=0., source=None):
        self.bev, self.planner, self.cfg = bev, planner, cfg
        self.resolution = bev.res
        self.motion = FloorMotion(bev)
        self.xy = np.array(start, dtype=float)
        self.yaw = math.radians(yaw)
        self.goal = None if end is None else np.array(end, dtype=float)
        if not np.isfinite([*start, yaw, *([] if end is None else end)]).all():
            raise ValueError("Invalid coordinates")
        self.center = self.xy.copy()
        n = int(math.ceil(6 / bev.res))
        if n > 1500:
            raise ValueError("Map resolution too fine")
        self.grid = np.full((2*n+1, 2*n+1), 255, np.uint8)
        if source:
            with np.load(source, allow_pickle=False) as data:
                grid = data["grid"]
                if (grid.shape != self.grid.shape or data["resolution"].item() != bev.res
                        or not np.isin(grid, [0, 128, 255]).all()):
                    raise ValueError("Incompatible map")
                self.center = data["center"]
                if self.center.shape != (2,) or not np.isfinite(self.center).all():
                    raise ValueError("Invalid map center")
                self.grid[:] = grid
        self.origin = self.center + n * bev.res
        self.start = self.cell(self.xy)
        self.trail = [self.start]
        self.route = []
        self.failed = False
        self.preview = None
        self.first = True
        self.current = np.full((bev.rows, bev.cols), 255, np.uint8)
        self.cost = self.grid.copy()
        if not self.in_bounds(self.start) or (end is not None and not self.in_bounds(self.cell(end))):
            raise ValueError("Start or end outside 12 m map")

    def cell(self, xy):
        return tuple(np.rint((self.origin - xy) / self.resolution).astype(int))

    def world_to_grid(self, x, y):
        return self.cell(self.xy + rotation(self.yaw).dot([x, y]))

    def in_bounds(self, node):
        return all(0 <= i < len(self.grid) for i in node)

    def integrate(self):
        # Inverse sampling keeps adjacent observed cells connected during turns.
        r = self.resolution
        radius = int(math.ceil(math.hypot(self.bev.forward, self.bev.half_width)/r))+2
        i, j = self.cell(self.xy)
        top, left = max(i-radius, 0), max(j-radius, 0)
        patch = self.grid[top:i+radius, left:j+radius]
        a, b = np.indices(patch.shape)
        x, y = rotation(-self.yaw).dot(
            ((self.origin-self.xy)/r - [top, left])[:, None] - np.array([a.ravel(), b.ravel()]))
        rows = self.bev.rows-1-np.floor(x).astype(int)
        cols = np.floor(self.bev.cols/2.-y).astype(int)
        visible = (rows >= 0) & (rows < self.bev.rows) & (cols >= 0) & (cols < self.bev.cols)
        values = np.full(x.shape, 255, np.uint8)
        values[visible] = self.current[rows[visible], cols[visible]]
        if self.first:
            c = self.planner.config
            front = c["verified_clear_front_m"]
            half = c["verified_clear_half_width_m"]
            if front > 0 and half > 0:
                rear = r * math.ceil((self.planner.robot_radius + self.planner.safety_margin)
                                      / r + math.sqrt(2))
                clear = ((x*r >= -rear) & (x*r < front) & (abs(y*r) < half)
                         & (patch.ravel() == 255) & (values == 255))
                values[clear] = 0
            self.first = False
        values = values.reshape(patch.shape)
        patch[values != 255] = values[values != 255]
        self.cost = build_costmap(self.grid, r, self.planner.robot_radius,
                                  self.planner.safety_margin)

    def step(self, frame, mask):
        self.route = []
        self.current = self.bev.project(mask)
        self.preview = (frame, mask)
        motion = None if self.failed else self.motion.update(frame, mask)
        if motion is None and self.first and not self.failed:
            # Render the known initial pose even without sufficient texture.
            self.integrate()
        if motion is None:
            self.failed = True
            return "TRACKING_LOST", 0., 0.
        delta, angle = motion
        self.xy += rotation(self.yaw).dot(delta)
        self.yaw += angle
        if not self.in_bounds(self.cell(self.xy)):
            self.failed = True
            return "OUT_OF_MAP", 0., 0.
        if self.cell(self.xy) != self.trail[-1]:
            self.trail.append(self.cell(self.xy))
        self.integrate()
        if self.goal is None:
            return "MAPPING", 0., 0.
        here, target = self.cell(self.xy), self.cell(self.goal)
        if self.cost[here]:
            return "START_BLOCKED", 0., 0.
        if self.cost[target]:
            return "GOAL_UNKNOWN" if self.grid[target] == 255 else "GOAL_BLOCKED", 0., 0.
        distance = np.linalg.norm(self.goal-self.xy)
        if distance <= .08:
            return "ARRIVED", 0., 0.
        self.route = astar(self.cost, here, target)
        if not self.route:
            return "NO_PATH", 0., 0.
        body = (self.origin - np.array(self.route)*self.resolution - self.xy).dot(rotation(self.yaw))
        cfg = dict(self.cfg, lookahead_m=min(self.cfg["lookahead_m"], distance*.85))
        v, w = pursuit(body, cfg)
        if v <= 0 or not arc_free(self, self.cost, v, w, cfg["lookahead_m"]):
            return "ARC_BLOCKED", 0., 0.
        # A saved route never overrides live non-floor evidence or blind space.
        local = self.planner.plan(self.current)["costmap"]
        if not arc_free(self.planner, local, v, w, self.cfg["lookahead_m"]):
            return "LOCAL_BLOCKED", 0., 0.
        return "PATH_FOUND", v, w

    def panel(self, status):
        image = visualize_costmap(self.cost)
        def point(cell):
            return int(cell[1]), int(cell[0])
        if len(self.trail) > 1:
            cv2.polylines(image, [np.array(self.trail, np.int32)[:, ::-1].copy()], False,
                          (255, 60, 180), 2)
        if self.route:
            cv2.polylines(image, [np.array(self.route, np.int32)[:, ::-1].copy()], False,
                          (255, 255, 0), 2)
        cv2.circle(image, point(self.start), 5, (255, 80, 0), -1)
        if self.goal is not None:
            cv2.circle(image, point(self.cell(self.goal)), 5, (0, 0, 255), -1)
        cv2.arrowedLine(image, point(self.cell(self.xy)), point(self.world_to_grid(.3, 0)),
                        (255, 255, 255), 2)
        # Crop only the display. Map coordinates and stored grid stay fixed.
        row, col = np.nonzero(self.grid != 255)
        anchors = [self.start, self.cell(self.xy)]
        if self.goal is not None:
            anchors.append(self.cell(self.goal))
        rows, cols = np.array(anchors).T
        row, col = np.r_[row, rows], np.r_[col, cols]
        size = min(len(image), int(max(np.ptp(row), np.ptp(col), 2/self.resolution)
                                  + 1/self.resolution))
        i = int(np.clip((row.min()+row.max()-size)//2, 0, len(image)-size))
        j = int(np.clip((col.min()+col.max()-size)//2, 0, len(image)-size))
        view = cv2.resize(image[i:i+size, j:j+size], (600, 600), interpolation=cv2.INTER_NEAREST)
        left = self.bev.render(self.current, 360, 600)
        if self.preview is not None:
            frame, mask = self.preview
            overlay = frame.copy()
            overlay[mask == 1] = (40, 220, 70)
            rgb = cv2.addWeighted(frame, .58, overlay, .42, 0)
            left = np.vstack([cv2.resize(rgb, (360, 270)), self.bev.render(self.current, 360, 330)])
        panel = np.hstack([left, view])
        cv2.rectangle(panel, (360, 0), (959, 42), (32, 35, 42), -1)
        cv2.rectangle(panel, (360, 562), (959, 599), (32, 35, 42), -1)
        cv2.putText(panel, "Map {:.2f} m   |   Blue start   Red goal   Cyan path   Pink trail".format(
            size*self.resolution), (374, 586), 0, .49, (235, 235, 235), 1, cv2.LINE_AA)
        cv2.putText(panel, "{} x={:.2f} y={:.2f} yaw={:.1f}".format(
            status, *self.xy, math.degrees(self.yaw)), (375, 28), 0, .62, (255, 255, 255), 2)
        return panel

    def save(self, folder, status):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(str(folder/"map.npz"), grid=self.grid, center=self.center,
                            resolution=self.resolution, xy=self.xy, yaw_deg=math.degrees(self.yaw))
        if not cv2.imwrite(str(folder/"bev.png"), self.panel(status)):
            raise IOError("Cannot save BEV")
