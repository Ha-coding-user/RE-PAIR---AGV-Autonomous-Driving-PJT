"""Grid A* for the ScanNet global costmap.

Only FREE (value 0) is traversable. UNKNOWN, OCCUPIED and INFLATED
are all blocked. Diagonal corner-cutting is prohibited.
"""
from __future__ import annotations

from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count
from math import hypot, sqrt
from typing import Optional

import numpy as np

FREE = 0

# (delta_row, delta_col, movement_cost_in_cells)
MOVES = (
    (-1, 0, 1.0), (1, 0, 1.0),
    (0, -1, 1.0), (0, 1, 1.0),
    (-1, -1, sqrt(2)), (-1, 1, sqrt(2)),
    (1, -1, sqrt(2)), (1, 1, sqrt(2)),
)


@dataclass
class PathResult:
    path_rc: list[tuple[int, int]]
    cost_m: float
    expanded_nodes: int


def is_free(grid: np.ndarray, row: int, col: int) -> bool:
    return (0 <= row < grid.shape[0] and
            0 <= col < grid.shape[1] and
            grid[row, col] == FREE)


def astar(
    grid: np.ndarray,
    start_rc: tuple[int, int],
    goal_rc: tuple[int, int],
    resolution: float,
    max_expansions: int = 2_000_000,
) -> Optional[PathResult]:
    """Return shortest 8-neighbor path (meters) or None if unreachable."""
    if grid.ndim != 2:
        raise ValueError("Costmap must be a 2D array")
    if resolution <= 0:
        raise ValueError("resolution must be positive")
    if max_expansions <= 0:
        raise ValueError("max_expansions must be positive")

    start = tuple(map(int, start_rc))
    goal = tuple(map(int, goal_rc))
    if not is_free(grid, *start):
        raise ValueError(f"Start {start} must be inside a FREE cell (value=0)")
    if not is_free(grid, *goal):
        raise ValueError(f"Goal {goal} must be inside a FREE cell (value=0)")
    if start == goal:
        return PathResult([start], 0.0, 0)

    h, w = grid.shape
    g_score = np.full((h, w), np.inf, dtype=np.float64)
    closed = np.zeros((h, w), dtype=bool)
    parent: dict[tuple[int, int], tuple[int, int]] = {}
    g_score[start] = 0.0

    def heuristic(rc: tuple[int, int]) -> float:
        # Euclidean distance is admissible for 8-connected moves.
        return hypot(rc[0] - goal[0], rc[1] - goal[1]) * resolution

    serial = count()
    heap = [(heuristic(start), next(serial), 0.0, start)]
    expanded = 0

    while heap:
        _, _, current_g, current = heappop(heap)
        r, c = current
        if closed[r, c] or current_g > g_score[r, c] + 1e-10:
            continue
        if current == goal:
            path = [goal]
            while path[-1] != start:
                path.append(parent[path[-1]])
            path.reverse()
            return PathResult(path, float(g_score[goal]), expanded)

        closed[r, c] = True
        expanded += 1
        if expanded > max_expansions:
            raise RuntimeError("A* expansion limit reached; reduce map size or select closer endpoints")

        for dr, dc, step_cells in MOVES:
            nr, nc = r + dr, c + dc
            if not is_free(grid, nr, nc) or closed[nr, nc]:
                continue
            # Prevent squeezing diagonally between blocked cells.
            if dr != 0 and dc != 0:
                if not is_free(grid, r + dr, c) or not is_free(grid, r, c + dc):
                    continue
            tentative = current_g + step_cells * resolution
            if tentative + 1e-10 < g_score[nr, nc]:
                g_score[nr, nc] = tentative
                parent[(nr, nc)] = current
                heappush(heap, (tentative + heuristic((nr, nc)), next(serial), tentative, (nr, nc)))

    return None


def pixel_to_xy(row: int, col: int, bounds: dict) -> tuple[float, float]:
    """Convert grid-cell center to global BEV (X forward, Y left), in meters."""
    res = float(bounds["resolution"])
    x = float(bounds["x_max"]) - (row + 0.5) * res
    y = float(bounds["y_max"]) - (col + 0.5) * res
    return (x, y)


def xy_to_pixel(x: float, y: float, bounds: dict) -> tuple[int, int]:
    """Convert (x,y) meters in saved global BEV frame to grid cell."""
    res = float(bounds["resolution"])
    row = int(np.floor((float(bounds["x_max"]) - x) / res))
    col = int(np.floor((float(bounds["y_max"]) - y) / res))
    return row, col
