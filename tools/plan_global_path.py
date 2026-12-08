"""Select random reachable Start/Goal and run A* on saved ScanNet global map.

Run from AD/:
  python -m tools.plan_global_path --map_dir outputs/evaluation/scannet_global_map/scene0000_00

Optional explicit start/goal (meters in saved BEV basis):
  python -m tools.plan_global_path --map_dir ... --start_xy 0 0 --goal_xy 1 2
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from planning.astar import astar, pixel_to_xy, xy_to_pixel


def parse_args():
    p = argparse.ArgumentParser(description="A* on existing ScanNet Global BEV Costmap")
    p.add_argument("--map_dir", "--map-dir", default="outputs/evaluation/scannet_global_map/scene0000_00")
    p.add_argument("--output_dir", "--output-dir", default=None,
                   help="Default: <map_dir>/planning")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min_distance", "--min-distance", type=float, default=1.0,
                   help="Desired straight-line Start/Goal separation in meters")
    p.add_argument("--min_component_cells", "--min-component-cells", type=int, default=25,
                   help="Prefer components having at least this many FREE cells")
    p.add_argument("--max_trials", "--max-trials", type=int, default=80)
    p.add_argument("--start_xy", "--start-xy", nargs=2, type=float, default=None,
                   metavar=("X", "Y"), help="Start (x,y) in map's BEV metric coordinates")
    p.add_argument("--goal_xy", "--goal-xy", nargs=2, type=float, default=None,
                   metavar=("X", "Y"), help="Goal (x,y) in map's BEV metric coordinates")
    p.add_argument("--start_rc", "--start-rc", nargs=2, type=int, default=None,
                   metavar=("ROW", "COL"))
    p.add_argument("--goal_rc", "--goal-rc", nargs=2, type=int, default=None,
                   metavar=("ROW", "COL"))
    p.add_argument("--max_expansions", "--max-expansions", type=int, default=2_000_000)
    p.add_argument("--image_scale", "--image-scale", type=int, default=4)
    return p.parse_args()


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def load_map(map_dir):
    grid_path = map_dir / "global_map.npy"
    meta_path = map_dir / "global_map_metadata.json"
    if not grid_path.is_file() or not meta_path.is_file():
        raise FileNotFoundError(
            f"Expected both {grid_path} and {meta_path}. Run build_global_map first."
        )
    grid = np.load(grid_path, allow_pickle=False)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    bounds = meta["bounds"]
    if grid.ndim != 2:
        raise ValueError(f"Expected 2D costmap, got {grid.shape}")
    if (int(bounds["height"]), int(bounds["width"])) != grid.shape:
        raise ValueError("Map shape and metadata bounds mismatch")
    if grid.dtype != np.uint8:
        raise ValueError(f"Unexpected costmap dtype: {grid.dtype}")
    if meta.get("cell_codes", {}).get("free", 0) != 0:
        raise ValueError("This planner expects FREE=0")
    return grid, meta


def pick_random_endpoints(grid, bounds, seed, min_distance, min_cells, max_trials):
    """Select random cells in a 4-connected FREE component.

    Using 4-connectivity guarantees the two cells can be connected by the
    8-connected A* that rejects diagonal corner cutting.
    """
    free = (grid == 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(free, connectivity=4)
    components = [(i, int(stats[i, cv2.CC_STAT_AREA])) for i in range(1, n)]
    if not components:
        raise ValueError("There are no FREE cells. Inspect global_map.png and floor predictions.")

    eligible = [(i, area) for i, area in components if area >= min_cells]
    if not eligible:
        eligible = components
    # Pick the largest connected component to maximize the chance of long routes.
    component_id, area = max(eligible, key=lambda v: v[1])
    coords = np.column_stack(np.where(labels == component_id))
    if len(coords) < 2:
        raise ValueError("Largest FREE component has only one cell; cannot select two distinct endpoints")

    rng = np.random.default_rng(seed)
    res = float(bounds["resolution"])
    best_pair = None
    best_dist = -1.0
    for _ in range(max_trials):
        i, j = rng.choice(len(coords), size=2, replace=False)
        start, goal = tuple(map(int, coords[i])), tuple(map(int, coords[j]))
        distance = float(np.linalg.norm(coords[i] - coords[j]) * res)
        if distance > best_dist:
            best_pair, best_dist = (start, goal), distance
        if distance >= min_distance:
            return start, goal, area, distance, True
    # Fallback: use best available pair and report requested min distance not achieved.
    start, goal = best_pair
    return start, goal, area, best_dist, False


def get_user_endpoint(xy, rc, bounds, name):
    if xy is not None and rc is not None:
        raise ValueError(f"Supply either --{name}_xy or --{name}_rc, not both")
    if xy is not None:
        return xy_to_pixel(*xy, bounds)
    if rc is not None:
        return tuple(map(int, rc))
    return None


def choose_endpoints(grid, bounds, args):
    start = get_user_endpoint(args.start_xy, args.start_rc, bounds, "start")
    goal = get_user_endpoint(args.goal_xy, args.goal_rc, bounds, "goal")
    if (start is None) != (goal is None):
        raise ValueError("Provide both start and goal or neither (random mode)")
    if start is not None:
        return start, goal, {"mode": "manual"}
    start, goal, component_cells, distance, satisfied = pick_random_endpoints(
        grid, bounds, args.seed, args.min_distance, args.min_component_cells,
        args.max_trials,
    )
    return start, goal, {
        "mode": "random", "seed": args.seed,
        "component_cells": component_cells,
        "straight_distance_m": distance,
        "requested_min_distance_m": args.min_distance,
        "minimum_distance_met": satisfied,
    }


def colorize_grid(grid):
    canvas = np.zeros((*grid.shape, 3), dtype=np.uint8)
    canvas[grid == 0] = (43, 174, 115)       # free
    canvas[grid == 80] = (248, 163, 47)      # inflated
    canvas[grid == 100] = (230, 76, 72)      # occupied
    canvas[grid == 255] = (112, 117, 127)   # unknown
    return canvas


def draw_path(grid, path, start, goal, scale):
    rgb = colorize_grid(grid)
    base = Image.fromarray(rgb, mode="RGB")
    if scale != 1:
        base = base.resize((grid.shape[1] * scale, grid.shape[0] * scale),
                           Image.Resampling.NEAREST)
    canvas = Image.new("RGB", (base.width, base.height + 42), "white")
    canvas.paste(base, (0, 42))
    draw = ImageDraw.Draw(canvas)

    def xy_from_rc(rc):
        return ((rc[1] + 0.5) * scale, 42 + (rc[0] + 0.5) * scale)

    draw.text((8, 8), "Green=FREE | Red=OBSTACLE | Orange=INFLATED | Gray=UNKNOWN",
              fill=(20, 20, 20))
    polyline = [xy_from_rc(rc) for rc in path]
    if len(polyline) > 1:
        draw.line(polyline, fill=(31, 95, 225), width=max(2, scale // 2))
    for rc, col, letter in ((start, (35, 74, 210), "S"), (goal, (180, 42, 200), "G")):
        cx, cy = xy_from_rc(rc)
        radius = max(5, scale * 2)
        draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius),
                     fill=col, outline=(255, 255, 255), width=2)
        draw.text((cx + radius + 2, cy - 8), letter, fill=(255, 255, 255),
                  stroke_width=2, stroke_fill=(15, 15, 15))
    return canvas


def write_outputs(out_dir, grid, meta, bounds, route, start, goal, selection, scale):
    out_dir.mkdir(parents=True, exist_ok=True)
    path = route.path_rc
    # CSV is useful for future robot/controller integration.
    with (out_dir / "global_path.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["waypoint_id", "row", "col", "x_m", "y_m"])
        for idx, (r, c) in enumerate(path):
            x, y = pixel_to_xy(r, c, bounds)
            writer.writerow([idx, r, c, round(x, 5), round(y, 5)])

    path_pixels = np.asarray(path, dtype=np.int32)
    path_xy = np.asarray([pixel_to_xy(r, c, bounds) for r, c in path],
                         dtype=np.float64)
    np.save(out_dir / "global_path_rc.npy", path_pixels)
    np.save(out_dir / "global_path_xy.npy", path_xy)

    draw_path(grid, path, start, goal, scale).save(out_dir / "global_path.png")

    # Optional RGB map overlay (black unobserved regions are left intact).
    rgb_path = out_dir.parent / "global_rgb_bev.npy"
    if rgb_path.is_file():
        rgb = np.load(rgb_path, allow_pickle=False)
        if rgb.shape == (*grid.shape, 3):
            overlay = Image.fromarray(rgb.astype(np.uint8), "RGB")
            draw = ImageDraw.Draw(overlay)
            pts = [(float(c) + 0.5, float(r) + 0.5) for r, c in path]
            if len(pts) > 1:
                draw.line(pts, fill=(36, 108, 250), width=2)
            for rc, color in ((start, (32, 88, 235)), (goal, (230, 48, 179))):
                x, y = rc[1] + 0.5, rc[0] + 0.5
                draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color)
            overlay.save(out_dir / "global_path_on_rgb.png")

    report = {
        "source_map": "global_map.npy",
        "coordinate_frame": "Map-local ground-aligned BEV: +X forward of first camera, +Y left; NOT JETANK base_link",
        "start_rc": list(start), "goal_rc": list(goal),
        "start_xy_m": list(pixel_to_xy(*start, bounds)),
        "goal_xy_m": list(pixel_to_xy(*goal, bounds)),
        "selection": selection,
        "algorithm": "8-connected A* (Euclidean heuristic, no diagonal corner cutting)",
        "traversable_values": [0], "blocked_values": [80, 100, 255],
        "path_length_m": route.cost_m,
        "path_waypoints": len(route.path_rc),
        "expanded_nodes": route.expanded_nodes,
        "bounds": bounds,
        "note": "Experimental path only. FREE is a model-based candidate, not certified safe. No robot pose or controller is involved.",
    }
    (out_dir / "path_metadata.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


def main():
    args = parse_args()
    if args.min_distance < 0 or args.max_trials < 1 or args.image_scale < 1:
        raise ValueError("Invalid --min_distance/--max_trials/--image_scale")
    map_dir = resolve(args.map_dir)
    out_dir = resolve(args.output_dir) if args.output_dir else map_dir / "planning"
    grid, meta = load_map(map_dir)
    bounds = meta["bounds"]
    start, goal, selection = choose_endpoints(grid, bounds, args)
    print(f"Map: {grid.shape[1]} x {grid.shape[0]} cells; FREE={(grid == 0).sum()}")
    print(f"Start (row,col): {start} -> {pixel_to_xy(*start,bounds)} m")
    print(f"Goal  (row,col): {goal} -> {pixel_to_xy(*goal,bounds)} m")
    if selection.get("mode") == "random" and not selection["minimum_distance_met"]:
        print("[INFO] Requested separation could not be met; using the farthest sampled pair")

    route = astar(grid, start, goal, float(bounds["resolution"]),
                  max_expansions=args.max_expansions)
    if route is None:
        raise RuntimeError("No route between selected endpoints. Try another seed or map.")
    report = write_outputs(out_dir, grid, meta, bounds, route,
                           start, goal, selection, args.image_scale)
    print(f"A* succeeded. Length={report['path_length_m']:.3f} m, "
          f"waypoints={report['path_waypoints']}, expanded={report['expanded_nodes']}")
    print(f"Saved: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
