from math import hypot


def pursuit(path, config):
    x, y = next(((x, y) for x, y in path
                 if x > 0 and hypot(x, y) >= config["lookahead_m"]), (0, 0))
    if x <= 0:
        return 0., 0.
    curvature = 2 * y / (x*x + y*y)
    speed = config["speed_mps"] / (1 + abs(curvature) * config["lookahead_m"])
    return speed, speed * curvature


def arc_free(planner, grid, speed, omega, distance):
    # Sample the actual tracking arc on the footprint-inflated grid.
    from math import ceil, sin, cos
    if speed <= 0:
        return False
    k = omega / speed
    n = int(ceil(3 * distance / planner.resolution))
    for i in range(n + 1):
        s = distance * i / n
        x, y = (sin(k*s)/k, (1-cos(k*s))/k) if abs(k) > 1e-6 else (s, 0.)
        node = planner.world_to_grid(x, y)
        if not planner.in_bounds(node) or grid[node] != 0:
            return False
    return True
