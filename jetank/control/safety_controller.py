import math
from control.pure_pursuit import pursuit, arc_free


def validate(config, drive):
    limits = {"speed_mps": .12, "lookahead_m": 1., "timeout_s": .25, "max_output": .3}
    for key, limit in limits.items():
        if not 0 < config[key] <= limit:
            raise ValueError(key)
    if drive:
        if config["hardware_verified"] is not True or not 0 < config["track_m"] < 1:
            raise ValueError("Verify hardware and measure track_m first")
        for side in ("left", "right"):
            gain = config[side + "_command_per_mps"]
            if not gain or not math.isfinite(gain):
                raise ValueError("Missing motor calibration: " + side)


def decide(result, planner, config):
    if result["status"] != "PATH_FOUND":
        return result["status"], 0., 0.
    # Suppress half-cell steering bias on even-width grids.
    points = [(x, 0. if abs(y) <= planner.resolution * .501 else y)
              for x, y in result["path_world"]]
    v, w = pursuit(points, config)
    if not arc_free(planner, result["costmap"], v, w, config["lookahead_m"]):
        return "ARC_BLOCKED", 0., 0.
    return "PATH_FOUND", v, w
