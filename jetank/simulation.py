"""Synthetic geometry and motor gains are confined to this offline module."""
import json
from pathlib import Path
import tempfile

import numpy as np

from autonomous_app import process, setup
from control.motor_controller import outputs


def scenario():
    # Overhead camera, 5 mm/px, measured region x=.16..1.12.
    data = dict(image_width=320, image_height=240, resolution_m_per_cell=.02,
                pixel_corners=[[10, 208], [310, 208], [310, 16], [10, 16]],
                homography_image_to_ground_xy=[[0, -.005, 1.2], [-.005, 0, .8], [0, 0, 1]],
                lateral_half_range_m=.8, forward_range_m=1.2)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "simulation.json"
        path.write_text(json.dumps(data))
        bev, planner, cfg = setup(path)
    planner.config.update(verified_clear_front_m=.16, verified_clear_half_width_m=.45,
                          goal_x_m=.75, goal_y_m=0., adaptive_goal=False)
    cfg.update(track_m=.17, left_command_per_mps=2., right_command_per_mps=2.,
               hardware_verified=False)
    return bev, planner, cfg


def demo():
    print("SIMULATION | synthetic masks and geometry | motors disabled")
    bev, planner, cfg = scenario()
    ok = True
    for label, goal in (("forward", 0.), ("left", .36), ("right", -.36), ("blocked", 0.)):
        planner.config["goal_y_m"] = goal
        mask = np.ones((240, 320), np.uint8)
        if label == "blocked":
            mask[146:152] = 0
        status, v, w = process(mask, bev, planner, cfg)
        left, right = outputs(v, w, cfg)
        print("{:8} {:14} v={:.3f} w={:+.3f} L={:.3f} R={:.3f}".format(
            label, status, v, w, left, right))
        if label == "blocked":
            ok &= status == "NO_PATH" and left == right == 0
        else:
            ok &= min(left, right) > 0 and (left == right if not goal else (right-left)*goal > 0)
    from navigation import Navigation
    nav = Navigation(bev, planner, cfg, [0., 0.], [.7, 0.])
    texture = np.random.RandomState(12).randint(0, 256, (240, 320, 3)).astype(np.uint8)
    for i in range(34):
        status, v, w = nav.step(np.roll(texture, i*4, axis=0), np.ones_like(mask))
        if status != "PATH_FOUND":
            break
    folder = Path(__file__).resolve().parents[1]/"outputs/demo"
    nav.save(folder, status)
    print("Synthetic camera replay:", status, nav.xy, folder/"bev.png")
    return 0 if ok and status == "ARRIVED" else 1
