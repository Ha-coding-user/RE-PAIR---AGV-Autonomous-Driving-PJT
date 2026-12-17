"""CSI -> TensorRT -> BEV -> A* -> differential drive. Dry run by default."""
import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
import signal
import time

import numpy as np

from control.motor_controller import MotorController
from control.safety_controller import decide, validate
from mapping.bev import FloorBEV
from path_planning.local_planner import LocalPlanner

ROOT = Path(__file__).resolve().parent


def load(name):
    return json.loads((ROOT / "configs" / name).read_text())


def setup(calibration, drive=False):
    cfg = load("control.json")
    validate(cfg, drive)
    bev = FloorBEV(calibration)
    planner = LocalPlanner(calibration, ROOT / "configs/planning.json")
    if planner.world_to_grid(0, 0) != planner.world_to_grid(
            planner.config["start_x_m"], planner.config["start_y_m"]):
        raise ValueError("Start must be robot origin")
    if drive and cfg["lookahead_m"] <= planner.config["verified_clear_front_m"]:
        raise ValueError("Lookahead must reach observed floor")
    return bev, planner, cfg


def process(mask, bev, planner, cfg):
    grid = bev.project(mask)
    result = planner.plan(grid)
    return decide(result, planner, cfg)


def replay(directory, bev, planner, cfg):
    """Evaluate binary labels in filename order without loading Jetson drivers."""
    import cv2
    paths = sorted(directory.glob("*.png"))
    if not paths:
        raise ValueError("No PNG masks in {}".format(directory))
    counts = Counter()
    for path in paths:
        mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if mask is None or mask.ndim != 2:
            raise ValueError("Expected single-channel PNG: {}".format(path))
        status, v, w = process(mask, bev, planner, cfg)
        counts[status] += 1
        print("{} {} v={:.3f} w={:.3f}".format(path.name, status, v, w))
    print("Masks:", len(paths), dict(counts))
    return int(not counts["PATH_FOUND"])


def shutdown(*args):
    raise SystemExit("Stop requested")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--calibration", default=str(ROOT / "configs/bev_calibration.json"))
    parser.add_argument("--engine", default=str(ROOT / "models/lraspp_floor_jetank_fp16.engine"))
    parser.add_argument("--camera-color", choices=["rgb", "bgr"], default="bgr")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true", help="Live CSI dry run, no motors")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--masks", type=Path, help="Replay 0/1 PNG masks without motors")
    mode.add_argument("--drive", action="store_true")
    parser.add_argument("--seconds", type=float, default=10.)
    args = parser.parse_args()
    if not 0 < args.seconds <= 300:
        parser.error("Duration must be in (0, 300] seconds")
    bev, planner, cfg = setup(args.calibration, args.drive)
    test = process(np.ones((bev.height_img, bev.width_img), np.uint8), bev, planner, cfg)
    print("All-floor geometry check:", test, "visible cells:", int(bev.grid_roi.sum()))
    if args.masks is not None:
        return replay(args.masks, bev, planner, cfg)
    if args.check or (args.drive and test[1] == 0):
        return int(test[1] == 0)

    if not Path(args.engine).is_file():
        parser.error("Missing TensorRT engine: {}".format(args.engine))
    from camera.jetbot_source import JetBotCamera
    from perception.trt_floor import FloorTRT
    signal.signal(signal.SIGTERM, shutdown)
    with ExitStack() as stack:
        model = FloorTRT(args.engine)
        stack.callback(model.close)
        if (model.width, model.height) != (bev.width_img, bev.height_img):
            raise ValueError("Engine/calibration mismatch")
        camera = JetBotCamera(model.width, model.height, args.camera_color)
        stack.callback(camera.close)
        motor = MotorController(cfg) if args.drive else None
        if motor:
            stack.callback(motor.close)
        print("DRIVE" if motor else "DRY RUN", flush=True)
        camera.watch()
        start = last = report = time.monotonic()
        count = 0
        statuses = Counter()
        peak_ms = 0.
        previous = None
        while time.monotonic() - start < args.seconds:
            stamp, frame = camera.read_fresh()
            if frame is None or np.array_equal(previous, frame):
                if time.monotonic() - last >= cfg["timeout_s"]:
                    raise RuntimeError("CAMERA_TIMEOUT")
                time.sleep(.002)
                continue
            if motor and (stamp - last >= cfg["timeout_s"] or
                          time.monotonic() - stamp >= cfg["timeout_s"]):
                raise RuntimeError("CAMERA_STALE")
            previous = frame
            last = stamp
            if frame.shape != (model.height, model.width, 3):
                raise ValueError("Camera/calibration mismatch")
            mask, stats = model.predict(frame)
            t = time.monotonic()
            status, v, w = process(mask, bev, planner, cfg)
            now = time.monotonic()
            if now - stamp >= cfg["timeout_s"]:
                status, v, w = "STALE", 0., 0.
            if motor:
                if now - start >= args.seconds:
                    break
                if not v:
                    raise SystemExit("STOP " + status)
                motor.move(stamp, v, w)
            count += 1
            statuses[status] += 1
            peak_ms = max(peak_ms, (time.monotonic()-stamp)*1000)
            if count == 1 or now - report >= 1:
                print("{} v={:.3f} w={:.3f} fps={:.1f} infer={:.1f} plan={:.1f} loop={:.1f}ms".format(
                    status, v, w, count/(now-start), stats["total_ms"],
                    (now-t)*1000, (time.monotonic()-stamp)*1000), flush=True)
                report = now
    print("Frames:", count, dict(statuses), "peak_ms={:.1f}".format(peak_ms))
    return int(not statuses["PATH_FOUND"])


if __name__ == "__main__":
    raise SystemExit(main())
