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
    mode.add_argument("--video", type=Path, help="Offline ONNX replay")
    parser.add_argument("--onnx", type=Path, default=ROOT.parent/"outputs/lraspp_floor_jetank_opset11.onnx")
    parser.add_argument("--start", type=float, nargs=2, metavar=("X", "Y"))
    parser.add_argument("--end", type=float, nargs=2, metavar=("X", "Y"))
    parser.add_argument("--yaw", type=float, default=0., help="Initial heading in degrees")
    parser.add_argument("--map", type=Path, help="Previously recorded map.npz")
    parser.add_argument("--output", type=Path, default=ROOT.parent/"outputs/navigation")
    parser.add_argument("--show", action="store_true")
    mode.add_argument("--live", action="store_true", help="Live CSI dry run, no motors")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--masks", type=Path, help="Replay 0/1 PNG masks without motors")
    mode.add_argument("--drive", action="store_true")
    parser.add_argument("--seconds", type=float, default=10.)
    args = parser.parse_args()
    if not 0 < args.seconds <= 300:
        parser.error("Duration must be in (0, 300] seconds")
    if args.drive and (args.start is None or args.end is None):
        parser.error("--drive requires --start X Y --end X Y")
    if args.map and args.start is None:
        parser.error("Provide the measured --start and heading for the saved map")
    if args.check or args.masks:
        if args.start or args.end or args.map or args.show:
            parser.error("Use --live or --video for global navigation")
    bev, planner, cfg = setup(args.calibration, args.drive)
    nav = None
    if not (args.check or args.masks):
        if args.map and args.map.resolve() == (args.output/"map.npz").resolve():
            parser.error("Choose a separate --output to preserve the input map")
        from navigation import Navigation
        nav = Navigation(bev, planner, cfg, args.start or [0., 0.], args.end, args.yaw, args.map)
        if args.video:
            from video_replay import replay_video
            return replay_video(args, nav)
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
        status = "NO_FRAME"

        def save_result():
            if nav.preview is not None:
                nav.save(args.output, status)

        # ExitStack closes the motor pipe before writing any files, even on Ctrl+C.
        stack.callback(save_result)
        motor = MotorController(cfg) if args.drive else None
        if motor:
            stack.callback(motor.close)
        print("DRIVE" if motor else "DRY RUN", flush=True)
        if args.show:
            import cv2
            stack.callback(cv2.destroyAllWindows)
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
            status, v, w = nav.step(frame, mask)
            now = time.monotonic()
            if now - stamp >= cfg["timeout_s"]:
                status, v, w = "STALE", 0., 0.
            count += 1
            statuses[status] += 1
            peak_ms = max(peak_ms, (time.monotonic()-stamp)*1000)
            if motor and count == 1 and v:
                # Require a second frame with confirmed relative motion tracking.
                continue
            if motor:
                if now - start >= args.seconds:
                    break
                if not v:
                    print("STOP", status)
                    break
                motor.move(stamp, v, w)
            if args.show:
                cv2.imshow("Camera BEV", nav.panel(status))
                if cv2.waitKey(1) == 27:
                    break
            if nav.failed or status == "ARRIVED":
                break
            if count == 1 or now - report >= 1:
                print("{} v={:.3f} w={:.3f} fps={:.1f} infer={:.1f} plan={:.1f} loop={:.1f}ms".format(
                    status, v, w, count/(now-start), stats["total_ms"],
                    (now-t)*1000, (time.monotonic()-stamp)*1000), flush=True)
                report = now
    print(status, nav.xy)
    print("Frames:", count, dict(statuses), "peak_ms={:.1f}".format(peak_ms))
    return int(status not in ("MAPPING", "ARRIVED", "PATH_FOUND"))


if __name__ == "__main__":
    raise SystemExit(main())
