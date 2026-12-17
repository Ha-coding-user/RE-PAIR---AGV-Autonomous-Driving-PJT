import math
import multiprocessing
import signal
import time


def outputs(v, w, cfg):
    delta = cfg["track_m"] * w / 2
    if v <= 0 or abs(delta) >= v or not all(map(math.isfinite, (v, w))):
        return 0., 0.
    left = (v - delta) * cfg["left_command_per_mps"]
    right = (v + delta) * cfg["right_command_per_mps"]
    scale = max(1., max(abs(left), abs(right)) / cfg["max_output"])
    return left / scale, right / scale


def supervise(robot, pipe, cfg):
    deadline = None
    try:
        robot.stop()
        pipe.send("ready")
        while True:
            wait = None if deadline is None else max(0., deadline - time.monotonic())
            if not pipe.poll(wait):
                return
            message = pipe.recv()
            if message is None:
                return
            stamp, v, w = message
            now = time.monotonic()
            if deadline is not None and now >= deadline:
                return
            if not 0 <= now - stamp < cfg["timeout_s"]:
                return
            left, right = outputs(v, w, cfg)
            if not left or not right:
                return
            deadline = stamp + cfg["timeout_s"]
            robot.set_motors(left, right)
            pipe.send("applied")
    except (EOFError, BrokenPipeError, ConnectionResetError):
        pass
    finally:
        robot.stop()


def worker(pipe, cfg):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    from jetbot import Robot
    supervise(Robot.instance(), pipe, cfg)


class MotorController:
    def __init__(self, cfg):
        ctx = multiprocessing.get_context("spawn")
        self.pipe, child = ctx.Pipe()
        self.process = ctx.Process(target=worker, args=(child, cfg))
        self.timeout = cfg["timeout_s"]
        self.process.start()
        child.close()
        try:
            if not self.pipe.poll(15) or self.pipe.recv() != "ready":
                raise RuntimeError("Motor initialization failed")
        except BaseException:
            self.close()
            raise

    def move(self, stamp, v, w):
        remaining = self.timeout - (time.monotonic() - stamp)
        if remaining <= 0:
            raise RuntimeError("Expired frame")
        self.pipe.send((stamp, v, w))
        if not self.pipe.poll(remaining) or self.pipe.recv() != "applied":
            raise RuntimeError("Watchdog stopped drive")

    def close(self):
        self.pipe.close()
        self.process.join(1)
        if self.process.is_alive():
            raise RuntimeError("Motor worker unresponsive - cut motor power")
