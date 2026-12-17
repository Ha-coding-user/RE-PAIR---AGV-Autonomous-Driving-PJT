from simulation import scenario
import time
import unittest
import multiprocessing
import threading
from unittest.mock import Mock, patch
import autonomous_app as app

import numpy as np

from autonomous_app import process
from control.motor_controller import supervise, outputs
from control.safety_controller import decide, validate


class Navigation(unittest.TestCase):
    def setUp(self):
        self.b, self.p, self.c = scenario()
        self.mask = np.ones((240, 320), np.uint8)

    def run_mask(self):
        return process(self.mask, self.b, self.p, self.c)

    def test_forward(self):
        status, v, w = self.run_mask()
        self.assertEqual(status, "PATH_FOUND")
        self.assertGreater(v, 0)
        self.assertEqual(w, 0)

    def test_turns(self):
        for sign in (-1, 1):
            self.p.config["goal_y_m"] = sign * .36
            status, v, w = self.run_mask()
            self.assertGreater(sign*w, 0, status)
            left, right = outputs(v, w, self.c)
            self.assertGreater(sign*(right-left), 0)

    def test_no_clearance(self):
        self.p.config["verified_clear_front_m"] = 0
        self.assertEqual(self.run_mask()[0], "START_BLOCKED")

    def test_lost_floor(self):
        self.mask.fill(0)
        self.assertEqual(self.run_mask()[1:], (0, 0))

    def test_disconnected(self):
        self.mask[146:152] = 0
        self.assertEqual(self.run_mask()[0], "NO_PATH")

    def test_goal(self):
        self.mask[86:95,155:165] = 0
        self.assertEqual(self.run_mask()[0], "GOAL_BLOCKED")
        self.p.config["adaptive_goal"] = True
        self.assertEqual(self.run_mask()[0], "PATH_FOUND")

    def test_arc(self):
        result = self.p.plan(self.b.project(self.mask))
        result["costmap"][self.p.world_to_grid(.2,0)] = 100
        self.assertEqual(decide(result, self.p, self.c)[0], "ARC_BLOCKED")

    def test_invalid(self):
        self.mask[10,10] = 255
        with self.assertRaises(ValueError):
            self.run_mask()
        with self.assertRaises(ValueError):
            validate(dict(self.c, hardware_verified=False), True)

    def test_watchdog_elapsed(self):
        robot = Mock()
        parent, child = multiprocessing.Pipe()
        with parent, child:
            thread = threading.Thread(target=supervise, args=(robot, child, self.c))
            thread.start()
            self.assertEqual(parent.recv(), "ready")
            stamp = time.monotonic()
            parent.send((stamp, .05, 0.))
            self.assertEqual(parent.recv(), "applied")
            thread.join(1)
            self.assertFalse(thread.is_alive())
            self.assertEqual(robot.stop.call_count, 2)
            self.assertGreaterEqual(time.monotonic()-stamp, self.c["timeout_s"]-.005)

    def test_full_loop_stops_on_lost_floor(self):
        camera, trt, motor = Mock(), Mock(), Mock()
        model = trt.FloorTRT.return_value
        model.width, model.height = 320, 240
        stats = {"total_ms": 1.}
        model.predict.side_effect = [(self.mask, stats)]*2 + [(self.mask*0, stats)]
        frames = iter([0, 1, 2])
        camera.JetBotCamera.return_value.read_fresh.side_effect = lambda: (
            time.monotonic(), np.full((240, 320, 3), next(frames), np.uint8))
        modules = {"camera.jetbot_source": camera, "perception.trt_floor": trt}
        with patch.dict("sys.modules", modules), patch("sys.argv", ["app", "--drive", "--engine", __file__, "--start", "0", "0", "--end", ".7", "0"]), \
                patch.object(app, "setup", return_value=(self.b, self.p, self.c)), \
                patch.object(app, "MotorController", return_value=motor), \
                patch.object(app.signal, "signal"):
            with patch("navigation.Navigation.save"), patch("mapping.floor_motion.FloorMotion.update",
                    return_value=(np.zeros(2), 0.)):
                self.assertEqual(app.main(), 1)
        motor.move.assert_called_once()
        motor.close.assert_called_once()
        model.close.assert_called_once()
        camera.JetBotCamera.return_value.close.assert_called_once()

    def test_motor_disconnect(self):
        robot, pipe = Mock(), Mock()
        pipe.recv.side_effect = [(time.monotonic(), .05, 0), EOFError()]
        supervise(robot, pipe, self.c)
        self.assertEqual(robot.stop.call_count, 2)
        robot.set_motors.assert_called_once()

    def test_global_tracking(self):
        from navigation import Navigation as Navigator
        nav = Navigator(self.b, self.p, self.c, [1., 2.], [1., 2.7], 90.)
        frame = np.random.RandomState(12).randint(0, 256, (240, 320, 3)).astype(np.uint8)
        for i in range(34):
            status, v, w = nav.step(np.roll(frame, 4*i, axis=0), self.mask)
            if status == "ARRIVED":
                break
            self.assertEqual(status, "PATH_FOUND")
        self.assertEqual(status, "ARRIVED")
        self.assertEqual((v, w), (0., 0.))
        np.testing.assert_allclose(nav.xy, [1., 2.+.02*i], atol=.01)

    def test_saved_map(self):
        import tempfile
        from pathlib import Path
        from navigation import Navigation as Navigator
        nav = Navigator(self.b, self.p, self.c, [0, 0], [2, 0])
        frame = np.random.RandomState(12).randint(0, 256, (240, 320, 3)).astype(np.uint8)
        self.assertEqual(nav.step(frame, self.mask), ("GOAL_UNKNOWN", 0., 0.))
        with tempfile.TemporaryDirectory() as tmp:
            nav.save(tmp, "GOAL_UNKNOWN")
            other = Navigator(self.b, self.p, self.c, [0, 0], [.7, 0],
                              source=Path(tmp)/"map.npz")
            np.testing.assert_array_equal(nav.grid, other.grid)
            self.assertEqual(other.step(frame, self.mask)[0], "PATH_FOUND")
            self.assertEqual(other.step(frame*0, self.mask), ("TRACKING_LOST", 0., 0.))
            self.assertEqual(other.step(frame, self.mask)[1:], (0., 0.))

    def test_timeout(self):
        for age in (0, 1):
            robot, pipe = Mock(), Mock()
            pipe.poll.side_effect = [True, False]
            pipe.recv.return_value = (time.monotonic()-age, .05, 0)
            supervise(robot, pipe, self.c)
            self.assertEqual(robot.set_motors.call_count, int(age == 0))
            self.assertEqual(robot.stop.call_count, 2)


if __name__ == "__main__":
    unittest.main()
