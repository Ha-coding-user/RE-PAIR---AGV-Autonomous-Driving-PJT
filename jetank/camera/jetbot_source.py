"""Single-reader CSI source; never open the camera from multiple processes."""
import time
import cv2
import numpy as np
from jetbot import Camera


class JetBotCamera(object):
    def __init__(self, width, height, color_format='bgr'):
        if color_format not in ('bgr', 'rgb'):
            raise ValueError('color_format must be bgr or rgb')
        self.camera = Camera.instance(width=width, height=height)
        self.color_format = color_format
        self.latest = None
        self.last_stamp = None

    def watch(self):
        self.camera.observe(self._received, names="value")

    def _received(self, change):
        self.latest = (time.monotonic(), change["new"])

    def read_fresh(self):
        sample = self.latest
        if sample is None or sample[0] == self.last_stamp:
            return None, None
        self.last_stamp, value = sample
        return self.last_stamp, self._convert(value)

    def read(self):
        return self._convert(self.camera.value)

    def _convert(self, value):
        if value is None:
            return None
        frame = np.asarray(value)
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise RuntimeError('Unexpected camera shape: {}'.format(frame.shape))
        if self.color_format == 'rgb':
            return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        return frame.copy()

    def close(self):
        self.camera.stop()
