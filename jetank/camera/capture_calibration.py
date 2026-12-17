
import argparse
import os
import time

import cv2
from jetbot import Camera


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output",
        default="/workspace/jetank/outputs/calibration/floor_markers_rgb.jpg"
    )
    parser.add_argument(
        "--warmup",
        type=float,
        default=3.0
    )
    parser.add_argument(
        "--camera-color",
        choices=["bgr", "rgb"],
        default="bgr"
    )

    args = parser.parse_args()

    output_dir = os.path.dirname(
        os.path.abspath(args.output)
    )
    os.makedirs(output_dir, exist_ok=True)

    camera = None

    try:
        print("[CAMERA] Starting CSI camera...", flush=True)

        camera = Camera.instance(
            width=320,
            height=240
        )

        time.sleep(args.warmup)

        frame = camera.value

        if frame is None:
            raise RuntimeError("Camera frame is None")

        frame = frame.copy()

        if args.camera_color == "rgb":
            frame = cv2.cvtColor(
                frame,
                cv2.COLOR_RGB2BGR
            )

        success = cv2.imwrite(
            args.output,
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, 100]
        )

        if not success:
            raise RuntimeError("Failed to save image")

        print("[SAVE]", args.output, flush=True)
        print("[SHAPE]", frame.shape, flush=True)

    finally:
        if camera is not None:
            camera.stop()

        print("[CAMERA] Stopped", flush=True)


if __name__ == "__main__":
    main()
