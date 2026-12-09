
import argparse
import os
import time

import cv2
from jetbot import Camera


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        default="/workspace/JETANK_SafeNav/datasets/raw"
    )
    parser.add_argument("--count", type=int, default=300)
    parser.add_argument("--hz", type=float, default=2.0)
    parser.add_argument("--quality", type=int, default=95)
    parser.add_argument(
        "--color",
        choices=["bgr", "rgb"],
        default="bgr"
    )

    args = parser.parse_args()

    if args.count <= 0 or args.hz <= 0:
        raise ValueError("count and hz must be positive")

    if not 1 <= args.quality <= 100:
        raise ValueError("quality must be 1..100")

    os.makedirs(args.output, exist_ok=True)

    camera = Camera.instance(width=320, height=240)

    interval = 1.0 / args.hz
    saved = 0

    try:
        time.sleep(2.0)

        while saved < args.count:
            start = time.monotonic()
            frame = camera.value

            if frame is not None:
                image = frame.copy()

                if args.color == "rgb":
                    image = cv2.cvtColor(
                        image,
                        cv2.COLOR_RGB2BGR
                    )

                filename = "frame_{:06d}.jpg".format(saved)
                path = os.path.join(
                    args.output, filename
                )

                ok = cv2.imwrite(
                    path,
                    image,
                    [cv2.IMWRITE_JPEG_QUALITY, args.quality]
                )

                if not ok:
                    raise RuntimeError(
                        "Image save failed: " + path
                    )

                saved += 1

                if saved % 20 == 0:
                    print(
                        "[COLLECT] {}/{}".format(
                            saved, args.count
                        ),
                        flush=True
                    )

            elapsed = time.monotonic() - start
            time.sleep(max(0.0, interval - elapsed))

    except KeyboardInterrupt:
        print("Collection interrupted")

    finally:
        camera.stop()
        print("Saved {} images".format(saved))


if __name__ == "__main__":
    main()
