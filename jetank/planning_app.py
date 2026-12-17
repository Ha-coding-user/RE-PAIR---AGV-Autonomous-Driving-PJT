import argparse
import glob
import json
import os
import threading
import time

from http.server import BaseHTTPRequestHandler
from http.server import HTTPServer
from socketserver import ThreadingMixIn

import cv2
import numpy as np

from mapping.costmap import visualize_costmap
from path_planning.local_planner import LocalPlanner
from test_planning import draw_planning


class SharedFrame:

    def __init__(self):
        self.lock = threading.Lock()
        self.jpeg = None

    def update(self, image):

        success, encoded = cv2.imencode(
            ".jpg",
            image,
            [cv2.IMWRITE_JPEG_QUALITY, 90]
        )

        if success:
            with self.lock:
                self.jpeg = encoded.tobytes()

    def get(self):

        with self.lock:
            return self.jpeg


shared_frame = SharedFrame()


class StreamingServer(ThreadingMixIn, HTTPServer):

    daemon_threads = True
    allow_reuse_address = True


class StreamingHandler(BaseHTTPRequestHandler):

    def do_GET(self):

        if self.path == "/":

            html = """
            <html>
            <head>
                <title>JETANK Local Planning</title>
            </head>
            <body style="background:#202020;color:white;">
                <h2>JETANK SafeNav - Local Planning</h2>
                <img src="/stream.mjpg"
                     style="max-width:100%;">
            </body>
            </html>
            """

            data = html.encode("utf-8")

            self.send_response(200)
            self.send_header(
                "Content-Type", "text/html"
            )
            self.send_header(
                "Content-Length", str(len(data))
            )
            self.end_headers()
            self.wfile.write(data)

        elif self.path == "/stream.mjpg":

            self.send_response(200)

            self.send_header(
                "Content-Type",
                "multipart/x-mixed-replace; boundary=FRAME"
            )

            self.send_header(
                "Cache-Control", "no-cache"
            )

            self.end_headers()

            try:

                while True:

                    frame = shared_frame.get()

                    if frame is not None:

                        self.wfile.write(b"--FRAME\r\n")

                        self.wfile.write(
                            b"Content-Type: image/jpeg\r\n"
                        )

                        self.wfile.write(
                            "Content-Length: {}\r\n\r\n".format(
                                len(frame)
                            ).encode("ascii")
                        )

                        self.wfile.write(frame)
                        self.wfile.write(b"\r\n")

                    time.sleep(0.2)

            except (BrokenPipeError, ConnectionResetError):
                pass

        else:

            self.send_error(404)

    def log_message(self, format, *args):
        pass


def latest_bev_file(directory):

    files = glob.glob(
        os.path.join(directory, "*_bev_grid.npy")
    )

    if not files:
        return None

    return max(files, key=os.path.getmtime)


def make_panel(bev, result):

    bev_image = np.zeros(
        (bev.shape[0], bev.shape[1], 3),
        dtype=np.uint8
    )

    bev_image[bev == 0] = (70, 180, 70)
    bev_image[bev == 128] = (0, 210, 230)
    bev_image[bev == 255] = (65, 65, 65)

    planning_image = draw_planning(
        result["costmap"],
        result["path"],
        result["start"],
        result["goal"]
    )

    panel_height = 600
    panel_width = 400

    bev_image = cv2.resize(
        bev_image,
        (panel_width, panel_height),
        interpolation=cv2.INTER_NEAREST
    )

    planning_image = cv2.resize(
        planning_image,
        (panel_width, panel_height),
        interpolation=cv2.INTER_NEAREST
    )

    panel = np.hstack([
        bev_image,
        planning_image
    ])

    panel = cv2.copyMakeBorder(
        panel,
        75, 0, 0, 0,
        cv2.BORDER_CONSTANT,
        value=(25, 25, 25)
    )

    cv2.putText(
        panel,
        "BEV",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        panel,
        "COSTMAP + A*",
        (panel_width + 10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    status = result["status"]

    color = (
        (70, 220, 70)
        if status == "PATH_FOUND"
        else (0, 0, 255)
    )

    text = "{} | Free: {:.1f}% | Path: {:.2f}m".format(
        status,
        result["free_ratio"] * 100,
        result["path_length_m"]
    )

    cv2.putText(
        panel,
        text,
        (10, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2
    )

    return panel


def make_status_frame(message):

    image = np.full(
        (675, 800, 3),
        35,
        dtype=np.uint8
    )

    cv2.putText(
        image,
        message,
        (20, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2
    )

    return image


def save_result(result, output):

    np.save(
        os.path.join(output, "costmap.npy"),
        result["costmap"]
    )

    np.save(
        os.path.join(output, "path_world.npy"),
        np.asarray(
            result["path_world"],
            dtype=np.float32
        ).reshape(-1, 2)
    )

    metadata = {
        "status": result["status"],
        "path_length_m": result["path_length_m"],
        "free_ratio": result["free_ratio"],
        "path_world_m": result["path_world"]
    }

    with open(
        os.path.join(output, "result.json"), "w"
    ) as f:
        json.dump(metadata, f, indent=4)


def invalidate_result(planner, output, status):

    result = {
        "status": status,
        "costmap": np.full(
            (planner.height, planner.width),
            255,
            dtype=np.uint8
        ),
        "path_world": [],
        "path_length_m": 0.0,
        "free_ratio": 0.0
    }

    save_result(result, output)

    image = make_status_frame(status)

    shared_frame.update(image)

    cv2.imwrite(
        os.path.join(output, "latest.jpg"),
        image
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--bev-dir",
        default="outputs/bev"
    )

    parser.add_argument(
        "--calibration",
        default="configs/bev_calibration.json"
    )

    parser.add_argument(
        "--planning-config",
        default="configs/planning.json"
    )

    parser.add_argument(
        "--output",
        default="outputs/live_planning"
    )

    parser.add_argument(
        "--port",
        type=int,
        default=8089
    )

    args = parser.parse_args()

    planner = LocalPlanner(
        args.calibration,
        args.planning_config
    )

    planning_hz = float(
        planner.config["planning_hz"]
    )

    max_age = float(
        planner.config["max_bev_age_sec"]
    )

    if planning_hz <= 0 or max_age <= 0:
        raise ValueError("Invalid planning configuration")

    os.makedirs(args.output, exist_ok=True)

    invalidate_result(
        planner, args.output, "WAITING_FOR_BEV"
    )

    server = StreamingServer(
        ("0.0.0.0", args.port),
        StreamingHandler
    )

    server_thread = threading.Thread(
        target=server.serve_forever,
        daemon=True
    )

    server_thread.start()

    print("[SERVER] Port:", args.port)

    last_key = None
    last_status = None

    try:

        while True:

            try:

                filename = latest_bev_file(args.bev_dir)

                if filename is None:

                    status = "WAITING_FOR_BEV"

                else:

                    mtime = os.path.getmtime(filename)

                    age = time.time() - mtime

                    if age > max_age or age < 0:

                        status = "STALE_BEV"

                    else:

                        status = "READY"

                if status != "READY":

                    if last_status != status:

                        invalidate_result(
                            planner,
                            args.output,
                            status
                        )

                        print("[STATUS]", status)

                    last_status = status
                    last_key = None

                    time.sleep(1.0 / planning_hz)
                    continue

                key = (filename, mtime)

                if key == last_key:

                    time.sleep(1.0 / planning_hz)
                    continue

                bev = np.load(
                    filename,
                    allow_pickle=False
                )

                result = planner.plan(bev)

                panel = make_panel(bev, result)

                shared_frame.update(panel)

                save_result(result, args.output)

                cv2.imwrite(
                    os.path.join(args.output, "latest.jpg"),
                    panel
                )

                print(
                    "[{}] Free={:.2f}% Path={:.2f}m".format(
                        result["status"],
                        result["free_ratio"] * 100,
                        result["path_length_m"]
                    )
                )

                last_key = key
                last_status = result["status"]

            except Exception as e:

                print("[ERROR]", str(e))

                invalidate_result(
                    planner,
                    args.output,
                    "INVALID_BEV"
                )

                last_key = None
                last_status = "INVALID_BEV"

            time.sleep(1.0 / planning_hz)

    except KeyboardInterrupt:

        print("[STOP]")

    finally:

        invalidate_result(
            planner,
            args.output,
            "STOPPED"
        )

        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()