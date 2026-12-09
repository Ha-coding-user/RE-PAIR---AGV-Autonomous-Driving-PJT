"""JETANK SafeNav — live CSI -> TensorRT floor mask -> MJPEG preview.
Run in the existing jetbot_jupyter container; does not command motors.
"""
import argparse
import json
import os
import time

import cv2
import numpy as np

from camera.jetbot_source import JetBotCamera
from perception.trt_floor import FloorTRT
from visualization.render import make_panel
from visualization.mjpeg_server import SharedFrames, PreviewServer


def args_parser():
    p = argparse.ArgumentParser()
    p.add_argument('--engine', default='/workspace/JETANK_SafeNav/models/lraspp_floor_fp16.engine')
    p.add_argument('--output', default='/workspace/JETANK_SafeNav/outputs')
    p.add_argument('--port', type=int, default=8088)
    p.add_argument('--host', default='0.0.0.0')
    p.add_argument('--camera-color', choices=('bgr', 'rgb'), default='bgr')
    p.add_argument('--max-frames', type=int, default=0,
                   help='0 means run until Ctrl+C')
    p.add_argument('--save-every', type=int, default=120,
                   help='save sample every N iterations; 0 disables')
    p.add_argument('--preview-fps', type=float, default=5.0,
                   help='cap HTTP JPEG encode/publish frequency to reduce CPU load')
    p.add_argument('--jpg-quality', type=int, default=75)
    return p.parse_args()


def main():
    args = args_parser()
    if args.preview_fps <= 0 or not (1 <= args.jpg_quality <= 100):
        raise ValueError('Invalid preview-fps or jpg-quality')
    if args.max_frames < 0 or args.save_every < 0:
        raise ValueError('max-frames / save-every must be >= 0')
    if not os.path.isfile(args.engine):
        raise IOError('Engine file not found: {}'.format(args.engine))
    if not os.path.isdir(args.output):
        os.makedirs(args.output)

    segmenter = None
    camera = None
    server = None
    shared = SharedFrames()
    processed = 0
    t_start = time.monotonic()
    last_preview = 0.0
    last_print = t_start
    latencies = []
    try:
        segmenter = FloorTRT(args.engine)
        camera = JetBotCamera(segmenter.width, segmenter.height, args.camera_color)
        server = PreviewServer(shared, args.host, args.port)
        server.start()
        print('[LIVE] Listening on {}:{} (inside the container)'.format(args.host, args.port))
        print('[INFO] Camera -> TensorRT -> mask/overlay; motors are NOT controlled.')
        while args.max_frames == 0 or processed < args.max_frames:
            loop_start = time.monotonic()
            bgr = camera.read()
            if bgr is None:
                time.sleep(0.02)
                continue
            mask, timings = segmenter.predict(bgr)
            processed += 1
            latencies.append(timings['total_ms'])
            if len(latencies) > 200:
                latencies.pop(0)
            now = time.monotonic()
            fps = processed / max(now - t_start, 1e-9)
            floor_percent = float(100.0 * np.mean(mask == 1))
            save_due = args.save_every > 0 and (processed == 1 or processed % args.save_every == 0)
            preview_due = now - last_preview >= 1.0 / args.preview_fps
            if preview_due or save_due:
                panel, binary, overlay = make_panel(bgr, mask, fps,
                                                      timings['total_ms'], floor_percent)
                if preview_due:
                    ok, encoded = cv2.imencode('.jpg', panel,
                                                [int(cv2.IMWRITE_JPEG_QUALITY), args.jpg_quality])
                    if ok:
                        shared.publish(encoded.tobytes(), {
                            'state': 'running', 'frames_processed': processed,
                            'loop_fps': round(fps, 2),
                            'process_ms': round(timings['total_ms'], 2),
                            'trt_transfer_ms': round(timings['trt_transfer_ms'], 2),
                            'p95_process_ms': round(float(np.percentile(latencies, 95)), 2),
                            'floor_percent': round(floor_percent, 2),
                            'note': 'loop FPS is not unique camera capture FPS'})
                        last_preview = now
                if save_due:
                    prefix = os.path.join(args.output, 'frame_{:06d}'.format(processed))
                    cv2.imwrite(prefix + '_rgb.jpg', bgr)
                    cv2.imwrite(prefix + '_mask.png', binary)
                    cv2.imwrite(prefix + '_overlay.jpg', overlay)
                    cv2.imwrite(prefix + '_panel.jpg', panel)
                    print('[SAVE]', prefix)
            if now - last_print >= 5.0:
                print('[PERF] frames={} loop_fps={:.1f} process={:.1f}ms p95={:.1f}ms floor={:.1f}%'.format(
                    processed, fps, timings['total_ms'], np.percentile(latencies, 95), floor_percent))
                last_print = now
    except KeyboardInterrupt:
        print('\n[STOP] Interrupted by user')
    finally:
        print('[STOP] Processed {} loops in {:.1f}s'.format(processed, time.monotonic()-t_start))
        if server is not None:
            server.close()
        if camera is not None:
            camera.close()
        if segmenter is not None:
            segmenter.close()


if __name__ == '__main__':
    main()
