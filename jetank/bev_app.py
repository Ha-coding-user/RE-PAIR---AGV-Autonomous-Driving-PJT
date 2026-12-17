"""Live CSI -> TRT segmentation -> calibrated ground-plane BEV -> browser.
Run in existing jetbot_jupyter container, from /workspace/jetank.
No motor commands. Unknown or nonfloor must NOT be interpreted as safe travel space.
"""
import argparse
import os
import time
import cv2
import numpy as np
from camera.jetbot_source import JetBotCamera
from perception.trt_floor import FloorTRT
from visualization.render import make_panel
from visualization.mjpeg_server import SharedFrames, PreviewServer
from mapping.bev import FloorBEV


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--engine', default='models/lraspp_floor_jetank_fp16.engine')
    p.add_argument('--calibration', default='configs/bev_calibration.json')
    p.add_argument('--output', default='outputs/bev')
    p.add_argument('--camera-color', choices=('bgr', 'rgb'), default='bgr')
    p.add_argument('--host', default='0.0.0.0')
    p.add_argument('--port', type=int, default=8088)
    p.add_argument('--preview-fps', type=float, default=5.)
    p.add_argument('--save-every', type=int, default=120)
    p.add_argument('--max-frames', type=int, default=0)
    args = p.parse_args()
    if args.preview_fps <= 0 or args.save_every < 0 or args.max_frames < 0:
        p.error('Invalid preview-fps, save-every or max-frames')
    if not os.path.isfile(args.engine):
        p.error('Engine not found: {}'.format(args.engine))
    if not os.path.isfile(args.calibration):
        p.error('Calibration missing: {}. Run tools/calibrate_bev.py on laptop first.'.format(args.calibration))
    if not os.path.exists(args.output):
        os.makedirs(args.output)
    segmenter = None
    camera = None
    server = None
    shared = SharedFrames()
    bev = FloorBEV(args.calibration)
    processed = 0
    first = time.monotonic()
    last_preview = 0.
    last_log = first
    try:
        segmenter = FloorTRT(args.engine)
        if (segmenter.height, segmenter.width) != (bev.height_img, bev.width_img):
            raise RuntimeError('Camera/engine/calibration resolution mismatch')
        camera = JetBotCamera(segmenter.width, segmenter.height, args.camera_color)
        server = PreviewServer(shared, args.host, args.port)
        server.start()
        print('[LIVE] http://{}:{}/; four panels RGB / Mask / Overlay / BEV'.format(args.host, args.port))
        print('[SAFETY] Visualization only. No verified free space or motor commands.')
        while args.max_frames == 0 or processed < args.max_frames:
            bgr = camera.read()
            if bgr is None:
                time.sleep(0.02)
                continue
            mask, timings = segmenter.predict(bgr)
            grid = bev.project(mask)
            processed += 1
            now = time.monotonic()
            fps = processed / max(now-first, 1e-6)
            due_save = args.save_every > 0 and (processed == 1 or processed % args.save_every == 0)
            due_preview = now - last_preview >= 1./args.preview_fps
            if due_save or due_preview:
                panel3, binary, overlay = make_panel(bgr, mask, fps, timings['total_ms'], float((mask==1).mean()*100))
                bev_frame = bev.render(grid, width=segmenter.width, height=segmenter.height)
                header = np.zeros((42, segmenter.width, 3), dtype=np.uint8)
                cv2.putText(header, 'Ground BEV', (8, 25), cv2.FONT_HERSHEY_SIMPLEX, .58, (255,255,255), 1)
                panel = np.concatenate((panel3, np.concatenate((header, bev_frame), axis=0)), axis=1)
                if due_preview:
                    ok, jpg = cv2.imencode('.jpg', panel, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                    if ok:
                        shared.publish(jpg.tobytes(), {
                            'state':'running', 'frames_processed':processed,
                            'loop_fps':round(fps,2), 'process_ms':round(timings['total_ms'],2),
                            'observed_floor_cells':int((grid==0).sum()),
                            'unconfirmed_nonfloor_cells':int((grid==128).sum()),
                            'unknown_cells':int((grid==255).sum()),
                            'note':'BEV valid only for physically measured floor polygon; not an obstacle map'
                        })
                        last_preview = now
                if due_save:
                    prefix = os.path.join(args.output, 'frame_{:06d}'.format(processed))
                    cv2.imwrite(prefix + '_rgb.jpg', bgr)
                    cv2.imwrite(prefix + '_floor_mask.png', binary)
                    cv2.imwrite(prefix + '_overlay.jpg', overlay)
                    cv2.imwrite(prefix + '_bev.png', bev_frame)
                    cv2.imwrite(prefix + '_panel.jpg', panel)
                    np.save(prefix + '_bev_grid.npy', grid)
                    print('[SAVE]', prefix, flush=True)
            if now-last_log > 5.:
                print('[PERF] count={} fps={:.1f} trt={:.1f}ms floor_cells={}'.format(
                    processed, fps, timings['total_ms'], int((grid==0).sum())), flush=True)
                last_log = now
    except KeyboardInterrupt:
        print('[STOP] User interrupt')
    finally:
        if server is not None:
            server.close()
        if camera is not None:
            camera.close()
        if segmenter is not None:
            segmenter.close()

if __name__ == '__main__':
    main()
