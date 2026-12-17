"""Offline ONNX camera replay. No motor imports or device access required."""
from pathlib import Path
import cv2
import numpy as np


def replay_video(args, nav):
    net = cv2.dnn.readNetFromONNX(str(args.onnx))
    single = args.video.suffix.lower() in (".jpg", ".jpeg", ".png")
    camera = None if single else cv2.VideoCapture(str(args.video))
    status = None
    try:
        while True:
            if single:
                frame = cv2.imread(str(args.video))
                ok = frame is not None
            else:
                ok, frame = camera.read()
            if not ok:
                break
            if frame.shape[:2] != (nav.bev.height_img, nav.bev.width_img):
                raise ValueError("Video dimensions must match calibration")
            rgb = frame[:, :, ::-1].astype(np.float32)/255.
            rgb -= np.array([.485, .456, .406], np.float32)
            rgb /= np.array([.229, .224, .225], np.float32)
            net.setInput(np.ascontiguousarray(rgb.transpose(2, 0, 1)[None]))
            logits = net.forward()
            if logits.shape != (1, 2) + frame.shape[:2] or not np.isfinite(logits).all():
                raise ValueError("Unexpected ONNX output")
            status, v, w = nav.step(frame, logits.argmax(1)[0].astype(np.uint8))
            print(status, nav.xy, v, w)
            if args.show:
                cv2.imshow("Camera BEV", nav.panel(status))
                if cv2.waitKey(1) == 27:
                    break
            if single or nav.failed or status == "ARRIVED":
                break
    finally:
        if camera is not None:
            camera.release()
        if args.show:
            cv2.destroyAllWindows()
    if status is None:
        raise ValueError("No video frames")
    nav.save(args.output, status)
    return int(status not in ("ARRIVED", "MAPPING", "PATH_FOUND"))
