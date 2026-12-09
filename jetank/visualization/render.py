import cv2
import numpy as np


def make_panel(bgr, mask, fps, total_ms, floor_percent):
    h, w = bgr.shape[:2]
    if mask.shape != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    binary = (mask.astype(np.uint8) * 255)
    mask_bgr = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
    overlay = bgr.copy()
    floor = mask == 1
    if np.any(floor):
        overlay[floor] = (0.6 * overlay[floor].astype(np.float32) +
                          0.4 * np.array([0, 255, 0], dtype=np.float32)).astype(np.uint8)
    panel = np.concatenate((bgr, mask_bgr, overlay), axis=1)
    bar = np.zeros((42, w * 3, 3), dtype=np.uint8)
    cv2.putText(bar, 'RGB', (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1)
    cv2.putText(bar, 'Floor Mask', (w+12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1)
    cv2.putText(bar, 'Overlay', (2*w+12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1)
    panel = np.concatenate((bar, panel), axis=0)
    info = 'Loop {:.1f} FPS | Process {:.1f} ms | Floor {:.1f}%'.format(fps, total_ms, floor_percent)
    cv2.putText(panel, info, (8, panel.shape[0]-9), cv2.FONT_HERSHEY_SIMPLEX,
                0.44, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(panel, info, (8, panel.shape[0]-9), cv2.FONT_HERSHEY_SIMPLEX,
                0.44, (255, 255, 255), 1, cv2.LINE_AA)
    return panel, binary, overlay
