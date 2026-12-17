"""Annotate floor polygons. Requires desktop OpenCV GUI (run on laptop)."""
import argparse
from pathlib import Path
import cv2
import numpy as np

EXTS = {'.jpg', '.jpeg', '.png', '.bmp'}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--images', default='datasets/JETANK/raw')
    p.add_argument('--masks', default='datasets/JETANK/masks')
    p.add_argument('--max_width', type=int, default=1100)
    a = p.parse_args()
    root = Path(a.images)
    mask_root = Path(a.masks)
    files = sorted(x for x in root.rglob('*') if x.is_file() and x.suffix.lower() in EXTS)
    if not files:
        raise SystemExit('No images in {}'.format(root))

    window = 'JETANK Floor Annotation'
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    idx = 0
    while idx < len(files):
        image_path = files[idx]
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            print('Cannot read:', image_path)
            idx += 1
            continue
        h, w = image.shape[:2]
        mask_path = mask_root / image_path.relative_to(root).with_suffix('.png')
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        mask = (cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                if mask_path.exists() else None)
        if mask is None or mask.shape != (h, w):
            mask = np.zeros((h, w), dtype=np.uint8)
        points = []
        history = []
        label = [1]
        scale = min(1.0, a.max_width / float(w))
        def mouse(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                points.append((min(w-1, max(0, round(x / scale))),
                               min(h-1, max(0, round(y / scale) - 74))))
        cv2.setMouseCallback(window, mouse)
        while True:
            draw = image.copy()
            green = mask == 1
            other = mask == 255
            draw[green] = (0.55 * draw[green] + 0.45 * np.array([0, 220, 0])).astype(np.uint8)
            draw[other] = (0.55 * draw[other] + 0.45 * np.array([180, 90, 180])).astype(np.uint8)
            if len(points) > 1:
                cv2.polylines(draw, [np.array(points, dtype=np.int32)], False, (0,255,255), 2)
            for x, y in points:
                cv2.circle(draw, (x, y), 3, (0, 0, 255), -1)
            bar = np.zeros((74,w,3),dtype=np.uint8)
            cv2.putText(bar, '{}/{} {} | mode={} | Click pts, SPACE=fill, 1=floor, 2=ignore'.format(
                idx+1,len(files),image_path.name,label[0]), (5,22),cv2.FONT_HERSHEY_SIMPLEX,.42,(255,255,255),1)
            cv2.putText(bar, 's=save next | p=previous | u=undo pt | z=undo polygon | c=clear | q=quit',
                        (5,48),cv2.FONT_HERSHEY_SIMPLEX,.4,(255,255,255),1)
            canvas = np.vstack([bar,draw])
            if scale != 1:
                canvas = cv2.resize(canvas,(round(w*scale),round((h+74)*scale)))
            cv2.imshow(window,canvas)
            key = cv2.waitKey(20)&0xFF
            if key == ord('1'): label[0] = 1
            elif key == ord('2'): label[0] = 255
            elif key == ord('u') and points: points.pop()
            elif key == ord('z') and history: mask = history.pop()
            elif key == ord('c'):
                history.append(mask.copy()); mask[:] = 0; points.clear()
            elif key == 32 and len(points)>=3:
                history.append(mask.copy())
                cv2.fillPoly(mask,[np.asarray(points,np.int32)],label[0])
                points.clear()
            elif key == ord('s'):
                if points:
                    print('Unfinished polygon not saved; press SPACE first')
                    continue
                cv2.imwrite(str(mask_path),mask)
                print('Saved',mask_path)
                idx+=1; break
            elif key == ord('p'):
                idx=max(0,idx-1); break
            elif key == ord('q'):
                cv2.destroyAllWindows(); return
    cv2.destroyAllWindows()

if __name__ == '__main__': main()
