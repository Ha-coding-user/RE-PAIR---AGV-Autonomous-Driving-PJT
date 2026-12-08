"""End-to-end ADE20K Floor Segmentation -> GeoCalib -> ground-plane BEV.

Run from project root:
    python -m tools.visualize_bev --device cuda --index 0 --count 5

Requires existing data.ade20k_dataset.ADE20KFloorDataset and models.lraspp.build_lraspp.
Warning: estimated camera orientation/intrinsics, assumed camera height and ground plane.
This is NOT a verified metric navigability map.
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.ade20k_dataset import ADE20KFloorDataset
from models.lraspp import build_lraspp

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
GREEN = np.array([32, 184, 121], dtype=np.float32)


def parse_args():
    p = argparse.ArgumentParser(description="Single-command ADE20K -> GeoCalib -> Floor BEV")
    p.add_argument("--checkpoint", default="outputs/lraspp_mobilenetv3_baseline/best.pth")
    p.add_argument("--output_dir", "--output-dir", dest="output_dir", default="outputs/evaluation/bev")
    p.add_argument("--split", choices=["training", "validation"], default="validation")
    p.add_argument("--index", type=int, default=0, help="Starting ADE20K dataset index")
    p.add_argument("--count", type=int, default=1, help="Number of consecutive images")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--width", type=int, default=320)
    p.add_argument("--height", type=int, default=240)
    p.add_argument("--camera_height", "--camera-height", dest="camera_height", type=float, default=1.5,
                   help="ASSUMED camera height above flat ground, meters")
    p.add_argument("--x_min", type=float, default=0.2)
    p.add_argument("--x_max", type=float, default=6.0)
    p.add_argument("--y_min", type=float, default=-3.0)
    p.add_argument("--y_max", type=float, default=3.0)
    p.add_argument("--resolution", type=float, default=0.04, help="meters/cell under assumed scale")
    p.add_argument("--alpha", type=float, default=0.4)
    return p.parse_args()


def path(value):
    value = Path(value)
    return value if value.is_absolute() else ROOT / value


def to_scalar(t):
    return float(torch.as_tensor(t).detach().cpu().reshape(-1)[0].item())


def image_rgb_from_tensor(image):
    a = image.detach().cpu().permute(1, 2, 0).numpy()
    return np.clip((a * STD + MEAN) * 255, 0, 255).astype(np.uint8)


def load_segmentation_model(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    weights = checkpoint
    if isinstance(checkpoint, dict):
        weights = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
    model = build_lraspp(num_classes=2, pretrained_backbone=False)
    model.load_state_dict(weights)
    return model.to(device).eval()


def estimate_camera(geocalib_model, image_path, device):
    """GeoCalib consumes ORIGINAL image, and outputs K + gravity in camera optical frame.

    Camera optical: +x right, +y down, +z forward.
    Gravity points downward (not camera up).
    """
    source_image = geocalib_model.load_image(str(image_path)).to(device)
    with torch.inference_mode():
        result = geocalib_model.calibrate(source_image, camera_model="pinhole")
    K = result["camera"].K.detach().cpu().numpy().reshape(-1, 3, 3)[0].astype(np.float64)
    gravity = result["gravity"].vec3d.detach().cpu().numpy().reshape(-1, 3)[0].astype(np.float64)
    vfov = to_scalar(result["camera"].vfov)
    roll = to_scalar(result["gravity"].roll)
    pitch = to_scalar(result["gravity"].pitch)
    if (not np.isfinite(K).all() or not np.isfinite(gravity).all()
            or min(K[0, 0], K[1, 1]) <= 0 or not 0.05 < vfov < 3.0):
        raise ValueError("GeoCalib returned invalid camera parameters")
    gravity_norm = np.linalg.norm(gravity)
    if gravity_norm < 1e-6:
        raise ValueError("Invalid gravity direction")
    return K, gravity / gravity_norm, {"roll_rad": roll, "pitch_rad": pitch,
                                      "vfov_rad": vfov, "gravity_camera": gravity.tolist(),
                                      "K_original": K.tolist(), "camera_model": "pinhole"}


def camera_to_local_rotation(gravity):
    """Camera-to-level-local rotation; +X image-heading forward, +Y left, +Z up.

    No absolute yaw is estimated. Forward defined by horizontal projection of camera optical +Z.
    """
    down = gravity / np.linalg.norm(gravity)
    forward = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    forward = forward - np.dot(forward, down) * down
    norm = np.linalg.norm(forward)
    if norm < 1e-5:
        raise ValueError("Camera is near vertical; forward heading cannot be defined reliably")
    forward /= norm
    right = np.cross(down, forward)
    right /= np.linalg.norm(right)
    up = -down
    R = np.vstack([forward, -right, up])
    if np.linalg.det(R) < 0.99:
        raise ValueError("Invalid camera-to-local rotation")
    return R


def scale_K(K_original, source_size, target_size):
    """Coordinate transform for FULL-FRAME resize (not crop/letterbox)."""
    src_w, src_h = source_size
    dst_w, dst_h = target_size
    sx, sy = dst_w / src_w, dst_h / src_h
    A = np.array([[sx, 0, (sx - 1) * 0.5],
                  [0, sy, (sy - 1) * 0.5], [0, 0, 1]], dtype=np.float64)
    return A @ K_original


def ground_to_bev(rgb, mask, K, gravity, args):
    """Inverse mapping: fixed ground cells -> camera pixels -> cv2.remap."""
    h, w = rgb.shape[:2]
    bev_h = math.ceil((args.x_max - args.x_min) / args.resolution)
    bev_w = math.ceil((args.y_max - args.y_min) / args.resolution)
    if bev_h * bev_w > 2_000_000:
        raise ValueError("BEV exceeds 2,000,000 cells; enlarge --resolution or narrow bounds")

    rr, cc = np.indices((bev_h, bev_w), dtype=np.float64)
    x = args.x_max - (rr + 0.5) * args.resolution
    y = args.y_max - (cc + 0.5) * args.resolution
    ground = np.stack([x, y, np.zeros_like(x)], axis=0).reshape(3, -1)
    camera_center = np.array([[0.0], [0.0], [args.camera_height]])
    R = camera_to_local_rotation(gravity)
    cam = R.T @ (ground - camera_center)
    depth = cam[2]
    in_front = depth > 1e-6
    safe_depth = np.where(in_front, depth, 1.0)
    u = K[0, 0] * cam[0] / safe_depth + K[0, 2]
    v = K[1, 1] * cam[1] / safe_depth + K[1, 2]
    valid = (in_front & np.isfinite(u) & np.isfinite(v) &
             (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1))
    map_x = np.where(valid, u, -1).reshape(bev_h, bev_w).astype(np.float32)
    map_y = np.where(valid, v, -1).reshape(bev_h, bev_w).astype(np.float32)
    valid = valid.reshape(bev_h, bev_w)

    bev_rgb = cv2.remap(rgb, map_x, map_y, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    bev_mask = cv2.remap(mask, map_x, map_y, cv2.INTER_NEAREST,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    bev_rgb[~valid] = 0
    bev_mask[~valid] = 255
    return bev_rgb, bev_mask, valid


def overlay(rgb, mask, alpha):
    out = rgb.astype(np.float32).copy()
    sel = mask == 1
    out[sel] = (1 - alpha) * out[sel] + alpha * GREEN
    return np.clip(out, 0, 255).astype(np.uint8)


def mask_to_rgb(mask):
    canvas = np.zeros((*mask.shape, 3), dtype=np.uint8)
    canvas[mask == 0] = (35, 39, 45)
    canvas[mask == 1] = (32, 184, 121)
    canvas[mask == 255] = (105, 105, 105)
    return canvas


def font(size=15):
    for candidate in ("C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def save_panel(images, titles, output, detail):
    box = 340
    top, bottom = 45, 70
    canvas = Image.new("RGB", (box * len(images), box + top + bottom), (244, 244, 244))
    draw = ImageDraw.Draw(canvas)
    f = font()
    for i, (image, title) in enumerate(zip(images, titles)):
        pil = Image.fromarray(image)
        scale = min(box / pil.width, box / pil.height)
        pil = pil.resize((max(1, round(pil.width * scale)), max(1, round(pil.height * scale))),
                         Image.Resampling.NEAREST if i == 2 else Image.Resampling.BILINEAR)
        x = i * box + (box - pil.width) // 2
        y = top + (box - pil.height) // 2
        canvas.paste(pil, (x, y))
        draw.text((i * box + 10, 13), title, font=f, fill=(18, 18, 18))
    draw.text((10, top + box + 10), detail, font=f, fill=(30, 30, 30))
    draw.text((10, top + box + 38), "Green: floor | Gray: unknown | Estimated camera, assumed height/flat ground", font=f,
              fill=(72, 72, 72))
    canvas.save(output)


def save_json(output, value):
    with output.open("w", encoding="utf-8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)


def main():
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable: use --device cpu")
    if args.count <= 0 or args.index < 0 or args.width <= 0 or args.height <= 0:
        raise ValueError("Invalid image index, count, width or height")
    if not (0 <= args.alpha <= 1) or args.camera_height <= 0 or args.resolution <= 0:
        raise ValueError("Invalid alpha, camera height or resolution")
    if args.x_min >= args.x_max or args.y_min >= args.y_max:
        raise ValueError("Invalid BEV bounds")

    device = torch.device(args.device)
    dataset = ADE20KFloorDataset(root=ROOT / "datasets", split=args.split,
                                  image_size=(args.height, args.width))
    if args.index >= len(dataset):
        raise IndexError(f"Index {args.index} outside dataset size {len(dataset)}")
    end = min(len(dataset), args.index + args.count)
    ckpt_path = path(args.checkpoint)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing model checkpoint: {ckpt_path}")
    out_dir = path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Deferred import gives a clear error if GeoCalib is not installed.
    try:
        from geocalib import GeoCalib
    except ImportError as exc:
        raise RuntimeError('GeoCalib missing. Run: pip install -e "git+https://github.com/cvg/GeoCalib#egg=geocalib"') from exc

    print(f"Loading floor model: {ckpt_path}")
    floor_model = load_segmentation_model(ckpt_path, device)
    print("Loading GeoCalib model (pinhole weights)...")
    geo_model = GeoCalib().to(device).eval()

    summary = []
    for idx in tqdm(range(args.index, end), desc="Camera + Floor -> BEV"):
        image_path = Path(dataset.samples[idx][0])
        image_tensor, gt_tensor = dataset[idx]
        rgb = image_rgb_from_tensor(image_tensor)
        with Image.open(image_path) as original:
            src_size = original.size

        try:
            # GeoCalib sees the full original, not the transformed segmentation input.
            K_original, gravity, camera_meta = estimate_camera(geo_model, image_path, device)
            K_model = scale_K(K_original, src_size, (args.width, args.height))

            with torch.inference_mode():
                logits = floor_model(image_tensor.unsqueeze(0).to(device))["out"]
                pred = logits.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)

            bev_rgb, bev_mask, valid = ground_to_bev(rgb, pred, K_model, gravity, args)
            cam_overlay = overlay(rgb, pred, args.alpha)
            bev_overlay = overlay(bev_rgb, bev_mask, args.alpha)
            bev_overlay[~valid] = (90, 90, 90)
            color_mask = mask_to_rgb(bev_mask)

            stem = image_path.stem
            Image.fromarray(bev_rgb).save(out_dir / f"{stem}_bev_rgb.png")
            Image.fromarray(bev_mask).save(out_dir / f"{stem}_bev_mask.png")
            Image.fromarray(bev_overlay).save(out_dir / f"{stem}_bev_overlay.png")
            save_panel([cam_overlay, bev_rgb, color_mask, bev_overlay],
                       ["RGB + Floor", "BEV RGB", "BEV Floor Mask", "BEV Overlay"],
                       out_dir / f"{stem}_panel.png",
                       f"Index {idx} | Roll {math.degrees(camera_meta['roll_rad']):.1f} deg | "
                       f"Pitch {math.degrees(camera_meta['pitch_rad']):.1f} deg | "
                       f"VFOV {math.degrees(camera_meta['vfov_rad']):.1f} deg | "
                       f"Valid {valid.mean():.1%}")

            meta = {
                "image": image_path.name, "index": idx, "source_size_wh": list(src_size),
                "model_size_wh": [args.width, args.height],
                "camera": camera_meta, "K_model": K_model.tolist(),
                "camera_height_m_ASSUMED": args.camera_height,
                "heading": "Local +X = camera heading projection, absolute yaw unknown",
                "ground": "z=0 flat plane ASSUMED",
                "bev_bounds_m_ASSUMED": {"x_min": args.x_min, "x_max": args.x_max,
                                          "y_min": args.y_min, "y_max": args.y_max},
                "resolution_m_per_cell_ASSUMED": args.resolution,
                "valid_bev_fraction": float(valid.mean()),
                "note": "Estimated intrinsics/gravity and assumed height; not metric BEV ground truth. "
                        "Non-floor is not necessarily an obstacle; floor is not necessarily safe to drive. "
                        "Input segmentation dataset may stretch source aspect ratio."
            }
            save_json(out_dir / f"{stem}_metadata.json", meta)
            summary.append({"index": idx, "image": image_path.name, "status": "ok",
                            "valid_bev_fraction": round(float(valid.mean()), 5), "error": ""})
            tqdm.write(f"[OK] {image_path.name} valid={valid.mean():.1%}")
            if valid.mean() < 0.02:
                tqdm.write("[WARN] Very few visible BEV cells; choose another scene / bounds.")
        except Exception as exc:
            summary.append({"index": idx, "image": image_path.name, "status": "failed",
                            "valid_bev_fraction": "", "error": f"{type(exc).__name__}: {exc}"})
            tqdm.write(f"[ERROR] {image_path.name}: {exc}")

    csv_path = out_dir / "summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["index", "image", "status", "valid_bev_fraction", "error"])
        writer.writeheader()
        writer.writerows(summary)
    count_ok = sum(row["status"] == "ok" for row in summary)
    print(f"Completed: {count_ok}/{len(summary)} images | Output: {out_dir.resolve()}")
    if not count_ok:
        raise RuntimeError("No BEV output succeeded. Check errors in summary.csv")


if __name__ == "__main__":
    main()
