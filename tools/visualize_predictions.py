
import argparse
import csv
import random
from pathlib import Path
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.ade20k_dataset import ADE20KFloorDataset
from models.lraspp import build_lraspp


# ImageNet normalization
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Overlay colors (RGB)
COLOR_GT = (59, 130, 246)       # Blue
COLOR_PRED = (32, 184, 121)     # Green

COLOR_TP = (32, 184, 121)       # Green
COLOR_FP = (239, 68, 68)        # Red
COLOR_FN = (246, 196, 83)       # Yellow


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Visualize ADE20K floor segmentation predictions "
            "using transparent overlays."
        )
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        default="outputs/lraspp_mobilenetv3_baseline/best.pth",
    )
    parser.add_argument(
        "--output_dir",
        "--output-dir",
        dest="output_dir",
        type=str,
        default="outputs/evaluation/visualizations",
    )
    parser.add_argument(
        "--split",
        choices=["training", "validation"],
        default="validation",
    )
    parser.add_argument(
        "--scan_count",
        "--scan-count",
        dest="scan_count",
        type=int,
        default=100,
        help="Number of samples to evaluate. 0 = all.",
    )
    parser.add_argument(
        "--save_count",
        "--save-count",
        dest="save_count",
        type=int,
        default=20,
        help="Number of visualization images to save.",
    )
    parser.add_argument(
        "--selection",
        choices=["first", "random"],
        default="random",
    )
    parser.add_argument(
        "--rank",
        choices=[
            "none",
            "worst_iou",
            "most_fp",
            "highest_fpr",
            "best_iou",
        ],
        default="worst_iou",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.4,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )
    parser.add_argument(
        "--height",
        type=int,
        default=240,
    )
    parser.add_argument(
        "--width",
        type=int,
        default=320,
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu",
    )

    return parser.parse_args()


def resolve_path(path):
    path = Path(path)

    if path.is_absolute():
        return path

    return ROOT / path


def denormalize(image_tensor):
    """
    [3, H, W] normalized tensor
    -> [H, W, 3] uint8 RGB image
    """
    image = (
        image_tensor.detach()
        .cpu()
        .permute(1, 2, 0)
        .numpy()
    )

    image = image * STD + MEAN
    image = np.clip(image, 0.0, 1.0)

    return (image * 255.0).astype(np.uint8)


def calculate_metrics(gt, pred):
    """
    gt:
      0 = non-floor
      1 = floor
      255 = ignore

    pred:
      0 = non-floor
      1 = floor
    """
    valid = gt != 255

    tp = int(np.count_nonzero(
        valid & (gt == 1) & (pred == 1)
    ))
    fp = int(np.count_nonzero(
        valid & (gt == 0) & (pred == 1)
    ))
    fn = int(np.count_nonzero(
        valid & (gt == 1) & (pred == 0)
    ))
    tn = int(np.count_nonzero(
        valid & (gt == 0) & (pred == 0)
    ))

    def safe_div(a, b, empty=0.0):
        return a / b if b > 0 else empty

    union = tp + fp + fn

    floor_iou = safe_div(tp, union, empty=1.0)

    return {
        "floor_iou": floor_iou,
        "precision": safe_div(tp, tp + fp),
        "recall": safe_div(tp, tp + fn),
        "false_positive_rate": safe_div(fp, fp + tn),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "gt_floor_pixels": tp + fn,
        "pred_floor_pixels": tp + fp,
    }


def make_overlay(rgb, mask, color, alpha=0.4):
    """
    Apply transparent color to mask region.

    rgb: [H, W, 3] uint8
    mask: [H, W] boolean
    """
    result = rgb.astype(np.float32).copy()
    mask = mask.astype(bool)

    color = np.asarray(color, dtype=np.float32)

    result[mask] = (
        (1.0 - alpha) * result[mask]
        + alpha * color
    )

    return np.clip(result, 0, 255).astype(np.uint8)


def make_error_overlay(rgb, gt, pred, alpha=0.4):
    """
    TP: green
    FP: red
    FN: yellow

    TN and ignored pixels: original RGB
    """
    valid = gt != 255

    tp_mask = valid & (gt == 1) & (pred == 1)
    fp_mask = valid & (gt == 0) & (pred == 1)
    fn_mask = valid & (gt == 1) & (pred == 0)

    result = rgb.copy()

    result = make_overlay(
        result, tp_mask, COLOR_TP, alpha
    )
    result = make_overlay(
        result, fp_mask, COLOR_FP, alpha
    )
    result = make_overlay(
        result, fn_mask, COLOR_FN, alpha
    )

    return result


def get_font(size=16):
    """
    Try to load a readable font.
    Fall back to PIL's default font.
    """
    candidates = [
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]

    for font_path in candidates:
        if Path(font_path).exists():
            try:
                return ImageFont.truetype(
                    font_path, size=size
                )
            except OSError:
                pass

    return ImageFont.load_default()


def save_visualization(
    rgb,
    gt,
    pred,
    metrics,
    save_path,
    alpha=0.4,
):
    """
    Save a 4-panel visualization:

    1. RGB Input
    2. GT Overlay
    3. Prediction Overlay
    4. Error Overlay
    """
    h, w = gt.shape

    if rgb.shape[:2] != (h, w):
        raise ValueError(
            f"Shape mismatch: RGB={rgb.shape}, GT={gt.shape}"
        )

    if pred.shape != gt.shape:
        raise ValueError(
            f"Shape mismatch: Pred={pred.shape}, GT={gt.shape}"
        )

    valid = gt != 255

    gt_mask = valid & (gt == 1)
    pred_mask = valid & (pred == 1)

    gt_overlay = make_overlay(
        rgb,
        mask=gt_mask,
        color=COLOR_GT,
        alpha=alpha,
    )

    pred_overlay = make_overlay(
        rgb,
        mask=pred_mask,
        color=COLOR_PRED,
        alpha=alpha,
    )

    error_overlay = make_error_overlay(
        rgb,
        gt,
        pred,
        alpha=alpha,
    )

    panels = [
        ("RGB Input", rgb),
        ("GT Overlay", gt_overlay),
        ("Prediction Overlay", pred_overlay),
        ("Error Overlay", error_overlay),
    ]

    panel_count = len(panels)

    header_height = 44
    footer_height = 75

    canvas_width = w * panel_count
    canvas_height = (
        header_height + h + footer_height
    )

    canvas = Image.new(
        "RGB",
        (canvas_width, canvas_height),
        color=(245, 245, 245),
    )

    draw = ImageDraw.Draw(canvas)

    title_font = get_font(17)
    info_font = get_font(15)

    for i, (title, panel) in enumerate(panels):
        x = i * w

        canvas.paste(
            Image.fromarray(panel, mode="RGB"),
            (x, header_height),
        )

        draw.text(
            (x + 10, 12),
            title,
            fill=(20, 20, 20),
            font=title_font,
        )

    info_y = header_height + h + 12

    metric_text = (
        f"Floor IoU: {metrics['floor_iou']:.4f}    "
        f"Precision: {metrics['precision']:.4f}    "
        f"Recall: {metrics['recall']:.4f}    "
        f"FPR: {metrics['false_positive_rate']:.4f}"
    )

    draw.text(
        (12, info_y),
        metric_text,
        fill=(20, 20, 20),
        font=info_font,
    )

    legend_text = (
        "GT: Blue   |   Prediction: Green   |   "
        "FP: Red   |   FN: Yellow"
    )

    draw.text(
        (12, info_y + 29),
        legend_text,
        fill=(70, 70, 70),
        font=info_font,
    )

    save_path = Path(save_path)
    save_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    canvas.save(save_path)


def load_model(checkpoint_path, device):
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    model = build_lraspp(
        num_classes=2,
        pretrained_backbone=False,
    )

    # Compatible with training checkpoints
    # that store weights under "model".
    if "model" in checkpoint:
        state_dict = checkpoint["model"]
    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)

    model = model.to(device)
    model.eval()

    return model, checkpoint


def predict_mask(model, image, device):
    """
    image: [3, H, W]
    return: [H, W] uint8 prediction
    """
    input_tensor = image.unsqueeze(0).to(device)

    logits = model(input_tensor)["out"]

    pred = (
        logits.argmax(dim=1)[0]
        .cpu()
        .numpy()
        .astype(np.uint8)
    )

    return pred


def main():
    args = parse_args()

    # -------------------------
    # 0. Validate Arguments
    # -------------------------
    if args.scan_count < 0:
        raise ValueError(
            "--scan_count must be >= 0"
        )

    if args.save_count < 0:
        raise ValueError(
            "--save_count must be >= 0"
        )

    if not 0.0 <= args.alpha <= 1.0:
        raise ValueError(
            "--alpha must be between 0 and 1"
        )

    if args.height <= 0 or args.width <= 0:
        raise ValueError(
            "Image dimensions must be positive."
        )

    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA device is unavailable."
            )

    device = torch.device(args.device)

    if device.type == "cpu":
        torch.set_num_threads(
            min(4, torch.get_num_threads())
        )

    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # -------------------------
    # 1. Load Dataset
    # -------------------------
    dataset = ADE20KFloorDataset(
        root=ROOT / "datasets",
        split=args.split,
        image_size=(args.height, args.width),
    )

    indices = list(range(len(dataset)))

    if args.selection == "random":
        rng = random.Random(args.seed)
        rng.shuffle(indices)

    if args.scan_count > 0:
        indices = indices[:args.scan_count]

    if not indices:
        raise RuntimeError(
            "No dataset samples selected."
        )

    # -------------------------
    # 2. Load Checkpoint
    # -------------------------
    checkpoint_path = resolve_path(
        args.checkpoint
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    model, checkpoint = load_model(
        checkpoint_path,
        device,
    )

    epoch = (
        checkpoint.get("epoch", "unknown")
        if isinstance(checkpoint, dict)
        else "unknown"
    )

    print("\n==============================")
    print("ADE20K Floor Visualization")
    print("==============================")
    print(f"Device      : {device}")
    print(f"Checkpoint  : {checkpoint_path}")
    print(f"Epoch       : {epoch}")
    print(f"Selected img: {len(indices)}")
    print(f"Save count  : {args.save_count}")
    print(f"Rank mode   : {args.rank}")
    print(f"Opacity     : {args.alpha}")
    print(f"Output      : {output_dir}")
    print("==============================\n")

    # -------------------------
    # 3. Evaluate Samples
    # -------------------------
    results = []

    with torch.inference_mode():
        for idx in tqdm(
            indices,
            desc="Evaluating predictions",
        ):
            image, gt_tensor = dataset[idx]

            pred = predict_mask(
                model,
                image,
                device,
            )

            gt = (
                gt_tensor.cpu()
                .numpy()
                .astype(np.uint8)
            )

            metrics = calculate_metrics(
                gt,
                pred,
            )

            results.append({
                "index": idx,
                "image_name": dataset.samples[idx][0].name,
                **metrics,
            })

    # -------------------------
    # 4. Rank Results
    # -------------------------
    if args.rank == "worst_iou":
        results.sort(
            key=lambda x: (
                x["floor_iou"],
                -x["fp"],
            )
        )

    elif args.rank == "best_iou":
        results.sort(
            key=lambda x: x["floor_iou"],
            reverse=True,
        )

    elif args.rank == "most_fp":
        results.sort(
            key=lambda x: x["fp"],
            reverse=True,
        )

    elif args.rank == "highest_fpr":
        results.sort(
            key=lambda x: x["false_positive_rate"],
            reverse=True,
        )

    # -------------------------
    # 5. Save CSV
    # -------------------------
    csv_path = (
        output_dir / "sample_metrics.csv"
    )

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(results[0].keys()),
        )

        writer.writeheader()
        writer.writerows(results)

    print(f"\nSaved CSV: {csv_path}")

    # -------------------------
    # 6. Save PNG Visualizations
    # -------------------------
    save_count = min(
        args.save_count,
        len(results),
    )

    print(
        f"\nSaving {save_count} visualization images..."
    )

    with torch.inference_mode():
        for rank, record in enumerate(
            tqdm(
                results[:save_count],
                desc="Saving visualizations",
            ),
            start=1,
        ):
            idx = record["index"]

            image, gt_tensor = dataset[idx]

            pred = predict_mask(
                model,
                image,
                device,
            )

            gt = (
                gt_tensor.cpu()
                .numpy()
                .astype(np.uint8)
            )

            rgb = denormalize(image)

            image_name = Path(
                record["image_name"]
            ).stem

            save_path = output_dir / (
                f"{rank:03d}_{image_name}.png"
            )

            save_visualization(
                rgb=rgb,
                gt=gt,
                pred=pred,
                metrics=record,
                save_path=save_path,
                alpha=args.alpha,
            )

    # -------------------------
    # 7. Summary
    # -------------------------
    mean_iou = np.mean([
        r["floor_iou"] for r in results
    ])

    mean_precision = np.mean([
        r["precision"] for r in results
    ])

    mean_recall = np.mean([
        r["recall"] for r in results
    ])

    print("\n==============================")
    print("Visualization Completed")
    print("==============================")
    print(f"Evaluated samples : {len(results)}")
    print(f"Saved images      : {save_count}")
    print(f"Mean Floor IoU    : {mean_iou:.4f}")
    print(f"Mean Precision    : {mean_precision:.4f}")
    print(f"Mean Recall       : {mean_recall:.4f}")
    print(f"Output directory  : {output_dir.resolve()}")
    print("==============================\n")


if __name__ == "__main__":
    main()
