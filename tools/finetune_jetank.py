
"""
Fine-tune LR-ASPP + MobileNetV3 using Roboflow JETANK dataset.

Dataset:
datasets/JETANK/roboflow_export/
    train/
        example.jpg
        example_mask.png
    valid/
        example.jpg
        example_mask.png
    test/
        ...

Run from repository root:
python -m tools.finetune_jetank --device cuda
"""

import argparse
import csv
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader

from models.lraspp import build_lraspp


MEAN = np.array(
    [0.485, 0.456, 0.406], dtype=np.float32
)

STD = np.array(
    [0.229, 0.224, 0.225], dtype=np.float32
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


# ============================================================
# 1. Image / Mask pair collection
# ============================================================

def collect_pairs(split_dir):
    split_dir = Path(split_dir)

    if not split_dir.is_dir():
        raise FileNotFoundError(
            "Dataset directory not found: {}".format(split_dir)
        )

    pairs = []
    missing = []

    for image_path in sorted(split_dir.rglob("*")):
        if not image_path.is_file():
            continue

        if image_path.suffix.lower() not in IMAGE_EXTS:
            continue

        # Do not treat annotation masks as RGB images.
        if image_path.stem.lower().endswith("_mask"):
            continue

        mask_path = image_path.with_name(
            image_path.stem + "_mask.png"
        )

        if mask_path.is_file():
            pairs.append((image_path, mask_path))
        else:
            missing.append(image_path)

    print(
        "[DATA] {}: matched={}, unmatched_images={}".format(
            split_dir.name, len(pairs), len(missing)
        ),
        flush=True
    )

    for p in missing[:5]:
        print("  [UNMATCHED]", p)

    if missing:
        raise ValueError(
            "{} images have no matching masks in {}".format(
                len(missing), split_dir
            )
        )

    return pairs


# ============================================================
# 2. Mask conversion
# ============================================================

def read_mask(path, background_value, floor_value,
              ignore_value):
    # PIL preserves indexed PNG pixel values.
    with Image.open(path) as im:
        mask = np.asarray(im).copy()

    if mask.ndim != 2:
        raise ValueError(
            "Expected a single-channel indexed/grayscale mask: "
            "{} shape={}".format(path, mask.shape)
        )

    present = set(
        int(v) for v in np.unique(mask).tolist()
    )

    allowed = {background_value, floor_value}

    if ignore_value is not None:
        allowed.add(ignore_value)

    unknown = present - allowed

    if unknown:
        raise ValueError(
            "Unexpected mask values {} in {}. "
            "Allowed values: {}. Check Roboflow class IDs.".format(
                sorted(unknown), path, sorted(allowed)
            )
        )

    # Training labels:
    # 0 = background, 1 = floor, 255 = ignore
    converted = np.full(
        mask.shape, 255, dtype=np.uint8
    )

    converted[mask == background_value] = 0
    converted[mask == floor_value] = 1

    return converted


def inspect_masks(pairs, args, split_name):
    """Validate all masks before training."""
    counts = np.zeros(3, dtype=np.int64)

    for _, mask_path in pairs:
        mask = read_mask(
            mask_path,
            args.background_value,
            args.floor_value,
            args.ignore_value
        )

        counts[0] += np.count_nonzero(mask == 0)
        counts[1] += np.count_nonzero(mask == 1)
        counts[2] += np.count_nonzero(mask == 255)

    total = max(int(counts.sum()), 1)

    print(
        "[MASK] {} background={:.2f}% "
        "floor={:.2f}% ignore={:.2f}%".format(
            split_name,
            100.0 * counts[0] / total,
            100.0 * counts[1] / total,
            100.0 * counts[2] / total
        ),
        flush=True
    )

    if counts[1] == 0:
        raise ValueError(
            "No floor pixels found in {}. "
            "Check --floor-value.".format(split_name)
        )

    if counts[0] == 0:
        raise ValueError(
            "No background pixels found in {}. "
            "Check --background-value.".format(split_name)
        )


# ============================================================
# 3. Dataset
# ============================================================

class FloorDataset(Dataset):

    def __init__(
        self,
        pairs,
        width=320,
        height=240,
        augment=False,
        background_value=0,
        floor_value=1,
        ignore_value=255
    ):
        self.pairs = pairs
        self.width = width
        self.height = height
        self.augment = augment

        self.background_value = background_value
        self.floor_value = floor_value
        self.ignore_value = ignore_value

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        img_path, mask_path = self.pairs[index]

        bgr = cv2.imread(
            str(img_path), cv2.IMREAD_COLOR
        )

        if bgr is None:
            raise RuntimeError(
                "Cannot read image: {}".format(img_path)
            )

        mask = read_mask(
            mask_path,
            self.background_value,
            self.floor_value,
            self.ignore_value
        )

        # Resize to deployment resolution.
        bgr = cv2.resize(
            bgr,
            (self.width, self.height),
            interpolation=cv2.INTER_LINEAR
        )

        mask = cv2.resize(
            mask,
            (self.width, self.height),
            interpolation=cv2.INTER_NEAREST
        )

        rgb = cv2.cvtColor(
            bgr, cv2.COLOR_BGR2RGB
        ).astype(np.float32) / 255.0

        if self.augment:

            # Horizontal flip
            if random.random() < 0.5:
                rgb = np.ascontiguousarray(
                    rgb[:, ::-1, :]
                )
                mask = np.ascontiguousarray(
                    mask[:, ::-1]
                )

            # Brightness and contrast
            if random.random() < 0.7:
                contrast = random.uniform(0.8, 1.2)
                brightness = random.uniform(-0.06, 0.06)

                rgb = np.clip(
                    rgb * contrast + brightness,
                    0.0, 1.0
                )

        # ImageNet normalization
        x = (rgb - MEAN) / STD

        x = np.ascontiguousarray(
            x.transpose(2, 0, 1),
            dtype=np.float32
        )

        y = np.ascontiguousarray(
            mask,
            dtype=np.int64
        )

        return (
            torch.from_numpy(x),
            torch.from_numpy(y)
        )


# ============================================================
# 4. Metrics
# ============================================================

def metrics_from_counts(tp, fp, fn, tn):

    def safe_div(a, b):
        return float(a / b) if b > 0 else 0.0

    return {
        "floor_iou": safe_div(tp, tp + fp + fn),
        "floor_precision": safe_div(tp, tp + fp),
        "floor_recall": safe_div(tp, tp + fn),
        "false_free_rate": safe_div(fp, fp + tn)
    }


def evaluate(model, loader, device, criterion):

    model.eval()

    loss_sum = 0.0
    loss_steps = 0

    tp = fp = fn = tn = 0

    with torch.no_grad():

        for images, masks in loader:

            images = images.to(device)
            masks = masks.to(device)

            logits = model(images)["out"]

            valid = masks != 255

            if bool(valid.any().item()):
                loss = criterion(logits, masks)

                if torch.isfinite(loss):
                    loss_sum += loss.item()
                    loss_steps += 1

            preds = logits.argmax(dim=1)

            gt_floor = masks == 1
            pred_floor = preds == 1

            tp += int((
                valid & gt_floor & pred_floor
            ).sum().item())

            fp += int((
                valid & ~gt_floor & pred_floor
            ).sum().item())

            fn += int((
                valid & gt_floor & ~pred_floor
            ).sum().item())

            tn += int((
                valid & ~gt_floor & ~pred_floor
            ).sum().item())

    metrics = metrics_from_counts(tp, fp, fn, tn)

    avg_loss = loss_sum / max(loss_steps, 1)

    return avg_loss, metrics


# ============================================================
# 5. Checkpoint
# ============================================================

def load_checkpoint(path):

    if not path.is_file():
        raise FileNotFoundError(
            "Checkpoint not found: {}".format(path)
        )

    try:
        obj = torch.load(
            str(path),
            map_location="cpu",
            weights_only=True
        )
    except TypeError:
        obj = torch.load(
            str(path),
            map_location="cpu"
        )

    if not isinstance(obj, dict):
        raise ValueError("Invalid checkpoint format")

    state = obj.get(
        "model",
        obj.get("state_dict", obj)
    )

    if all(k.startswith("module.") for k in state):
        state = {
            k[len("module."):]: v
            for k, v in state.items()
        }

    return state


def save_checkpoint(path, model, epoch, metrics, args):

    torch.save(
        {
            "model": model.state_dict(),
            "epoch": epoch,
            "metrics": metrics,
            "image_size": [
                args.height, args.width
            ]
        },
        str(path)
    )


# ============================================================
# 6. Training
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    # Roboflow dataset
    parser.add_argument(
        "--dataset",
        default="datasets/JETANK/roboflow_export"
    )

    parser.add_argument(
        "--checkpoint",
        default="outputs/lraspp_mobilenetv3_baseline/best.pth"
    )

    parser.add_argument(
        "--output",
        default="outputs/lraspp_jetank_finetuned"
    )

    # Training settings
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument(
        "--weight_decay", type=float, default=1e-4
    )

    parser.add_argument("--height", type=int, default=240)
    parser.add_argument("--width", type=int, default=320)

    parser.add_argument(
        "--patience", type=int, default=7
    )

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num_workers", type=int, default=0)

    # Roboflow mask encoding
    parser.add_argument(
        "--background-value",
        type=int,
        default=0
    )

    parser.add_argument(
        "--floor-value",
        type=int,
        default=1
    )

    parser.add_argument(
        "--ignore-value",
        type=int,
        default=255,
        help="Set -1 if the dataset has no ignore class"
    )

    args = parser.parse_args()

    if args.batch_size < 1 or args.epochs < 1:
        raise ValueError("Invalid training settings")

    if args.width < 1 or args.height < 1:
        raise ValueError("Invalid image size")

    ignore_value = (
        None if args.ignore_value == -1
        else args.ignore_value
    )

    values = [
        args.background_value,
        args.floor_value
    ]

    if ignore_value is not None:
        values.append(ignore_value)

    if len(set(values)) != len(values):
        raise ValueError(
            "Background, floor and ignore values must differ"
        )

    args.ignore_value = ignore_value

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if args.device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")

    device = torch.device(args.device)

    dataset_root = Path(args.dataset)

    train_pairs = collect_pairs(
        dataset_root / "train"
    )

    val_pairs = collect_pairs(
        dataset_root / "valid"
    )

    if not train_pairs:
        raise ValueError(
            "No training image-mask pairs found"
        )

    if not val_pairs:
        raise ValueError(
            "No validation image-mask pairs found"
        )

    print("\n========== DATASET ==========")
    print("Train:", len(train_pairs))
    print("Valid:", len(val_pairs))
    print("Device:", device)
    print("Resolution: {}x{}".format(
        args.width, args.height
    ))

    # Verify the encoding before creating the model.
    inspect_masks(train_pairs, args, "train")
    inspect_masks(val_pairs, args, "valid")

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save the original Roboflow split manifest.
    with (out_dir / "split_manifest.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "split", "image", "mask"
        ])

        for split_name, subset in [
            ("train", train_pairs),
            ("valid", val_pairs)
        ]:
            for img, mask in subset:
                writer.writerow([
                    split_name, str(img), str(mask)
                ])

    train_dataset = FloorDataset(
        train_pairs,
        width=args.width,
        height=args.height,
        augment=True,
        background_value=args.background_value,
        floor_value=args.floor_value,
        ignore_value=args.ignore_value
    )

    val_dataset = FloorDataset(
        val_pairs,
        width=args.width,
        height=args.height,
        augment=False,
        background_value=args.background_value,
        floor_value=args.floor_value,
        ignore_value=args.ignore_value
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda")
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda")
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = build_lraspp(
        num_classes=2,
        pretrained_backbone=False
    )

    state = load_checkpoint(
        Path(args.checkpoint)
    )

    model.load_state_dict(
        state,
        strict=True
    )

    model = model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    criterion = torch.nn.CrossEntropyLoss(
        ignore_index=255
    )

    print("\n========== TRAINING ==========")
    print("Checkpoint:", args.checkpoint)

    best_iou = -1.0
    stale_epochs = 0
    history = []

    for epoch in range(1, args.epochs + 1):

        model.train()

        running_loss = 0.0
        train_steps = 0

        for images, masks in train_loader:

            images = images.to(
                device, non_blocking=True
            )

            masks = masks.to(
                device, non_blocking=True
            )

            # Prevent an all-ignore batch.
            if not bool((masks != 255).any().item()):
                continue

            optimizer.zero_grad(set_to_none=True)

            logits = model(images)["out"]

            loss = criterion(logits, masks)

            if not torch.isfinite(loss):
                raise RuntimeError(
                    "Non-finite loss at epoch {}".format(epoch)
                )

            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            train_steps += 1

        train_loss = (
            running_loss / max(train_steps, 1)
        )

        val_loss, metrics = evaluate(
            model, val_loader, device, criterion
        )

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            **metrics
        }

        history.append(record)

        print(
            "Epoch {:02d}/{:02d} | "
            "TrainLoss {:.4f} | "
            "ValLoss {:.4f} | "
            "IoU {:.4f} | "
            "Precision {:.4f} | "
            "Recall {:.4f} | "
            "FalseFree {:.4f}".format(
                epoch,
                args.epochs,
                train_loss,
                val_loss,
                metrics["floor_iou"],
                metrics["floor_precision"],
                metrics["floor_recall"],
                metrics["false_free_rate"]
            ),
            flush=True
        )

        # Latest checkpoint
        save_checkpoint(
            out_dir / "last.pth",
            model,
            epoch,
            metrics,
            args
        )

        # Best checkpoint
        if metrics["floor_iou"] > best_iou + 1e-5:

            best_iou = metrics["floor_iou"]
            stale_epochs = 0

            save_checkpoint(
                out_dir / "best.pth",
                model,
                epoch,
                metrics,
                args
            )

            print(
                "  [BEST] IoU {:.4f}".format(best_iou),
                flush=True
            )

        else:
            stale_epochs += 1

        # Save training history
        with (out_dir / "history.csv").open(
            "w", newline="", encoding="utf-8"
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=list(history[0].keys())
            )

            writer.writeheader()
            writer.writerows(history)

        if stale_epochs >= args.patience:
            print(
                "[EARLY STOPPING] No improvement for "
                "{} epochs".format(args.patience)
            )
            break

    print("\n========== FINISHED ==========")
    print("Best Floor IoU: {:.4f}".format(best_iou))
    print("Best checkpoint:", out_dir / "best.pth")
    print("Last checkpoint:", out_dir / "last.pth")
    print("History:", out_dir / "history.csv")


if __name__ == "__main__":
    main()
