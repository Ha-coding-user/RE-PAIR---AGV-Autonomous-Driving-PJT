
from pathlib import Path
import shutil

ROOT = Path("datasets/JETANK")

SOURCE = ROOT / "roboflow_export"
DEST = ROOT / "prepared"

SPLITS = ["train", "valid", "test"]

for split in SPLITS:
    source_dir = SOURCE / split

    if not source_dir.exists():
        continue

    images_dir = DEST / split / "images"
    masks_dir = DEST / split / "masks"

    images_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)

    image_count = 0
    mask_count = 0

    for file in source_dir.rglob("*"):
        if not file.is_file():
            continue

        name = file.stem.lower()
        ext = file.suffix.lower()

        if ext in [".jpg", ".jpeg"]:
            shutil.copy2(
                file,
                images_dir / file.name
            )
            image_count += 1

        elif ext == ".png":
            if (
                "_mask" in name
                or "mask" in name
            ):
                shutil.copy2(
                    file,
                    masks_dir / file.name
                )
                mask_count += 1

    print(
        "{}: images={}, masks={}".format(
            split, image_count, mask_count
        )
    )
