
from pathlib import Path

ROOT = Path("datasets/JETANK/roboflow_export")

for split in ["train", "valid", "test"]:
    folder = ROOT / split

    if not folder.exists():
        continue

    masks = sorted(folder.glob("*_mask.png"))
    images = list(folder.glob("*.jpg"))

    matched = []
    missing = []

    for mask in masks:
        image_name = mask.name.replace("_mask.png", ".jpg")
        image_path = folder / image_name

        if image_path.exists():
            matched.append((image_path, mask))
        else:
            missing.append(mask.name)

    print("\n[{}]".format(split))
    print("Images:", len(images))
    print("Masks:", len(masks))
    print("Matched pairs:", len(matched))
    print("Missing:", len(missing))

    for name in missing[:5]:
        print("  Missing image:", name)

    if matched:
        print("Example image:", matched[0][0].name)
        print("Example mask:", matched[0][1].name)
