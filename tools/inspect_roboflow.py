
from pathlib import Path
from collections import Counter

import numpy as np
from PIL import Image


# 프로젝트 루트 기준
ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = (
    ROOT / "datasets" / "JETANK" / "roboflow_export"
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def inspect_directory(root):
    print("\n" + "=" * 70)
    print("[1] DATASET DIRECTORY")
    print("=" * 70)

    print("Path:", root.resolve())
    print("Exists:", root.exists())

    if not root.exists():
        return False

    for directory in sorted(
        p for p in root.rglob("*") if p.is_dir()
    ):
        relative = directory.relative_to(root)
        count = sum(
            1 for p in directory.iterdir() if p.is_file()
        )
        print("[DIR]", relative, "files:", count)

    return True


def inspect_files(root):
    print("\n" + "=" * 70)
    print("[2] FILE EXTENSIONS")
    print("=" * 70)

    files = [
        p for p in root.rglob("*") if p.is_file()
    ]

    extensions = Counter(
        p.suffix.lower() or "<no extension>"
        for p in files
    )

    for ext, count in extensions.most_common():
        print("{}: {}".format(ext, count))

    print("\n[3] SAMPLE FILENAMES")
    for path in files[:40]:
        print(path.relative_to(root))

    return files


def inspect_pngs(files):
    print("\n" + "=" * 70)
    print("[4] PNG INSPECTION")
    print("=" * 70)

    pngs = [
        p for p in files if p.suffix.lower() == ".png"
    ]

    print("Total PNG:", len(pngs))

    for path in pngs[:15]:
        try:
            with Image.open(path) as im:
                arr = np.asarray(im)

                print("\nFile:", path.name)
                print("Mode:", im.mode)
                print("Shape:", arr.shape)
                print("Dtype:", arr.dtype)

                if arr.ndim == 2:
                    values, counts = np.unique(
                        arr, return_counts=True
                    )
                    print(
                        "Unique pixels:",
                        list(zip(
                            values.tolist()[:20],
                            counts.tolist()[:20]
                        ))
                    )
                else:
                    pixels = arr.reshape(-1, arr.shape[-1])
                    colors, counts = np.unique(
                        pixels, axis=0, return_counts=True
                    )

                    print("Unique colors:", len(colors))
                    print(
                        "Sample colors:",
                        colors[:10].tolist()
                    )

        except Exception as exc:
            print("Failed:", path, exc)


def find_mask_candidates(files):
    print("\n" + "=" * 70)
    print("[5] MASK CANDIDATES")
    print("=" * 70)

    keywords = [
        "mask",
        "label",
        "annotation",
        "segmentation",
        "_seg",
    ]

    candidates = [
        p for p in files
        if any(
            word in str(p).lower()
            for word in keywords
        )
    ]

    print("Candidate files:", len(candidates))

    for path in candidates[:40]:
        print(path.relative_to(DATASET_DIR))


def main():
    if not inspect_directory(DATASET_DIR):
        print("Dataset directory not found.")
        return

    files = inspect_files(DATASET_DIR)
    inspect_pngs(files)
    find_mask_candidates(files)

    print("\nInspection completed.")


if __name__ == "__main__":
    main()
