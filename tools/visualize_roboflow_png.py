
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = (
    ROOT / "datasets" / "JETANK" / "roboflow_export"
)

png_files = sorted(DATASET_DIR.rglob("*.png"))

if not png_files:
    raise FileNotFoundError("No PNG files found.")

for path in png_files[:6]:
    with Image.open(path) as image:
        arr = np.array(image)

    plt.figure(figsize=(8, 4))

    if arr.ndim == 2:
        plt.imshow(arr, cmap="gray", interpolation="nearest")
    else:
        plt.imshow(arr)

    plt.title(str(path.relative_to(DATASET_DIR)))
    plt.axis("off")
    plt.show()
