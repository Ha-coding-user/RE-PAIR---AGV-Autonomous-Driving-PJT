from pathlib import Path
from zipfile import ZipFile

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "datasets"

REPO_ID = "Gofinge/ADEChallengeData2016"
FILENAME = "ADEChallengeData2016.zip"

def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("Downloading ADE20K...")

    zip_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=FILENAME,
        repo_type="dataset",
        local_dir=str(DATA_DIR),
    )

    print(f"Downloaded: {zip_path}")
    print("Extracting dataset...")

    with ZipFile(zip_path, "r") as archive:
        archive.extractall(DATA_DIR / "ADEChallengeData2016")

    print("Extraction completed!")

    dataset_root = DATA_DIR / "ADEChallengeData2016"

    print("Dataset root:", dataset_root)
    print("Exists:", dataset_root.exists())

if __name__ == "__main__":
    main()