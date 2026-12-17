
import os
from pathlib import Path

from roboflow import Roboflow


def main():
    # 프로젝트 루트
    project_root = Path(__file__).resolve().parents[1]

    # 데이터셋 저장 위치
    output_dir = (
        project_root
        / "datasets"
        / "JETANK"
        / "roboflow_export"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    # API Key 환경변수
    api_key = "yskiYPhB5q4mc9qhbyGw"
    if not api_key:
        raise RuntimeError(
            "ROBOFLOW_API_KEY 환경변수를 설정하세요."
        )

    # Roboflow 연결
    rf = Roboflow(api_key=api_key)

    project = rf.workspace(
        "s-workspace-a8hom"
    ).project(
        "segmentation-mwk4t"
    )

    # Version 1
    version = project.version(1)

    # Semantic Segmentation PNG Mask 다운로드
    dataset = version.download(
        "png-mask-semantic",
        location=str(output_dir),
    )

    print("\n[DOWNLOAD COMPLETE]")
    print("Dataset location:", dataset.location)

    print("\n[FILES]")
    for path in sorted(Path(dataset.location).rglob("*")):
        if path.is_file():
            print(path.relative_to(dataset.location))


if __name__ == "__main__":
    main()
