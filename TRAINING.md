# PC training setup

## 1. 설치 — Windows + RTX 5060 Ti

권장 환경은 **Python 3.11**과 RTX 5060 Ti(`sm_120`)를 지원하는 **CUDA 12.8 PyTorch 빌드**입니다. NVIDIA 드라이버가 호환되는지 확인하세요.

### 1.1 Conda 환경 생성

```powershell
conda create -n agv_safenav python=3.11 -y
conda activate agv_safenav
```

### 1.2 PyTorch 설치

```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

### 1.3 프로젝트 의존성 설치

```powershell
python -m pip install -r requirements.txt
```

데이터 전처리만 수행한다면 `numpy`, `Pillow`, `tqdm`만으로 시작할 수 있습니다. 학습 단계에서는 `torch`, `torchvision` 등이 필요합니다.

### 1.4 GPU 확인

```powershell
python -c "import torch; print('Torch:',torch.__version__); print('CUDA:',torch.version.cuda); print('Available:',torch.cuda.is_available()); print('GPU:',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'); print('Capability:',torch.cuda.get_device_capability(0) if torch.cuda.is_available() else 'N/A')"
python -c "import torch; x=torch.randn(256,256,device='cuda'); print((x@x).mean().item())"
```

CUDA 인식뿐 아니라 실제 GPU 연산이 성공하는지 확인합니다.

### requirements.txt 예시

> `torch`, `torchvision`은 위 CUDA 전용 명령으로 별도 설치합니다.

```text
numpy>=1.26.4,<2.0
Pillow>=10.0.0
opencv-python>=4.8.0
tqdm>=4.66.0
torchmetrics>=1.4.0
timm>=1.0.0
albumentations>=1.4.0,<2.0
PyYAML>=6.0
matplotlib>=3.8.0
pandas>=2.0.0
scikit-learn>=1.4.0
tensorboard>=2.16.0
```

## 2. 데이터셋 — ADE20K

사용 데이터: **ADEChallengeData2016**, ADE20K Scene Parsing Benchmark.

- Training: **20,210**장
- Validation: **2,000**장
- 원본 Semantic Annotation: **150개 클래스**
- 공식 페이지: https://sceneparsing.csail.mit.edu/
- 다운로드: http://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip

다운로드 후 `datasets/ADEChallengeData2016/` 아래에 원본을 압축 해제합니다. 파일이 `ADEChallengeData2016/ADEChallengeData2016/`로 이중 중첩되지 않았는지 확인하세요.

### 2.1 Binary Floor 라벨 규칙

`ADEChallengeData2016` 원본 Annotation PNG 기준:

| 원본 Pixel ID | 변환된 Binary Mask | 뜻 |
|---|---:|---|
| `0` | `255` | Ignore / Unlabeled |
| `4` | `1` | Floor |
| 나머지 | `0` | Non-floor |

**주의:** 0-based 150-class 학습 라벨에서는 Floor가 `3`일 수 있습니다. **이 README와 전처리 코드는 원본 ADEChallengeData2016 PNG 클래스 ID(`4`)를 전제로 합니다.** 변환 전 실제 PNG 값을 확인해야 합니다. PNG가 인덱스 방식일 때 RGB 변환으로 클래스 ID를 훼손하지 마세요.

### 2.2 전처리

저장소 루트에서 실행합니다.

```powershell
python -m data_preprocess.prepare_ade20k
```

변환된 Mask는 `datasets/floor_binary/masks/{training,validation}/`에 저장되며 원본 RGB는 복사하지 않습니다.

### 2.3 데이터 검증

```powershell
python -m data_preprocess.verify_dataset
```

검증할 항목:

- 원본 이미지마다 대응하는 Mask 존재
- RGB와 Mask의 해상도 일치
- Mask 픽셀 값이 `{0, 1, 255}`에 포함
- Training/Validation 각각의 샘플 수 및 Floor 포함 이미지 수
