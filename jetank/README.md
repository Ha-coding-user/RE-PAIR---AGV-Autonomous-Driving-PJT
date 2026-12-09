# JETANK SafeNav — 실시간 Floor Segmentation (1단계)

이 폴더는 **Jetson Nano 4GB / JetPack 4.5 / Python 3.6.9 / TensorRT 7.1.3 / jetbot_jupyter 컨테이너**에서 사용하는 프로젝트 작업 폴더입니다. 현재는 **CSI → LR-ASPP TensorRT → mask + overlay → 브라우저 미리보기**까지만 구현합니다. 아직 Depth / Costmap / A* / 모터 제어는 포함되지 않습니다.

## 폴더

```text
JETANK_SafeNav/
├── app.py                         # 한 번에 실행하는 진입점
├── camera/
│   ├── __init__.py
│   └── jetbot_source.py           # CSI 카메라 어댑터
├── perception/
│   ├── __init__.py
│   └── trt_floor.py               # TensorRT 7 + PyCUDA, 버퍼 재사용
├── visualization/
│   ├── __init__.py
│   ├── render.py                  # RGB / binary mask / overlay
│   └── mjpeg_server.py            # 실시간 브라우저 미리보기
├── models/
│   └── lraspp_floor_fp16.engine   # 사용자가 빌드한 엔진 배치
├── outputs/                       # 저장된 프레임
└── README.md
```

## JETANK 호스트에서 설치 및 배치

노트북에서 ZIP을 JETANK 홈 폴더로 `scp`하고, 호스트에서 `unzip`합니다.

```bash
mkdir -p ~/agv_projects
unzip ~/JETANK_SafeNav.zip -d ~/agv_projects
sudo docker cp ~/agv_projects/JETANK_SafeNav jetbot_jupyter:/workspace/
```

기존 엔진은 이미 `/workspace/lraspp_floor_fp16.engine`에 있으므로, 컨테이너 내부에서 복사합니다.

```bash
sudo docker exec jetbot_jupyter mkdir -p /workspace/JETANK_SafeNav/models
sudo docker exec jetbot_jupyter cp /workspace/lraspp_floor_fp16.engine /workspace/JETANK_SafeNav/models/
```

컨테이너 속 `/workspace/JETANK_SafeNav`의 코드가 호스트에 자동으로 동기화되는지는 Docker 마운트 구성에 따라 다릅니다. `docker cp`로 복사한 것은 컨테이너 파일시스템에만 존재할 수 있으므로 **원본 코드와 결과 파일은 반드시 호스트/노트북에도 백업**하세요.

## 실행

```bash
sudo docker exec -it jetbot_jupyter bash
cd /workspace/JETANK_SafeNav
python3 app.py --engine models/lraspp_floor_fp16.engine --max-frames 0 --save-every 120 --preview-fps 5
```

`--max-frames 0`은 `Ctrl+C`까지 실행. `--save-every 0`이면 저장하지 않습니다. 기본적으로 카메라 배열이 BGR이라고 가정합니다. 실제 결과 색상이 뒤바뀌면 `--camera-color rgb`로 재실행하세요. **동시에 카메라를 여는 다른 JetBot 프로그램이 없어야 합니다.**

## 브라우저에서 실시간 확인

`app.py`는 컨테이너의 `0.0.0.0:8088`에서 MJPEG 페이지를 제공합니다. Docker 컨테이너의 네트워크 모드에 따라 JETANK 호스트의 `192.168.0.2:8088`로 바로 접근할 수 **없을 수 있습니다**.

노트북에서 안정적으로 접속하려면 **SSH 터널**을 권장합니다. JETANK 호스트에서 컨테이너 IP를 알아냅니다.

```bash
sudo docker inspect -f '{{.HostConfig.NetworkMode}}' jetbot_jupyter
sudo docker inspect -f '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' jetbot_jupyter
```

- NetworkMode가 `host`라면 Windows PowerShell에서 `ssh -N -L 8088:127.0.0.1:8088 jetbot@192.168.0.2` 실행.
- NetworkMode가 `bridge`라면 `172.x.x.x` 형태의 컨테이너 IP가 보통 확인됩니다. 예를 들어 `172.17.0.2`라면 Windows에서 `ssh -N -L 8088:172.17.0.2:8088 jetbot@192.168.0.2` 실행. **IP는 실제 출력으로 교체**하세요.

터널을 실행한 Windows 터미널을 열어 둔 채 브라우저에서 <http://127.0.0.1:8088> 접속합니다. 페이지에서 RGB / Floor Mask / Overlay를 실시간으로 보고 `Download latest frame`으로 최신 패널을 JPG로 저장할 수 있습니다. 카메라 스트리밍 실행 중에만 페이지가 열립니다.

## 저장된 결과를 호스트 및 노트북으로 복사

JETANK **호스트 터미널**에서:

```bash
sudo docker cp jetbot_jupyter:/workspace/JETANK_SafeNav/outputs ~/jetank_floor_outputs
```

Windows PowerShell에서:

```powershell
scp -r jetbot@192.168.0.2:~/jetank_floor_outputs .
```

## 메모리/성능 모니터링

JETANK 별도 터미널:

```bash
tegrastats --interval 1000
sudo docker stats --no-stream jetbot_jupyter
```

- TensorRT 엔진과 DMA 버퍼는 시작 시 한 번만 적재/할당합니다.
- 카메라는 최신 `camera.value`만 읽습니다. 단, JetBot Camera 내부 버퍼의 정책은 별도로 확인해야 합니다.
- 브라우저 MJPEG 인코딩은 기본 5FPS로 제한하여 CPU 부하를 줄입니다.
- `loop_fps`는 처리 반복 횟수로, **새 카메라 프레임의 실제 FPS를 뜻하지 않습니다**.
- `process_ms`는 RGB 정규화부터 출력 마스크 생성까지이며, HTTP JPEG 인코딩·카메라 수신 지연은 제외합니다.
- 이미지 저장은 SD 카드 수명을 위해 제한된 빈도로 수행합니다.

## 주의

- 이 단계는 모터를 **제어하지 않습니다**.
- Floor mask의 `1`은 이동 가능이 확정된 공간이 아닙니다.
- 향후 `depth/`, `mapping/`, `planning/`, `control/`을 추가하되, 제어 명령의 watchdog/센서 만료/긴급 정지 검증 전에는 자동 주행을 시작하지 마세요.
