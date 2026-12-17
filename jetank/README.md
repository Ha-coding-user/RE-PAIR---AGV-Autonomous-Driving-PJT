# JETANK 카메라 기반 실내 자율주행

Jetson Nano의 CSI 영상에서 바닥을 분할하고 매 프레임 전방 경로와 좌우 궤도 명령을 계산한다.
통제된 평탄한 실내에서 저속으로 움직이는 로컬 주행이 목표다. 전역 위치 추정, 목적지 도착, LiDAR, ROS 2는 이 실행 경로에 포함되지 않는다.

**현재 인계 상태** — 통합 코드와 PC 테스트를 완료했다. 기존 보정으로는 출발할 수 없다.
보정 사각형이 전방 58.8~81.3cm, 폭 15cm에 한정되어 폭 20cm인 기체가 지나갈 수 없다.
기본 설정에서 전체 바닥 가정과 실제 저장 마스크 30장 모두 START_BLOCKED였다.
보정을 바꾸기 전에는 모터를 켜지 않는다.

## 남은 작업 순서

- [x] CSI → TensorRT → BEV → Costmap → A* → Pure Pursuit → 차동 구동을 메모리에서 연결
- [x] 독립 프로세스에 모터 제어와 명령 만료 처리 구현
- [x] PC에서 가상 입력 및 모의 장치 테스트 12개 통과
- [ ] 카메라 고정 후 넓은 표식 촬영, 보정 JSON 갱신, 독립 측정점 오차 5cm 이하 확인
- [ ] 기체 치수와 관측 사각지대를 확인하고 전체 바닥 검사에서 PATH_FOUND 확인
- [ ] Jetson에 엔진을 배치하고 모터 없이 실제 영상의 직진·좌회전·우회전·막힘 확인
- [ ] 궤도 간격, 양쪽 방향과 출력 대비 속도 실측 후 제어 설정 입력
- [ ] 기체를 띄워 카메라 단절, 추론 지연, 경로 소실, 종료 시 실제 정지 검증
- [ ] 폐쇄 코스에서 직진 → 곡선 → 정적 장애물 → 통과 불가 순으로 저속 시험
- [ ] FPS, 지연, 정지 시간과 거리, 주행 성공률, 충돌 횟수 및 시연 영상 기록

## 배포 및 진단

GitHub에서 클론한 저장소 루트의 [run.py](../run.py)를 사용한다.
PC에서는 `python run.py`로 가상 경로를 확인한다. Jetson Nano에서는 기존 JetPack 4.5,
TensorRT 7, PyCUDA, JetBot이 설치된 환경을 사용한다. 엔진은 Git에 포함되지 않는다.

Jetson에서 저장소를 직접 사용할 수 있으면 루트에 있는 상태에서 아래 명령을 실행한다.

```bash
python3 run.py --check
python3 run.py --live --seconds 30
```

기존 jetbot_jupyter 컨테이너를 사용한다면 호스트의 저장소 루트에서 다음과 같이 복사한다.
엔진을 먼저 jetank/models/에 배치하고, 기존 실측 설정은 덮어쓰기 전에 보관한다.

```bash
sudo docker exec jetbot_jupyter mkdir -p /workspace/AD
sudo docker cp run.py jetbot_jupyter:/workspace/AD/
sudo docker cp jetank jetbot_jupyter:/workspace/AD/
sudo docker exec -it jetbot_jupyter bash
cd /workspace/AD
python3 run.py --live --seconds 30
```

PC에서 저장된 320×240 단일 채널 0/1 PNG를 다시 검사하려면 jetank 폴더에서 실행한다.
이 검사는 추론을 건너뛴다. 카메라 장착과 화각이 달라진 자료는 새 보정의 실측 검증에 사용할 수 없다.

    python autonomous_app.py --masks ../datasets/JETANK/prepared/test/masks

| 증상 | 확인할 곳 |
|---|---|
| START_BLOCKED | 보정 사각형의 가까운 변, 출발 위치와 사각지대, 기체 치수 |
| GOAL_BLOCKED | 목표 주변 관측 폭과 전방 여유, 장애물 팽창 반경 |
| NO_PATH | 출발점과 목표 사이 통로의 연결 여부 |
| ARC_BLOCKED | 추종 거리와 회전 궤적의 여유 공간 |
| CAMERA_TIMEOUT / CAMERA_STALE | CSI 입력, 중복 프레임, 카메라 점유, 수신 지연 |
| STALE | 추론과 계획 소요 시간, 엔진 크기, Jetson 부하 |

목표는 10 FPS 이상, 종단 지연 100ms 이하, 입력 중단 후 250ms 이내 정지 명령이다.
PC 모의 테스트의 FPS와 추론 시간은 실기 성능 자료에서 제외한다.
실험마다 보정 파일, 설정, 환경, 시도 횟수, 성공 횟수, 충돌 횟수와 실패 원인을 남긴다.
## 1. 출발 전 지도 확인

jetank 폴더에서 실행한다.

    python3 test_autonomous.py -v
    python3 autonomous_app.py --check

두 번째 명령은 전체 영상이 바닥이라고 가정한다. 기존 보정은 START_BLOCKED로 종료된다.
관측 폭 15cm로는 폭 20cm 로봇이 통과할 수 없다. 보정 사각형 밖은 미관측으로 남는다.
현재 2cm 격자에서 팽창 반경은 11칸이다. 직선이라도 폭 약 48cm 이상과
목표보다 최소 22cm 더 먼 관측 범위를 확보한다. 회전에는 더 넓은 폭이 필요하다.

Jetson에서 다른 카메라 앱을 종료하고 고정된 카메라로 촬영한다.

    python3 camera/capture_calibration.py --output outputs/markers.jpg

PC로 사진을 옮긴 뒤 저장소 루트에서 아래 예시의 수치를 실제 측정값으로 바꿔 실행한다.
원점은 좌우 궤도 사이의 회전 중심이며 x는 전방, y는 왼쪽이다. 카메라에서 잰 거리와 구분한다.
가까운 왼쪽, 가까운 오른쪽, 먼 오른쪽, 먼 왼쪽 순으로 클릭하고 Enter를 누른다.

    python tools/calibrate_bev.py --image markers.jpg --near 0.16 --far 1.12 --half-width 0.40 --resolution 0.02 --forward-range 1.20 --lateral-range 0.80 --output jetank/configs/bev_calibration.json

네 점을 모두 볼 수 없다면 장착 각도와 표식 위치를 조절하고 다시 촬영한다.
보정에 쓰지 않은 점을 가까운 곳과 먼 곳, 좌우에서 선정한다. 헤더 없는 CSV의 각 행에
픽셀 u,v 및 실측 x,y를 쉼표로 구분해 기록하고 jetank에서 확인한다.

    python3 check_projection.py points.csv

최대 오차 목표는 5cm다. 카메라 위치가 바뀌면 재보정한다.
configs/planning.json의 로봇 크기와 목표를 확인한다. adaptive_goal을 true로 설정하면
목표가 막혔을 때 같은 전방 거리에서 가장 가까운 도달 가능 열을 찾는다.

verified_clear_front_m 및 verified_clear_half_width_m는 기본 0이다.
두 값을 활성화하면 매 프레임 로봇 뒤쪽 팽창 범위와 지정한 전방 거리까지,
지정한 좌우 반폭 안의 미관측 셀을 빈 공간으로 가정한다. 관측된 비바닥은 유지한다.
이 가정은 로봇과 함께 이동한다. 출발 때만 확인하면 이후 장애물이 사각지대에 들어갈 수 있다.
전체 주행 구간에서 해당 공간을 계속 비워 둘 수 있는 통제된 코스에서만 사용한다.
전방 값은 관측 시작 거리까지로 제한하고 lookahead_m보다 짧게 둔다.
사각지대를 보장할 수 없으면 모터를 켜지 않는다. --check에서 PATH_FOUND를 확인한다.

## 2. Jetson에서 모터 없이 실행

수정한 설정도 Jetson에 복사한다. 기존 JetBot 및 TensorRT 환경에서 실행한다.
엔진은 별도 파일이다. 경로가 다르면 --engine으로 지정한다.

    python3 autonomous_app.py --engine models/lraspp_floor_jetank_fp16.engine --seconds 30

기본은 DRY RUN이다. 카메라는 traitlets value 변경 이벤트를 사용한다.
상태와 v(m/s), w(rad/s), 평균 FPS, 추론과 계획 시간, 프레임 수신 이후 지연을 출력한다.
센서 노출부터 수신까지의 지연은 포함하지 않는다. 파일 저장이나 스트리밍은 하지 않는다.
planning_hz와 max_bev_age_sec는 기존 파일 기반 앱 전용이다.
직진과 양쪽 회전, 막힌 길에서 명령을 확인한다. ARC_BLOCKED는 추종 원호가 막힌 경우다.

## 3. 모터 검증과 짧은 시연

jetbot.Robot.instance(), set_motors(left, right), stop() 지원을 확인한다.
기체를 고정하고 궤도를 띄운 상태에서 기존 모터 진단 도구로 채널과 방향을 확인한다.
configs/control.json의 track_m은 좌우 궤도 중심 간격이다.
각 command_per_mps는 저속 구간의 부호 있는 전진 명령을 실측 속도(m/s)로 나눈 값이다.
선형 근사이므로 마찰과 배터리 상태에 따라 달라진다. 최대 출력과 실제 속도도 확인한다.
검증 후 hardware_verified를 true로 바꾼다. 실제 구동은 --drive를 명시한 경우에만 가능하다.

    python3 autonomous_app.py --drive --seconds 2

먼저 궤도를 띄우고 Ctrl+C, 영상 중단, 추론 정지 때 궤도가 멈추는지 확인한다.
독립 모터 프로세스는 프레임 수신 후 기본 200ms 내 갱신이 없으면 정지를 요청하고 종료한다.
오류 후에는 재실행해야 한다. 실제 정지 시간과 거리는 별도 측정한다.
OS 정지, 모터 프로세스 자체 중단, 드라이버 통신 정지에는 소프트웨어 정지를 보장할 수 없다.
물리적 전원 차단 수단을 준비하고 사람이 없는 평탄한 폐쇄 코스에서 짧게 시험한다.
바닥 분할은 장애물이나 낙차를 놓칠 수 있다. 전역 목적지 도착 기능은 없다.

---

## 부록 — 기존 app.py 인식 미리보기 전용 절차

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
