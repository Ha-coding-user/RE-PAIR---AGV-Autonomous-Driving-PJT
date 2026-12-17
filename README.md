# JETANK 카메라 기반 자율주행

카메라 한 대로 실내 바닥을 분할하고, 로봇이 이동하며 관측한 영역을 하나의 평면 지도에 누적한다. 출발 위치와 방향, 목적지를 입력하면 매 프레임 경로를 갱신한다. 위치 추정과 경로 생성은 모두 로봇에서 수행한다.

**현재 검증 범위** — PC에서 가상 주행과 지도 저장·복원, 도착 정지, 추적 실패 정지를 검사했다. 실제 JETANK 사진에서 ONNX 분할과 BEV 출력을 확인했다. 저장소의 기존 보정은 폭 15cm만 관측해 출발이 막히고 특징점도 부족하다. 실기에서는 [보정 및 모터 검증](jetank/README.md)을 먼저 완료해야 한다. 실제 주행 성공률과 프레임 속도는 미측정이다.

## 1. 저장소 루트에서 데모 실행

```bash
python -m pip install numpy opencv-python
python run.py
python jetank/test_autonomous.py -v
```

기본 데모는 모터를 사용하지 않는다. 직진, 좌회전, 우회전, 경로 차단을 검사한 뒤 가상 바닥 영상을 프레임마다 2cm씩 전진하도록 재생한다. 목적지 (0.70, 0)에 8cm 이내로 접근하면 ARRIVED를 출력한다. 입력 영상의 이동은 미리 정해져 있어 실제 모터 응답은 검증하지 않는다.

- `outputs/demo/bev.png`에서 좌측 상단 카메라와 바닥 마스크, 좌측 하단 현재 BEV, 우측 누적 지도를 확인한다.
- `outputs/demo/map.npz`는 가상 지도다. 실기용으로 사용하지 않는다.

## 2. 현재 모델로 카메라 영상 확인

PC에서는 `outputs/lraspp_floor_jetank_opset11.onnx`를 준비한다. 모델 파일은 Git에 포함되지 않는다. 보정 당시와 화각, 장착 위치, 해상도 320×240이 일치해야 한다. 입력 영상은 시간 순서가 유지되는 연속 프레임이어야 한다.

```bash
python run.py --video floor.mp4 --start 0 0 --yaw 0 --show --output outputs/replay
python run.py --video floor.mp4 --start 0 0 --end 0.70 0 --show --output outputs/route
```

다른 모델 경로는 `--onnx path/to/model.onnx`로 지정한다. 단일 JPG나 PNG도 입력할 수 있다. 사진 한 장으로는 이동을 확인할 수 없다. PC 재생에서는 모터가 동작하지 않는다. `--show`는 OpenCV 창을 열며 Esc로 닫는다. 화면이 없는 환경에서는 생략하고 종료 후 `bev.png`를 확인한다.

## 3. Jetson에서 지도 작성

JetBot, PyCUDA, TensorRT 환경과 `jetank/models/lraspp_floor_jetank_fp16.engine`이 필요하다. 엔진 경로는 `--engine`으로 변경할 수 있다. 카메라를 사용하는 다른 앱을 닫는다.

```bash
python3 run.py --check
python3 run.py --live --start 0 0 --yaw 0 --seconds 60 --show --output outputs/room
```

첫 명령의 PATH_FOUND는 전체 영상이 바닥일 때 경로가 가능한지 검사한 결과다. 두 번째 명령은 구동 출력을 보내지 않는다. 카메라 높이와 각도를 고정하고 기체를 수동으로 천천히 이동해 경로와 목적지 주변을 관측한다. 목적지 뒤쪽에도 기체 반경과 안전 여유만큼 관측 공간이 필요하다. 종료 후 `outputs/room/map.npz`와 `outputs/room/bev.png`가 생성된다.

| 입력 | 의미 |
|---|---|
| `--start X Y` | 현재 로봇 회전 중심의 지도 좌표(m). 새 지도는 이 지점을 중심으로 만든다. |
| `--yaw DEG` | 초기 방향(도). 0°는 지도 위쪽 +X, 90°는 왼쪽 +Y다. |
| `--end X Y` | 같은 지도 좌표계의 고정 목적지(m). 생략하면 지도만 작성한다. |
| `--map FILE` | 저장된 지도에 새 관측을 누적한다. 현재 위치와 방향을 직접 맞춰야 한다. |
| `--output DIR` | 실행 결과 폴더. 원본 지도가 있는 폴더와 구분한다. |

지도는 약 12×12m이며 기본 격자는 2cm다. 화면은 관측 범위에 맞춰 확대된다. 저장된 grid의 행·열은 각각 +X, +Y 방향으로 감소한다. 중앙 셀의 좌표는 center에 들어 있다. 녹색은 경로 후보, 주황색은 기체 여유 공간, 빨간색은 비바닥, 회색은 미관측이다. 파란 점은 출발점, 빨간 점은 목적지, 흰 화살표는 현재 자세, 하늘색 선은 예정 경로, 분홍색 선은 추정 이동 기록이다.

## 4. 출발점과 목적지로 주행

예시는 출발 (0, 0), 초기 방향 0°, 목적지 (1.5, 0.2)다. 실제 지도와 기체 위치에 맞게 변경한다. 첫 명령으로 모터 없이 경로와 속도를 확인한다. 두 번째 명령은 [실기 체크리스트](jetank/README.md)를 완료한 뒤 사용한다.

```bash
python3 run.py --live --map outputs/room/map.npz --start 0 0 --yaw 0 --end 1.5 0.2 --seconds 20 --show --output outputs/check
python3 run.py --drive --map outputs/room/map.npz --start 0 0 --yaw 0 --end 1.5 0.2 --seconds 40 --output outputs/trip
```

저장 지도 없이도 현재 관측 범위에서 경로가 연결된 가까운 목표를 지정할 수 있다. 미관측 목적지까지 자동 탐색하지 않는다. 경로가 끊기거나 위치를 잃으면 정지하며 자동 재출발하지 않는다. 시간 제한으로 종료될 수도 있으므로 목적지 도착 여부는 ARRIVED로 확인한다.

## 구현과 한계

1. [영상 분할](jetank/video_replay.py)은 PC에서 OpenCV DNN으로 ONNX를 실행한다. Jetson에서는 [TensorRT](jetank/perception/trt_floor.py)를 사용한다.
2. [BEV](jetank/mapping/bev.py)는 보정한 평면으로 바닥 마스크를 투영한다. [위치 추정](jetank/mapping/floor_motion.py)은 바닥 특징점을 광류로 추적하고 RANSAC으로 프레임 간 평면 이동과 회전을 구한다.
3. [누적 지도](jetank/navigation.py)는 관측한 셀을 갱신하고 장애물과 미관측 영역을 팽창시킨다. A* 경로를 로봇 좌표로 변환한 뒤 Pure Pursuit 추종 궤적을 전역 및 현재 지도에서 확인한다.
4. [통합 앱](jetank/autonomous_app.py)이 모터 모드에서만 [독립 감시 프로세스](jetank/control/motor_controller.py)로 명령을 전달한다.

평면과 고정 카메라를 가정한다. 무늬가 적거나 반사되는 바닥에서는 추적이 끊길 수 있다. 오차가 누적되며 자동 재위치 추정과 폐루프 보정은 없다. 이전에 저장한 지도와 현재 배치가 달라지면 다시 작성한다. 후진과 제자리 회전은 지원하지 않는다. 바닥 분할은 낙차나 모든 장애물을 검출하지 못한다. 통제된 저속 실내 코스에서만 검증한다.

## 관련 파일

- [보정 도구](tools/calibrate_bev.py) · [독립 좌표 검사](jetank/check_projection.py) · [제어 설정](jetank/configs/control.json)
- [기존 학습 환경과 데이터 준비](TRAINING.md) · [JETANK 미세조정](tools/finetune_jetank.py) · [ONNX 내보내기](tools/export_lraspp_onnx.py)
