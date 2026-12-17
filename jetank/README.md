# JETANK 카메라 기반 실내 자율주행

Jetson Nano의 CSI 영상에서 바닥을 분할하고 매 프레임 전방 경로와 좌우 궤도 명령을 계산한다.
[지도 작성과 출발점·목적지 입력](../README.md)은 저장소 루트에서 실행한다. 이 문서는 장치 보정과 실기 시험 절차를 다룬다.

**현재 인계 상태** — 통합 코드와 PC 테스트를 완료했다. 기존 보정으로는 출발할 수 없다.
보정 사각형이 전방 58.8~81.3cm, 폭 15cm에 한정되어 폭 20cm인 기체가 지나갈 수 없다.
기본 설정에서 전체 바닥 가정과 실제 저장 마스크 30장 모두 START_BLOCKED였다.
보정을 바꾸기 전에는 모터를 켜지 않는다.

## 남은 작업 순서

- [x] CSI → TensorRT → BEV → Costmap → A* → Pure Pursuit → 차동 구동을 메모리에서 연결
- [x] 독립 프로세스에 모터 제어와 명령 만료 처리 구현
- [x] PC에서 가상 입력 및 모의 장치 테스트 14개 통과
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
| TRACKING_LOST | 바닥 무늬, 조명, 흔들림과 보정 영역을 확인하고 실제 위치에서 다시 시작 |
| GOAL_UNKNOWN | 목적지 주변을 먼저 수동으로 관측하고 지도를 다시 저장 |
| LOCAL_BLOCKED | 현재 시야에서 추종 궤적의 안전 여유를 확보할 수 없음 |
| OUT_OF_MAP | 12m 지도 범위를 벗어났으므로 새 지도 작성 |
| ARRIVED | 추정 위치가 목적지 반경 8cm 안에 들어와 정지 |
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
configs/planning.json의 로봇 실측 치수를 확인한다. adaptive_goal은 로컬 검사에만 적용한다. 전역 주행에서는 --end로 입력한 목적지를 유지한다.

verified_clear_front_m 및 verified_clear_half_width_m는 기본 0이다.
두 값을 활성화하면 매 프레임 로봇 뒤쪽 팽창 범위와 지정한 전방 거리까지,
지정한 좌우 반폭 안의 미관측 셀을 빈 공간으로 가정한다. 관측된 비바닥은 유지한다.
로컬 검사에서 이 가정은 로봇과 함께 이동한다. 누적 지도에는 첫 프레임에서만 출발 주변을 반영한다. 출발 때만 확인하면 이후 장애물이 사각지대에 들어갈 수 있다.
전체 주행 구간에서 해당 공간을 계속 비워 둘 수 있는 통제된 코스에서만 사용한다.
전방 값은 관측 시작 거리까지로 제한하고 lookahead_m보다 짧게 둔다.
사각지대를 보장할 수 없으면 모터를 켜지 않는다. --check에서 PATH_FOUND를 확인한다.

## 2. Jetson에서 모터 없이 실행

수정한 설정도 Jetson에 복사한다. 기존 JetBot 및 TensorRT 환경에서 실행한다.
엔진은 별도 파일이다. 경로가 다르면 --engine으로 지정한다.

    python3 autonomous_app.py --engine models/lraspp_floor_jetank_fp16.engine --seconds 30

기본은 DRY RUN이다. 카메라는 traitlets value 변경 이벤트를 사용한다.
상태와 v(m/s), w(rad/s), 평균 FPS, 추론과 계획 시간, 프레임 수신 이후 지연을 출력한다.
센서 노출부터 수신까지의 지연은 포함하지 않는다. 정상 종료 시 지도와 마지막 화면을 저장한다.
planning_hz와 max_bev_age_sec는 기존 파일 기반 앱 전용이다.
목적지를 생략하면 지도만 작성한다. --start 0 0 --end 0.70 0 등의 좌표를 추가하여 직진과 양쪽 회전, 막힌 길에서 명령을 확인한다. ARC_BLOCKED는 추종 원호가 막힌 경우다.

## 3. 모터 검증과 짧은 시연

jetbot.Robot.instance(), set_motors(left, right), stop() 지원을 확인한다.
기체를 고정하고 궤도를 띄운 상태에서 기존 모터 진단 도구로 채널과 방향을 확인한다.
configs/control.json의 track_m은 좌우 궤도 중심 간격이다.
각 command_per_mps는 저속 구간의 부호 있는 전진 명령을 실측 속도(m/s)로 나눈 값이다.
선형 근사이므로 마찰과 배터리 상태에 따라 달라진다. 최대 출력과 실제 속도도 확인한다.
검증 후 hardware_verified를 true로 바꾼다. 실제 구동은 --drive를 명시한 경우에만 가능하다.

    python3 autonomous_app.py --drive --start 0 0 --end 0.70 0 --seconds 2

먼저 궤도를 띄우고 Ctrl+C, 영상 중단, 추론 정지 때 궤도가 멈추는지 확인한다.
독립 모터 프로세스는 프레임 수신 후 기본 200ms 내 갱신이 없으면 정지를 요청하고 종료한다.
오류 후에는 재실행해야 한다. 실제 정지 시간과 거리는 별도 측정한다.
OS 정지, 모터 프로세스 자체 중단, 드라이버 통신 정지에는 소프트웨어 정지를 보장할 수 없다.
물리적 전원 차단 수단을 준비하고 사람이 없는 평탄한 폐쇄 코스에서 짧게 시험한다.
바닥 분할은 장애물이나 낙차를 놓칠 수 있다. 저장 지도에서 출발할 때는 실제 기체 위치와 방향을 입력 좌표에 맞춘다.

---
