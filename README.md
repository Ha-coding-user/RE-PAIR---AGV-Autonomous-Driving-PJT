# RE:PAIR | JETANK 카메라 기반 자율주행 시스템

**Monocular Vision · BEV Mapping · Visual Odometry · A* · Pure Pursuit · Edge AI**

JETANK(Jetson Nano 4GB)의 단안 CSI 카메라를 이용해 실내 바닥을 인식하고, 로봇이 움직이며 관측한 영역을 누적 지도에 반영한 뒤, 사용자가 지정한 목적지까지의 경로와 좌우 궤도 모터 명령을 생성하는 자율주행 PoC(Proof of Concept)이다.

데이터 수집 → 모델 학습 → 임베디드 배포 → 인지·측위 → 지도 작성 → 경로 계획 → 제어 → 예외 처리 → 실기 검증으로 이어지는 시스템 개발 전체 과정의 구현을 목표로 한다.

- **저장소:** [RE-PAIR---AGV-Autonomous-Driving-PJT](https://github.com/Ha-coding-user/RE-PAIR---AGV-Autonomous-Driving-PJT)
- **기준 코드:** master, [f3d6f4a](https://github.com/Ha-coding-user/RE-PAIR---AGV-Autonomous-Driving-PJT/commit/f3d6f4a9afb0af2607dd8804ae071ae7610bef2a) (2026-12-18 KST)
- **문서 작성:** 2026-12-20
- **문서 범위:** 일반 자율주행 파트. 정밀 도킹, LiDAR 융합 및 ROS 2/Nav2는 현 버전 필수 구성에 포함되지 않는다.

> [!IMPORTANT]
> **현재 인계 상태: PC 모의 환경의 통합 알고리즘 검증 완료 / 실제 기체의 폐루프 자율주행 미검증.** 실물 JETANK의 영상 분할 및 BEV 출력은 확인했다. 하지만 Git에 저장된 카메라 보정은 폭 15cm의 좁은 영역만을 관측하고 있어 시작점에서 유효 경로를 만들 수 없다. 모터 측정값도 미확정이다. 다음 작업자는 [9. 핵심 문제와 해결 절차](#9-핵심-문제와-해결-절차)부터 진행한다.
>
> 이 시스템은 평탄하고 출입이 통제된 저속 실내 시험용 연구 프로토타입이다. 카메라의 floor 예측은 실제 충돌 없는 공간을 보장하지 않는다. 실측 및 물리적 정지 검증 전에는 모터 모드를 활성화하지 않는다.

## 목차

1. [프로젝트 목표와 설계 방향](#1-프로젝트-목표와-설계-방향)
2. [개발 현황 및 성과](#2-개발-현황-및-성과)
3. [시스템 아키텍처 및 흐름도](#3-시스템-아키텍처-및-흐름도)
4. [저장소 구조와 파일별 역할](#4-저장소-구조와-파일별-역할)
5. [개발 환경 설정](#5-개발-환경-설정)
6. [데이터 수집 및 학습](#6-데이터-수집-및-학습)
7. [ONNX 변환과 Jetson 배포](#7-onnx-변환과-jetson-배포)
8. [자율주행 알고리즘 상세](#8-자율주행-알고리즘-상세)
9. [핵심 문제와 해결 절차](#9-핵심-문제와-해결-절차)
10. [실행 및 결과 확인](#10-실행-및-결과-확인)
11. [설정 및 좌표계](#11-설정-및-좌표계)
12. [트러블슈팅](#12-트러블슈팅)
13. [검증 및 KPI](#13-검증-및-kpi)
14. [남은 작업 체크리스트](#14-남은-작업-체크리스트)
15. [기술적 한계와 확장 방향](#15-기술적-한계와-확장-방향)

---

## 1. 프로젝트 목표와 설계 방향

### 1.1 요구사항

| ID | 요구사항 | 구현 방법 |
| --- | --- | --- |
| R01 | 카메라 영상에서 이동 가능한 바닥 후보 인식 | LR-ASPP + MobileNetV3-Large Binary Segmentation |
| R02 | 임베디드 장치에서 인지 모델 추론 | ONNX → TensorRT FP16 |
| R03 | 픽셀 인식을 물리적 거리 지도에 표현 | 4점 Homography 기반 BEV |
| R04 | 로봇의 현재 위치/방향 및 지도 갱신 | Floor Visual Odometry + 2D 누적 지도 |
| R05 | 사용자 입력 시작점 및 고정 목적지까지 계획 | Footprint Inflation + 8방향 A* |
| R06 | 경로 추종 명령 생성 | Pure Pursuit + 차동 궤도 제어 |
| R07 | 경로·입력 이상, 도착 시 정지 | 신선도 검사, 궤적 검사, 독립 Motor Watchdog |
| R08 | 결과 재현 및 원인 분석 | 이미지/영상 재생, 합성 데모, 지도 저장·복원, 모의 테스트 |
| R09 | 실제 기체에서 목적지 도착 | 구현은 존재하나 보정·모터·실기 검증 미완료 |

### 1.2 기술 선택 이유

| 기술 | 선택 이유 |
| --- | --- |
| Jetson Nano 단독 | 이미 장착된 GPU와 JetPack 환경을 활용해 Raspberry Pi 추가 비용, 통신 및 장착 복잡도를 줄인다. |
| LR-ASPP + MobileNetV3-Large | 픽셀 단위 분석에 필요한 경량 Semantic Segmentation. Nano 4GB에 대형 모델을 상시 배치하기보다 실시간성 확보부터 진행한다. |
| ADE20K → 자체 실기 데이터 fine-tuning | 장치 미확보 기간에도 학습 가능. 실제 낮은 카메라 시점, 재질, 조명 차이에서 발생하는 Domain Gap을 자체 영상으로 보완한다. |
| 320×240 | 카메라 출력, 모델, 보정을 일치시키고 입력 크기·메모리·추론량을 낮춘다. 작은 장애물 손실은 별도 검증해야 한다. |
| TensorRT FP16 | 최신 PC 학습 환경과 구형 Nano 런타임을 분리하고 GPU 추론 최적화를 적용한다. FP32 대비 정확도 및 속도 비교는 별도 필요하다. |
| 실측 Homography | 카메라 높이 및 장착이 일정한 평면에서 저비용 거리 변환이 가능하다. 추정 카메라 자세 및 무거운 단안 Depth 모델의 추가 계산·스케일 불확실성을 줄인다. |
| Optical Flow + RANSAC | 외부 측위 센서 없이 연속 바닥 영상에서 상대 이동을 구하고 실측 Homography로 미터 단위 스케일을 얻는다. |
| Costmap + A* | 2D grid에서 로봇 크기와 Unknown을 반영하기 쉬우며 결과 및 실패 원인을 디버깅하기 쉽다. |
| Pure Pursuit | 생성된 경로를 선속도·각속도로 변환할 수 있는 간단한 기하학적 추종기. 초기 저속 실기 구현에 적합하다. |
| 독립 모터 감시 프로세스 | 상위 추론/계획 루프의 지연에도 마지막 명령의 만료 여부를 별도로 관리한다. 하드웨어 정지를 보장하는 기능은 아니다. |

### 1.3 운행 설계 범위(ODD)

평탄한 실내, 저속, 고정 카메라, 충분한 조명과 바닥 특징점, 출입이 통제된 시험 환경을 가정한다. 출발 위치와 방위각을 사용자가 알고 지정하며 관측된 공간에서만 경로를 탐색한다.

본 시스템은 **Vision AI 기반 모듈형 자율주행**이다. LLM/AI Agent, 이미지→모터 End-to-End 정책, 멀티센서 Fusion 또는 완전한 SLAM을 구현한 것은 아니다. 미관측 공간 탐색, 자동 재위치 추정, 루프 클로징, 경사로, 동적 객체 추적, 후진 및 제자리 회전은 지원하지 않거나 검증하지 않았다.

## 2. 개발 현황 및 성과

| 단계 | 구현한 기능 | 상태 |
| --- | --- | --- |
| Phase 1 — Baseline | ADE20K 전처리 및 LR-ASPP 학습, 예측 Overlay | 개발 완료 |
| Phase 2 — 실기 인지 | JETANK 영상 수집·Roboflow 라벨링·fine-tuning 및 TensorRT 배포 | 실제 카메라 영상의 예측 확인 |
| Phase 3 — 공간 인지 | ScanNet RGB-D 실험, JETANK BEV, Costmap, A* | 구현 완료, 실기 보정 재작업 필요 |
| Phase 4 — 통합 제어 | Visual Odometry, 누적 지도, 고정 목표, Pure Pursuit, 모터 감시 | 모의 환경 검증 완료, 실기 모터 미검증 |
| Phase 5 — 실증 | 보정/측위/모터/정지/폐루프 주행 및 성능 계측 | 진행 필요 |
| 확장 | LiDAR, Adaptive Fusion, ROS 2/Nav2, Data Flywheel | 후속 개발 후보 |

| 지표 | 확인 결과 | 해석 |
| --- | ---: | --- |
| JETANK validation Floor IoU | 0.9693 | 이전 fine-tuning 콘솔 기록. 실기 주행 성공률이 아님 |
| 이전 Jetson 분할 처리시간 | 약 41~42ms | 과거 분할 루프의 전·후처리 포함 process 시간. 전체 자율주행 지연은 아님 |
| 최신 합성 데모 | ARRIVED | 정해진 영상 이동 재생, 실제 모터 응답 아님 |
| 최신 PC 단위·모의 통합 시험 | 14/14 PASS | 독립 실행 환경에서 재실행 |
| 기존 보정 all-floor 검사 | START_BLOCKED | 관측 셀 103개, 모터 명령 0 |
| 실기 주행 성공률·정지거리·종단 지연 | 미측정 | 실제 실험으로 확인 필요 |

## 3. 시스템 아키텍처 및 흐름도

### 3.1 모델 학습 → 배포

~~~mermaid
flowchart LR
    A["ADE20K RGB / Labels"] --> B["Binary Floor Mask"]
    B --> C["LR-ASPP / MobileNetV3 학습"]
    D["JETANK 카메라 데이터"] --> E["Roboflow 라벨링"]
    C --> F["Fine-tuning"]
    E --> F
    F --> G["best.pth"]
    G --> H["ONNX opset 11"]
    H --> I["Jetson TensorRT FP16 Build"]
    I --> J["추론 엔진 .engine"]
~~~

PC에서 모델 학습 및 ONNX 변환, Jetson에서 엔진 생성과 추론을 수행한다. 구버전 Jetson Python에서 최신 torchvision 학습 모델을 직접 실행할 필요가 없다.

### 3.2 최종 자율주행 런타임

~~~mermaid
flowchart TD
    C["CSI Camera / 320×240 BGR"] --> T["새 프레임 / 수신 timestamp"]
    T --> S["TensorRT Floor Segmentation"]
    S --> B["Local BEV / Homography"]
    T --> V["Floor Visual Odometry"]
    S --> V
    H["실측 보정 JSON"] --> B
    H --> V
    V --> P["추정 위치 / x,y,yaw"]
    P --> M["관측 셀 누적 / Global Grid"]
    B --> M
    I["초기 자세 / 저장 지도"] --> M
    M --> G["Global Costmap / Inflation"]
    B --> L["Local Costmap"]
    G --> A["A* 경로"]
    E["사용자 입력 고정 목표"] --> A
    A --> U["Body 좌표 변환 / Pure Pursuit"]
    P --> U
    U --> Q{"전역·로컬 추종 원호 및 신선도 검사"}
    G --> Q
    L --> Q
    T --> Q
    Q -->|통과 + drive 모드| W["독립 Motor Watchdog"]
    Q -->|실패 / 도착| X["명령 중단 / 정지"]
    W -->|유효 명령| O["좌우 궤도 출력"]
    W -->|만료 / 종료| X
    O -.-> C
    M --> R["map.npz / bev.png"]
    A --> R
~~~

### 3.3 모듈 간 데이터

| 모듈 | 입력 | 출력 |
| --- | --- | --- |
| Camera | CSI 영상 | BGR uint8 (240,320,3), monotonic 수신 시각 |
| FloorTRT | BGR | 0/1 Mask (240,320), timing dict |
| FloorBEV | 0/1 Mask, H | 0/128/255 로컬 grid |
| FloorMotion | 연속 frame·mask·H | 상대 이동 벡터(m), 상대 회전(rad), 실패 시 None |
| Navigation | frame, mask, 초기 자세, 목적지 | 누적 grid, pose, 경로, 상태, v, ω |
| Costmap | BEV/누적 grid, 해상도, footprint | 0/80/100/255 grid |
| A* | costmap, start/goal (row,col) | 격자 경로 또는 빈 목록 |
| Pure Pursuit | 로봇 기준 경로 | 선속도 v(m/s), 각속도 ω(rad/s) |
| MotorController | timestamp, v, ω, 장치별 gain | 좌우 구동 출력, ACK 또는 명령 중단 |

## 4. 저장소 구조와 파일별 역할

최신 버전의 **통합 실행 진입점은 저장소 루트 run.py**이다. 초기 실험 코드와 최종 통합 코드가 공존한다.

~~~text
RE-PAIR---AGV-Autonomous-Driving-PJT/
├── run.py                         # 모의 데모 / 최종 통합 진입점
├── README.md / TRAINING.md
├── requirements.txt
├── configs/
│   ├── train.yaml
│   └── camera_calibration_TEMPLATE.json
├── data/
│   ├── ade20k_dataset.py
│   └── scannet_dataset.py
├── data_preprocess/
│   ├── download_ade20k.py / prepare_ade20k.py / verify_dataset.py
│   └── download_scannet.py / prepare_scannet.py
├── models/lraspp.py                # PyTorch 학습 모델
├── tools/                          # PC 학습 및 연구
│   ├── train.py / evaluate.py / test_model.py / visualize_predictions.py
│   ├── download_roboflow.py / label_floor.py / inspect_roboflow.py
│   ├── check_roboflow_pairs.py / prepare_roboflow.py / visualize_roboflow_png.py
│   ├── finetune_jetank.py / preview_jetank.py / export_lraspp_onnx.py
│   ├── calibrate_bev.py
│   ├── visualize_bev.py / visualize_scannet_bev.py
│   └── build_costmap.py / build_global_map.py / plan_global_path.py / run_pipeline.py
├── planning/                       # PC 오프라인 ScanNet/단안 연구 코드
│   ├── astar.py / costmap.py
│   └── global_mapping.py / monocular_mapping.py
└── jetank/                         # 실제 Jetson 런타임
    ├── autonomous_app.py
    ├── navigation.py
    ├── simulation.py / test_autonomous.py / video_replay.py
    ├── app.py / bev_app.py / planning_app.py
    ├── planning.py / test_planning.py
    ├── camera/
    │   ├── jetbot_source.py
    │   ├── collect_images.py
    │   └── capture_calibration.py
    ├── perception/trt_floor.py
    ├── mapping/
    │   ├── bev.py / costmap.py
    │   └── floor_motion.py
    ├── path_planning/
    │   ├── astar.py
    │   └── local_planner.py
    ├── control/
    │   ├── pure_pursuit.py
    │   ├── motor_controller.py
    │   └── safety_controller.py
    ├── visualization/
    │   ├── render.py / mjpeg_server.py
    ├── check_projection.py
    ├── configs/
    │   ├── bev_calibration.json
    │   ├── planning.json
    │   └── control.json
    ├── models/                    # 엔진은 별도 배치
    └── README.md / AUTONOMOUS.md
~~~

일부 패키지 초기화 파일, 빈 디렉터리 및 로그는 생략했다. datasets/, outputs/, 학습 가중치(.pth), .onnx, .engine은 Git에서 제외되므로 별도 확보한다.

| 먼저 읽을 파일 | 핵심 함수/클래스 | 역할 |
| --- | --- | --- |
| [run.py](run.py) | main | 무인자: simulation, 인자 있음: autonomous_app |
| [jetank/autonomous_app.py](jetank/autonomous_app.py) | setup, process, replay, main | 실행 모드, 새 프레임 수신, 설정 검증, 모터 수명 관리 |
| [jetank/navigation.py](jetank/navigation.py) | Navigation.step, integrate, save | 위치 추정, 누적 지도, 전역 계획·로컬 궤적 검사 |
| [jetank/camera/jetbot_source.py](jetank/camera/jetbot_source.py) | JetBotCamera | CSI 및 최신 프레임 |
| [jetank/perception/trt_floor.py](jetank/perception/trt_floor.py) | FloorTRT.predict | GPU 추론 및 Mask |
| [jetank/mapping/bev.py](jetank/mapping/bev.py) | FloorBEV.project | Homography, 관측 ROI |
| [jetank/mapping/floor_motion.py](jetank/mapping/floor_motion.py) | FloorMotion.update | 광류 기반 상대 위치 추정 |
| [jetank/mapping/costmap.py](jetank/mapping/costmap.py) | build_costmap | 기체 footprint 팽창 |
| [jetank/path_planning/local_planner.py](jetank/path_planning/local_planner.py) | LocalPlanner.plan | 로컬 Grid 좌표, 진입·목표 검증 |
| [jetank/path_planning/astar.py](jetank/path_planning/astar.py) | astar | 8방향 경로 탐색 |
| [jetank/control/pure_pursuit.py](jetank/control/pure_pursuit.py) | pursuit, arc_free | 추종 목표 및 원호 검증 |
| [jetank/control/safety_controller.py](jetank/control/safety_controller.py) | validate, decide | 설정 제한 및 로컬 추종 판단 |
| [jetank/control/motor_controller.py](jetank/control/motor_controller.py) | MotorController, supervise, outputs | 차동 구동, IPC, watchdog |
| [jetank/test_autonomous.py](jetank/test_autonomous.py) | 14개 unittest | 기능·모의 예외 및 정지 확인 |

**주의:** 루트 planning/은 오프라인 연구 코드, jetank/path_planning/은 실기용이다. jetank/planning.py와 이름 충돌이 있으므로 실기 코드의 import를 planning.astar로 바꾸지 않는다.

## 5. 개발 환경 설정

### 5.1 개발 장비

| 항목 | PC(학습/개발) | Jetson Nano(실기) |
| --- | --- | --- |
| 장치 | Windows, RTX 5060 Ti 또는 RTX 4050 Laptop GPU(기존 사용) | JETANK, Jetson Nano 4GB ARM64, CSI 카메라 |
| OS | Windows | Ubuntu 18.04.5 LTS, L4T R32.5.0 / JetPack 4.5 |
| Python | 3.11 권장 | 3.6.9 |
| PyTorch | 과거 2.9.0+cu128 | 1.7.0 (기존 컨테이너) |
| Torchvision | PC PyTorch와 호환 버전 | 0.8.0a0+45f960c |
| TensorRT | ONNX export만 수행 | 7.1.3.0 |
| OpenCV | 4.x 권장 | 4.1.1 + GStreamer |
| 기타 | Conda, Git | Docker 19.03.6, PyCUDA, JetBot |

기존 카메라 로그에서 센서 모드는 1640×1232 @30 FPS였고 JetBot Camera가 320×240을 출력했다. 실제 보정, 모델 및 camera 출력의 320×240과 화각을 동일하게 유지해야 한다.

### 5.2 Windows PC(CMD)

~~~bat
git clone https://github.com/Ha-coding-user/RE-PAIR---AGV-Autonomous-Driving-PJT.git
cd RE-PAIR---AGV-Autonomous-Driving-PJT
conda create -n agv_safenav python=3.11 -y
conda activate agv_safenav
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip install huggingface_hub onnx
nvidia-smi
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
python -c "import cv2,numpy; print(cv2.__version__,numpy.__version__)"
~~~

위 명령은 기존 학습 환경 재구축의 예시다. 성공한 torch/torchvision 호환 버전과 OS·GPU 드라이버를 기록하고 pip freeze 결과를 별도 lockfile로 보관한다. GPU 학습 없이 통합 알고리즘만 확인하려면 NumPy와 OpenCV만 설치해도 된다.

~~~bat
python -m pip install numpy opencv-python
python run.py
python jetank/test_autonomous.py -v
~~~

### 5.3 Jetson의 호스트와 Docker 구분

기존 jetbot_jupyter 컨테이너에서 TensorRT, PyCUDA, JetBot Camera가 동작한 것을 확인했다. 새 ROS 2용 Docker 환경을 구성하는 대신 기존 JetPack 호환 환경을 이용한다.

**호스트:**

~~~bash
cat /etc/os-release
cat /etc/nv_tegra_release
uname -m
free -h
df -h
sudo docker ps -a
sudo docker inspect jetbot_jupyter --format '{{json .Mounts}}'
sudo docker exec -it jetbot_jupyter bash
~~~

**컨테이너 안:**

~~~bash
python3 --version
python3 -c "import torch; print(torch.__version__,torch.cuda.is_available())"
python3 -c "import torchvision,tensorrt,cv2; print(torchvision.__version__,tensorrt.__version__,cv2.__version__)"
python3 -c "import pycuda.driver,numpy,jetbot; print('Dependencies OK')"
python3 -c "from jetbot import Camera; c=Camera.instance(width=320,height=240); print(c.value.shape); c.stop()"
~~~

카메라 출력 (240,320,3)을 확인한다. 다른 카메라 사용 앱/Notebook은 종료한다. EGL/GStreamer 경고 자체가 영상 수신 실패를 의미하지는 않으므로 실제 프레임과 정상 종료를 확인한다.

- 이미지: jetbot/jetbot:jupyter-0.4.3-32.5.0, display-0.4.3-32.5.0.
- 호스트에서 torch가 없어도 컨테이너의 GPU 환경을 사용할 수 있다.
- 호스트는 sudo docker, 컨테이너 내부 root는 sudo 없이 python3을 사용한다. python은 Python 2일 수 있다.
- PC requirements.txt를 Nano에 그대로 설치하지 않는다. 기존 OpenCV, TensorRT, CUDA 호환성을 유지한다.
- 과거 64GB SD카드의 APP partition을 24.4GB에서 59.5GB로 확장해 여유 약 35GB를 확보했다. 다른 장치는 먼저 df/lsblk로 확인한다. RAM 4GB와 SD 저장 공간은 서로 다른 자원이다.

### 5.4 Git 및 전송

~~~bash
# Jetson 호스트, 기존 저장소가 있는 경우
cd ~/projects/RE-PAIR---AGV-Autonomous-Driving-PJT
git status
git pull origin master
~~~

실기 기존 컨테이너 경로 예시: /workspace/projects/RE-PAIR---AGV-Autonomous-Driving-PJT. docker inspect로 실제 공유 마운트를 확인한다. 공유되지 않은 경우 별도의 배포 루트를 사용한다. 기존 실측 calibration/control 파일을 먼저 백업한다.

~~~bash
# 호스트 저장소 루트에서
sudo docker exec jetbot_jupyter mkdir -p /workspace/AD
sudo docker cp run.py jetbot_jupyter:/workspace/AD/
sudo docker cp jetank jetbot_jupyter:/workspace/AD/
sudo docker exec -it jetbot_jupyter bash
cd /workspace/AD
~~~

기존 Jetson IP는 192.168.0.2이다. 현장 IP로 교체한다. SCP는 호스트 파일시스템에 전송하므로 필요하면 docker cp가 추가된다. root 소유 경로에 직접 전송하지 말고 사용자 홈으로 보낸다.

> [!WARNING]
> **즉시 조치할 보안 항목:** 현재 공개 커밋의 tools/download_roboflow.py에 API 키가 하드코딩되어 있다. 해당 키를 폐기·재발급하고 os.environ.get("ROBOFLOW_API_KEY")로 읽도록 변경한다. Git history에도 노출되었을 수 있으므로 폐기가 우선이다. 새 키를 소스/README/공유 로그에 포함하지 않는다.

## 6. 데이터 수집 및 학습

### 6.1 ADE20K Baseline

ADEChallengeData2016의 원본 Semantic annotation(150개 클래스) 중 floor만 전경으로 변환한다. training 20,210장, validation 2,000장으로 구성된 원본 데이터 기준이다.

| 원본 annotation ID | Binary mask | 의미 |
| ---: | ---: | --- |
| 4 | 1 | Floor |
| 0 | 255 | Ignore |
| 기타 | 0 | Non-floor |

~~~text
datasets/
├── ADEChallengeData2016/
│   ├── images/{training,validation}/
│   └── annotations/{training,validation}/
└── floor_binary/
    └── masks/{training,validation}/
~~~

~~~bat
python -m data_preprocess.download_ade20k
python -m data_preprocess.prepare_ade20k
python -m data_preprocess.verify_dataset
python -m tools.test_model
python -m tools.train --config configs/train.yaml
python -m tools.evaluate --checkpoint outputs/lraspp_mobilenetv3_baseline/best.pth
python -m tools.visualize_predictions --device cuda --scan_count 100 --save_count 20
~~~

압축 해제 후 ADEChallengeData2016 폴더가 이중 중첩되면 경로를 바로잡는다. 원본 라벨 ID 4(1-based 원본)와 일반 0-based class ID 3을 혼동하지 않는다.

- RGB는 bilinear, label은 nearest-neighbor resize.
- 현재 prepare_ade20k.py에서 convert("L")를 사용하는데 indexed PNG가 팔레트 색에서 실제 grayscale 값으로 변환될 위험이 있다. 원본 mode와 ID를 확인하고 필요 시 np.asarray(im) 기반으로 고친다. 또한 if not mask_path가 아닌 mask_path.is_file()로 존재 여부를 검사하는 것이 좋다.
- evaluate.py는 CUDA를 직접 지정하므로 CPU에서 평가하려면 device 설정 수정이 필요하다.

| 학습 설정 (configs/train.yaml) | 값 |
| --- | --- |
| 모델 | LR-ASPP + MobileNetV3-Large(ImageNet pretrained backbone) |
| 입력/출력 | H=240, W=320 / [B,2,240,320] |
| Loss | CrossEntropy(ignore_index=255) |
| Optimizer / Scheduler | AdamW / CosineAnnealingLR |
| Epoch, batch, lr | 50, 8, 1e-4 |
| 정밀도 | CUDA AMP |
| 선택 기준 | Validation Floor IoU 최대 |
| 저장 | outputs/lraspp_mobilenetv3_baseline/best.pth, last.pth, metrics.csv |

### 6.2 JETANK 데이터 수집

조명, 바닥 재질, 벽면, 통로 폭, 장애물 배치, 곡선 및 실제 카메라 위치를 반영한다. 수집 자체는 모터를 제어하지 않는다.

~~~bash
# Jetson 컨테이너의 저장소 루트
python3 jetank/camera/collect_images.py --output outputs/collect/run01 --count 300 --hz 2 --quality 95
~~~

frame_000000.jpg부터 저장한다. 폴더를 재사용하면 파일이 덮어써질 수 있으므로 run ID로 구분한다.

~~~bash
# Jetson 호스트, /workspace/AD에 배포한 예
sudo docker cp jetbot_jupyter:/workspace/AD/outputs/collect/run01 /home/jetbot/run01
sudo chown -R jetbot:jetbot /home/jetbot/run01
~~~

~~~bat
REM Windows CMD
scp -r jetbot@192.168.0.2:/home/jetbot/run01 datasets\JETANK\raw
~~~

### 6.3 Roboflow Annotation

Semantic Segmentation 프로젝트로 floor class를 정의하고 실제 보이는 바닥 polygon을 표시한다. PNG Mask Semantic 형식으로 export한다. 동일 주행 session의 연속 프레임을 train/valid/test에 나눠 넣으면 데이터 누수가 발생할 수 있으므로 run/환경 단위로 split한다.

~~~text
datasets/JETANK/roboflow_export/
├── train/
│   ├── frame_000000_jpg.rf.<hash>.jpg
│   └── frame_000000_jpg.rf.<hash>_mask.png
├── valid/
│   └── ...
└── test/
    └── ...
~~~

~~~bat
python -m tools.inspect_roboflow
python -m tools.check_roboflow_pairs
~~~

실제 데이터의 unique 값은 0=background, 1=floor로 확인되었다. 최신 finetune 코드는 동일 split 폴더 내 image.stem + "_mask.png"를 읽는다. prepare_roboflow.py는 별도 images/masks 폴더 생성용 보조 코드로, 현재 학습에는 필수 아님. API로 다운로드할 경우 5.4의 키 조치를 먼저 수행하고 Roboflow 패키지를 설치한다.

### 6.4 Fine-tuning

~~~bat
python -m tools.finetune_jetank --dataset datasets/JETANK/roboflow_export --checkpoint outputs/lraspp_mobilenetv3_baseline/best.pth --output outputs/lraspp_jetank_finetuned --epochs 30 --batch_size 8 --lr 0.0001 --device cuda --background-value 0 --floor-value 1 --ignore-value 255
~~~

- 최신 인자는 --dataset이다. 예전 --images/--masks와 구분한다.
- train의 전체 mask 인코딩과 JPG/PNG pair를 확인한 후 학습한다.
- RGB / 255, ImageNet mean=(.485,.456,.406), std=(.229,.224,.225).
- Train augmentation: 좌우 반전, 밝기 및 대비 변경. Validation에는 사용하지 않는다.
- AdamW, CrossEntropyLoss, patience=7, best Floor IoU 선택.
- outputs/lraspp_jetank_finetuned/ 아래 best.pth, last.pth, history.csv, split_manifest.csv 저장.

기존 실행 기록 Best Floor IoU=0.9693. 원본 가중치/데이터/history가 Git에 없으므로 동일 실험의 재현에는 해당 아티팩트가 필요하다.

**현재 코드 수정 필요:** tools/preview_jetank.py는 EXTS를 import하지만 최신 finetune_jetank.py가 IMAGE_EXTS로 정의한다. 아래 한 줄을 수정한 후 시각화한다.

~~~python
from tools.finetune_jetank import MEAN, STD, load_checkpoint, IMAGE_EXTS as EXTS
~~~

~~~bat
python -m tools.preview_jetank --images datasets/JETANK/raw --checkpoint outputs/lraspp_jetank_finetuned/best.pth --output outputs/lraspp_jetank_finetuned/previews --device cuda
~~~

### 6.5 평가 지표

- Floor IoU = TP/(TP+FP+FN)
- Precision = TP/(TP+FP)
- Recall = TP/(TP+FN)
- False-free Rate = FP/(FP+TN)

실제 non-floor를 floor로 잘못 예측하는 False-free는 실기 공간 인지에서 중요한 실패 지표이다. 다만 non-floor와 실제 점유/충돌 여부는 같은 개념이 아니다.

## 7. ONNX 변환과 Jetson 배포

### 7.1 PC에서 모델 변환

~~~bat
python -m tools.export_lraspp_onnx --checkpoint outputs/lraspp_jetank_finetuned/best.pth --output outputs/lraspp_floor_jetank_opset11.onnx
~~~

| 항목 | 값 |
| --- | --- |
| Input name / shape | input / [1,3,240,320] |
| Output name / shape | logits / [1,2,240,320] |
| Opset | 11 |
| Dynamic axes | 없음 |
| Exporter | dynamo=False |
| External weights | external_data=False |

과거 opset 18 및 별도 .onnx.data 누락으로 TensorRT parse가 실패했기 때문에 최신 exporter 대신 opset11, 정적 shape, 단일 ONNX 파일로 export한다.

### 7.2 Jetson에서 FP16 엔진 생성

~~~bat
REM PC CMD
scp outputs\lraspp_floor_jetank_opset11.onnx jetbot@192.168.0.2:/home/jetbot/
~~~

~~~bash
# Jetson 호스트
sudo docker cp /home/jetbot/lraspp_floor_jetank_opset11.onnx jetbot_jupyter:/workspace/
sudo docker exec jetbot_jupyter /usr/src/tensorrt/bin/trtexec \
  --onnx=/workspace/lraspp_floor_jetank_opset11.onnx \
  --explicitBatch --saveEngine=/workspace/lraspp_floor_jetank_fp16.engine \
  --fp16 --workspace=512 --buildOnly
~~~

~~~bash
# 컨테이너 / 저장소 루트
mkdir -p jetank/models
cp /workspace/lraspp_floor_jetank_fp16.engine jetank/models/
ls -lh jetank/models/*.engine
/usr/src/tensorrt/bin/trtexec --loadEngine=jetank/models/lraspp_floor_jetank_fp16.engine --warmUp=1000 --duration=10
~~~

기존 장치에서 빌드 성공 기록이 있다. 다른 GPU 및 TensorRT 환경의 engine 호환성을 가정하지 않는다. FP16 엔진이더라도 I/O binding은 FP32일 수 있으므로 실제 binding dtype을 사용한다.

### 7.3 실시간 분할만 확인(모터 없음)

~~~bash
cd jetank
python3 app.py --engine models/lraspp_floor_jetank_fp16.engine --output outputs/segmentation --max-frames 240 --save-every 60 --preview-fps 5
~~~

RGB 이미지, 흑백 mask, 투명 녹색 overlay, panel을 저장한다. 구버전 app.py의 기본 엔진/출력 경로는 다른 폴더를 가리키므로 인자를 명시한다.

**mask 인코딩 주의:** 모델 내부 mask는 0/1이지만 이 앱이 저장하는 가시화용 PNG는 0/255이다. 최종 run.py --masks 모드의 입력은 단일 채널 0/1 mask여야 한다. 255 ignore를 포함한 mask도 그대로 사용하면 안 된다.

## 8. 자율주행 알고리즘 상세

### 8.1 Floor Segmentation

카메라의 BGR 영상 → RGB → [0,1] scaling → ImageNet normalization → NCHW tensor → TensorRT inference → argmax 순서이다.

~~~text
BGR:               (240,320,3) uint8
Normalized input:  (1,3,240,320) float32
Logits:            (1,2,240,320)
Floor mask:        (240,320) uint8, 0=nonfloor / 1=floor
~~~

FloorTRT는 CUDA context/stream, pagelocked host buffer와 device buffer를 초기화 시 할당하고 매 프레임 재사용한다. 입력/출력 shape와 유효 logits를 확인한다. TensorRT 실행, GPU 전송 및 후처리 시간을 기록한다.

### 8.2 Homography 기반 Local BEV

픽셀 좌표는 물리적 거리나 통로 폭을 그대로 나타내지 않는다. 카메라 위치가 고정되고 바닥이 평면이라고 가정하여 네 개의 실측 대응점으로 H를 계산한다.

$$
\lambda\begin{bmatrix}x\\y\\1\end{bmatrix}
=H_{\text{image}\to\text{ground}}\begin{bmatrix}u\\v\\1\end{bmatrix}
$$

마지막 동차 성분으로 나눠 지면 좌표 (x,y)를 얻는다. OpenCV getPerspectiveTransform으로 H 계산, warpPerspective(nearest)로 투영한다. 좌표의 단위는 m이며 영상 전체를 확대/축소한 것이 아니다.

~~~text
               +X 전방
                   ▲
    far-left ●─────┬─────● far-right
             │   실측 ROI  │
   near-left ●─────┼─────● near-right
                   │
        +Y ◀── 회전 중심 ──▶ -Y
                 (0,0)
~~~

FloorBEV는 실측 사각형 안에서만 관측을 인정한다. 바닥이 아닌 3D 물체를 지면에 투영하면 실제 위치가 아닐 수 있으므로 이 방식만으로 거리·높이·장애물 점유를 확정할 수 없다. 렌즈 왜곡 제거도 별도 추가 검증이 필요하다.

| BEV 값 | 의미 | Local BEV 색 |
| ---: | --- | --- |
| 0 | 관측 floor 후보 | 녹색 |
| 128 | 관측 non-floor(실제 점유 확정 아님) | 노란색 |
| 255 | 미관측 Unknown | 회색 |

### 8.3 Floor Visual Odometry

외부 위치 센서 없이 일정 스케일의 평면 이동을 추정한다.

~~~mermaid
flowchart LR
    A["영상 + Floor mask"] --> B["실측 ROI 내 Floor / Erosion"]
    B --> C["Shi-Tomasi 특징점"]
    C --> D["Pyramidal LK Optical Flow"]
    D --> E["Forward-backward 검사"]
    E --> F["Homography / 미터 좌표"]
    F --> G["RANSAC / estimateAffinePartial2D"]
    G --> H{"정합 품질 및 이동 검사"}
    H -->|성공| I["Δx, Δy, Δyaw"]
    H -->|실패| X["TRACKING_LOST"]
~~~

[FloorMotion.update](jetank/mapping/floor_motion.py)의 코드 기준:

| 검사 항목 | 조건 |
| --- | --- |
| 특징점 | 최대 200개, 검출 및 추적 유효점 각각 최소 10개 |
| Forward-backward | 오차 1px 미만 |
| RANSAC | 재투영 threshold 0.018m |
| Inlier | 최소 max(8, 유효점의 70%) |
| Scale | 0.96 초과 ~ 1.04 미만 |
| Frame 간 이동량 | 0.12m 미만 |
| Frame 간 회전 | 절댓값 0.25rad 이하 |
| 지면 특징 분포 | inlier 분포의 대각 norm 최소 0.12m |

추정된 이전 body frame 기준 상대 이동을 현재 전역 자세에 합성한다.

$$
p_{t+1}=p_t+R(\theta_t)\Delta p_t,\qquad
\theta_{t+1}=\theta_t+\Delta\theta_t
$$

이는 metric planar visual odometry이며 정확도는 Homography 및 특징 정합에 의존한다. 무늬 부족, 반사, 조도 변화, 큰 움직임, 장착각 변화에서 실패 또는 누적 drift가 발생할 수 있다.

### 8.4 Global Mapping

[Navigation.integrate](jetank/navigation.py)에서 추정 자세로 Local BEV를 전역 좌표계에 정합한다. 전역 grid의 각 셀을 현재 body 좌표로 역변환하여 현재 관측을 샘플링한다.

- 기본 2cm 해상도에서 601×601 grid(약 12×12m).
- 이동해도 전역 목적지 좌표를 바꾸지 않는다.
- 관측된 floor/non-floor 셀은 최신 값으로 갱신한다. 현재 unknown은 과거 관측을 덮지 않는다.
- map.npz로 grid, center, resolution, 마지막 xy 및 yaw_deg를 저장/복원한다.
- 확률적 occupancy fusion, timestamp/decay, loop closure, 자동 재위치 추정은 없다. 오래된 관측과 자세 누적 오차의 위험이 남는다.

### 8.5 Costmap — 기체 footprint 반영

| Cost | 의미 | Costmap 색 |
| ---: | --- | --- |
| 0 | Free / 기체 중심 경로 후보 | 녹색 |
| 80 | 기체 폭 및 여유에 의한 Inflated | 주황색 |
| 100 | Blocked / non-floor | 빨간색 |
| 255 | Unknown | 회색 |

기체 중심의 경로가 장애물 옆을 통과해도 실제 로봇 폭 때문에 충돌할 수 있다. 기체 외접원을 사용해 반경 및 여유를 팽창한다.

$$
r_{robot}=\sqrt{(W/2)^2+(L/2)^2},\quad
n_{inflate}=\left\lceil\frac{r_{robot}+margin}{resolution}+\sqrt{2}\right\rceil
$$

현재 설정: 폭 0.20m, 길이 0.25m, 여유 0.03m, 해상도 0.02m.

- 외접 반경 약 0.1601m, margin 포함 약 0.1901m.
- 격자 셀 범위를 고려하여 11칸(22cm) 팽창.
- cv2.dilate의 elliptical kernel 적용. Unknown과 지도 외부 역시 blocked로 고려.
- A*는 cost 0만 통과한다. 현재 Costmap은 연속 가중 비용이 아니라 통과 가능 여부의 경성 제약이다.

### 8.6 A* 경로 탐색

$$f(n)=g(n)+h(n)$$

g(n)은 시작부터 누적 이동 비용, h(n)은 목표까지의 Euclidean distance이다. 8방향 탐색으로 직선 이동 비용 1, 대각선 √2이며 heapq의 우선순위 큐를 사용한다. 대각선 이동 시 인접한 두 직교 방향의 통과 가능 여부를 확인하여 corner cutting을 차단한다.

전역 모드에서는 새 프레임마다 누적 Costmap에서 현재 로봇 위치부터 고정 목표까지 경로를 생성한다. 시작·목표가 차단되었거나 연결된 경로가 없으면 0 명령을 반환한다.

### 8.7 Pure Pursuit와 차동구동

A* 경로는 위치 목록일 뿐 실제 속도와 방향 명령이 아니다. Pure Pursuit는 body 기준 전방 경로에서 lookahead 거리 이상인 첫 점 (x_t,y_t)을 선택한다.

$$
\kappa=\frac{2y_t}{x_t^2+y_t^2},\quad
v=\frac{v_{ref}}{1+|\kappa|L_d},\quad \omega=v\kappa
$$

양의 각속도는 좌회전, 음의 각속도는 우회전이다. 곡률이 클수록 선속도를 낮춘다. 전역 모드에서는 목표가 가까울 때 lookahead를 줄인다. 추정 위치가 목적지 0.08m 이내이고 시작·목표 셀이 차단되지 않았으면 ARRIVED.

좌우 궤도 중심 간격 T에 대한 이론 속도:

$$v_L=v-T\omega/2,\qquad v_R=v+T\omega/2$$

실제 motor_controller.outputs()는 좌우 개별 실측 command_per_mps를 곱하고 공통 비율로 max_output 이내가 되도록 제한한다. 두 궤도 모두 전진할 수 없는 명령은 거부한다. 궤도 슬립과 배터리·마찰에 따라 실제 속도는 다르므로 실측이 필요하다.

arc_free()는 추종 원호를 grid에서 표본 검사한다. 전역 경로가 있더라도 현재 관측 기준 Local Costmap의 궤적이 막히면 LOCAL_BLOCKED로 0 명령을 반환한다.

### 8.8 실시간성과 명령 안전 처리

이전 bev_app.py → NPY → planning_app.py 구조는 단독 디버깅용이다. 최종 autonomous_app.py는 인지·지도·계획·제어 판단을 메모리에서 연결한다.

~~~mermaid
flowchart TD
    S["새 프레임 수신"] --> V["추론 / 위치 추정 / 계획 / 원호 검사"]
    V --> F{"정상 명령 및 timestamp 유효?"}
    F -->|아니오| Z["명령 중단"]
    F -->|예| D{"drive mode?"}
    D -->|아니오| L["Dry-run 로그 및 지도"]
    D -->|예| W["별도 프로세스 / IPC"]
    W --> K{"기한 내 새 명령 / 출력 유효?"}
    K -->|예| M["set_motors / ACK"]
    K -->|아니오| Z
    M --> W
    Z --> E["robot.stop 요청 / 종료"]
~~~

- Camera.watch()가 새 프레임의 monotonic 수신 시각을 기록한다. 마지막 timestamp와 동일하거나 영상 배열이 동일한 프레임은 건너뛴다.
- timeout_s 기본 0.20초. 이 값을 넘긴 프레임은 명령을 보내지 않는다. 모터 모드에서는 첫 프레임의 양의 속도 명령을 건너뛰고 다음 추적 프레임을 확인한다.
- 별도 multiprocessing spawn 프로세스가 모터를 소유하며 IPC로 받은 timestamp, v, ω의 유효성을 검사한다. 명령 만료, pipe 종료, 오류 시 robot.stop()을 호출하도록 구성했다.
- 경로 소실·추적 실패·종료 시 구동 명령을 중단하고 자동으로 재출발하지 않는다. 모터 연결을 정리한 다음 최종 지도와 결과 이미지를 저장한다.
- OS 전체 정지, watchdog 프로세스 자체 중단, 모터 드라이버 응답 불능에는 소프트웨어 정지가 보장되지 않는다. 물리적 정지 수단과 장치 단위 시험이 필요하다.

## 9. 핵심 문제와 해결 절차

### 9.1 P0 — 카메라 보정 ROI가 지나치게 작음

현재 [jetank/configs/bev_calibration.json](jetank/configs/bev_calibration.json).

| 항목 | 저장소 값 |
| --- | ---: |
| 카메라 출력 | 320×240 |
| Near x | 0.588m |
| Far x | 0.813m |
| Half-width | 0.075m |
| 실제 관측 영역 | 전후 22.5cm × 좌우 15cm |
| Forward range | 1.0m |
| Lateral half-range | 0.3m |
| Resolution | 0.02m/cell |
| 지도 shape | 50×30 |

실측 픽셀 네 점은 (117,147), (156,146), (152,138), (123,139)이다.

~~~text
            전방 1.00m
          ┌─────────────────┐
          │     Unknown     │
    0.813 │      ┌───┐      │
          │      │ROI│      │ ← 폭 15cm
    0.588 │      └───┘      │
          │     Unknown     │
          │                 │
          │       AGV       │ ← 폭 약 20cm
          └────────●────────┘
                 (0,0)
~~~

현재 코드에서 전체 픽셀을 floor라고 가정하는 python run.py --check를 실제 재실행한 결과:

~~~text
All-floor geometry check: ('START_BLOCKED', 0.0, 0.0) visible cells: 103
~~~

**원인:** 시작 (0,0)과 near 사이 58.8cm가 미관측이다. 폭 15cm는 로봇 폭 20cm보다 좁고, Unknown 및 non-floor 팽창 반경 22cm를 양쪽에서 고려하면 주행 가능 공간이 남지 않는다. 또한 작은 ROI에서는 위치 추정용 특징점을 확보하기 어렵다.

이는 Segmentation accuracy나 A* 코드 오류로만 설명할 문제가 아니다. 정확히 네 점을 클릭했어도 충분한 폭과 범위를 보정하지 않으면 주행이 불가능하다. 기존 이미지에서 숫자로 지도 범위만 넓히거나 임의로 Free를 만들어서는 안 된다.

### 9.2 재보정 — 먼저 해야 할 실제 작업

1. 카메라 각도와 위치를 고정한다. 회전 중심 (좌우 궤도 사이)을 바닥에 표시하고 전방 +X, 왼쪽 +Y를 정한다.
2. 충분히 넓은 실측 사각형의 네 표식을 배치한다. 현재 기체 반경 및 팽창으로 직진에서도 대략 48cm 이상 관측 폭과 목표보다 22cm 이상 먼 관측 여유를 확보할 필요가 있다. 이는 현 알고리즘의 geometry 기준으로, 실제 안전거리를 대신하지 않는다.
3. 320×240 카메라 이미지에서 네 점이 모두 보이도록 한다. 보이지 않으면 카메라 배치나 표식 배치를 조절해 재촬영한다.
4. 로봇 회전 중심 기준으로 실제 near, far, half-width를 미터 단위로 측정한다.

~~~bash
# 컨테이너 / 저장소 루트
python3 jetank/camera/capture_calibration.py --output outputs/calibration/markers.jpg --warmup 3 --camera-color bgr
~~~

촬영 파일을 PC로 옮긴 후 OpenCV GUI에서 실행한다.

~~~bat
REM 아래 수치는 보정 형상 예시이며 반드시 실측한 거리로 교체할 것
python -m tools.calibrate_bev --image markers.jpg --near 0.16 --far 1.12 --half-width 0.40 --forward-range 1.20 --lateral-range 0.80 --resolution 0.02 --output jetank/configs/bev_calibration.json
~~~

클릭 순서: near-left → near-right → far-right → far-left → Enter. R은 reset, Esc는 취소.

near, far, half-width는 네 점의 물리적 좌표이다. forward-range와 lateral-range는 출력 지도 범위이지 실측/관측 범위를 늘려주는 설정이 아니다.

**독립 검증:** 네 점 자체의 reprojection residual은 정확한 측정을 보장하지 않는다. 별도 근·중·원거리, 좌우 표식에서 실제 좌표를 재고, 헤더 없는 CSV에 u_px,v_px,x_forward_m,y_left_m 순서로 기록한다.

~~~bat
python jetank/check_projection.py points.csv --calibration jetank/configs/bev_calibration.json
~~~

검사 코드 기준 최대 오차 목표 5cm 이하. 카메라 장착각, 줌/화각, 출력 해상도가 바뀌면 재보정한다.

### 9.3 출발 사각지대 문제

전방 카메라는 가까운 기체 주변과 뒤쪽을 볼 수 없다. 후방 footprint와 Unknown 팽창으로 인해 넓은 보정만으로 출발 문제가 해소되지 않을 수 있다.

planning.json의 verified_clear_front_m, verified_clear_half_width_m는 기본 0이다. 두 값은 실제로 확인한 영역에 한해 Unknown을 Free로 가정하는 시험용 설정이다. non-floor는 유지한다. 로컬에서 해당 구역은 로봇과 함께 이동하고, 전역 누적 지도에는 첫 프레임에만 출발 주변을 반영한다.

- 단지 PATH_FOUND를 출력하기 위해 이 값을 높이지 않는다.
- 전체 실험 중 해당 영역이 비어 있음을 독립적으로 보장할 수 있는 제한된 코스에서만 운영자가 설정할 수 있다.
- 전방 값은 관측 시작 위치를 넘지 않고 lookahead와 목표 거리보다 짧아야 한다.
- 사각지대를 확인할 방법이 없으면 실제 모터를 켜지 않고 카메라 배치/광각/근접 감지 개선을 검토한다.
- all-floor 검사는 geometry만 평가한다. PATH_FOUND는 실제 장애물이 없다는 인증이 아니다.

~~~bat
python run.py --check
~~~

기존 설정과 달리 새 보정 및 실측 clearance 검증을 마친 후 이 명령에서 정상 경로를 확인해야 한다.

### 9.4 P0 — 위치 추정의 실기 검증

바닥 텍스처가 부족하면 FloorMotion이 10개 이상 특징점 및 분포 기준을 충족하지 못한다. 진동, 반사, 연속 프레임의 큰 변화도 영향을 준다.

**해결:** 모터 없이 수동으로 0.5m/1m의 거리와 각도 회전을 반복해 실제 표식 대비 추정 x/y/yaw 오차 및 TRACKING_LOST 비율을 측정한다. inlier 수, 비율, scale, motion, 누적 pose를 기록하는 로그를 추가한다. 단순히 RANSAC 기준을 완화해 잘못된 이동을 강제로 인정하지 않는다.

### 9.5 P0 — 실물 모터 API 및 설정 미확정

control.json의 track_m, 좌우 command_per_mps는 null, hardware_verified는 false이다.

- 코드의 API는 jetbot.Robot.instance(), set_motors(left,right), stop()이다. 기존 servoInt.py의 통신 포트 초기화 성공은 실제 궤도 제어 확인이 아니다.
- 실물 모터 드라이버/제어기와 Robot API가 맞는지 팀 장치 담당자가 확인해야 한다. 불일치하면 motor_controller.py의 장치별 adapter를 구현한다.
- 기체를 고정하고 궤도를 안전하게 띄운 상태에서 제조사 및 팀의 검증된 모터 시험 절차로 좌우 채널, 전진 부호, 정지 응답을 확인한다.
- track_m은 좌우 궤도 중심 간격(m), 각 command_per_mps는 저속 구간의 부호 있는 출력 명령/실측 속도(m/s). 실제 gain 및 낮은 속도에서의 응답을 측정한다.
- 물리적 전원 차단 수단을 준비하고 영상 중단·추론 지연·통신 종료·프로그램 종료에서 실제 정지 여부를 확인한다.
- 모의 시험 gain 및 임의의 예시 값을 실물 설정에 복사하지 않는다. hardware_verified를 단순히 true로 바꿔 잠금을 해제하지 않는다.

### 9.6 P1 — 실시간성과 자원 검증

Nano 4GB에서는 GPU 추론 외에 전역 map dilation, A*, Optical Flow, 시각화도 지연에 기여한다. 현재 최종 앱은 fps, 추론, plan, 수신 후 loop 시간, peak_ms를 출력하지만 stage별 p95/p99 및 메모리 로그는 추가해야 한다.

실측 병목을 확인한 뒤 버퍼 재사용, 처리 ROI 최적화, 조건부 재계획, 프리뷰·저장 빈도 조절을 적용한다. 오래된 명령을 허용하도록 timeout을 임의로 늘리지 않는다.

## 10. 실행 및 결과 확인

run.py는 저장소 루트에서 사용한다. PC에서는 python, Jetson 컨테이너에서는 python3을 사용한다.

### 10.1 PC 모의 환경

~~~bat
python run.py
python jetank/test_autonomous.py -v
python run.py --check
~~~

첫 두 명령은 장치·학습 가중치 없이 동작한다. --check는 현재 실기 보정 JSON을 이용한 all-floor 검사이므로 기존 상태에서 exit code 1, START_BLOCKED가 예상된다. outputs/demo/bev.png와 map.npz는 합성 실험 결과로 실기 지도에 사용하지 않는다.

### 10.2 PC ONNX 재생 / 실제 영상 입력

~~~bat
python run.py --video floor.jpg --onnx outputs/lraspp_floor_jetank_opset11.onnx --start 0 0 --yaw 0 --output outputs/replay_image
python run.py --video floor.mp4 --start 0 0 --yaw 0 --show --output outputs/replay
python run.py --video floor.mp4 --start 0 0 --yaw 0 --end 0.70 0 --show --output outputs/route
~~~

OpenCV DNN을 사용한다. 입력의 카메라 장착·화각과 320×240 크기가 보정과 일치해야 한다. 연속된 시간순 영상이 아니면 위치 추정을 검증할 수 없다. 단일 JPG는 인지/BEV만 확인 가능하다. GUI가 없는 환경에서는 --show를 생략한다.

### 10.3 실기 BEV 및 로컬 경로 단독 진단

~~~bash
cd jetank
python3 bev_app.py --engine models/lraspp_floor_jetank_fp16.engine --calibration configs/bev_calibration.json --output outputs/bev --max-frames 240 --save-every 60
find outputs/bev -name '*_bev_grid.npy'
~~~

~~~bash
# 실제 파일명 및 실측 기체·목표 값에 맞춰 변경
python3 test_planning.py --bev outputs/bev/frame_000060_bev_grid.npy --robot-width 0.20 --robot-length 0.25 --safety-margin 0.03 --start-x 0.0 --start-y 0.0 --goal-x 0.75 --goal-y 0.0
~~~

산출물: outputs/planning/planning.png, costmap.npy, path.npy, path_world.npy, result.json. 단독 스크립트의 footprint/clearance 처리와 최종 통합 앱의 전역 지도 동작은 완전히 같은 것이 아니다.

이전 bev_app.py는 포트 8088, planning_app.py는 포트 8089 MJPEG 결과를 제공한다. 경로 계획 진단에서 파일 polling 및 mtime 검사를 하는 planning_app.py는 실제 제어용이 아니다. 웹 접속 문제가 있으면 PNG와 NPY 저장 결과로 확인한다.

### 10.4 Jetson 누적 지도 작성(모터 없음)

~~~bash
# 저장소 루트
python3 run.py --check
python3 run.py --live --start 0 0 --yaw 0 --seconds 60 --output outputs/room
~~~

--end 생략 시 MAPPING 모드이다. 재보정 및 측위 검증 후 출입이 통제된 코스를 감독하에 수동으로 관측한다. 처리된 프레임이 있으면 종료 후 map.npz와 bev.png가 저장된다. tracking loss로 중단된 지도 및 가상 지도는 실제 주행 지도로 사용하지 않는다.

### 10.5 Jetson 고정 목표 Dry-run(모터 없음)

~~~bash
python3 run.py --live --map outputs/room/map.npz --start 0 0 --yaw 0 --end 0.70 0 --seconds 20 --output outputs/check
~~~

실제 저장 지도에 맞춰 시작 위치, 방위, 목적지를 변경한다. PATH_FOUND와 v, w는 계산값이므로 기체가 움직이지 않는 것이 정상이다. --live와 --video는 모터를 사용하지 않는다.

### 10.6 실제 구동 모드 — 현 상태에서는 활성화하지 않음

--drive는 --start X Y, --end X Y를 요구하고 설정 검증 및 all-floor 검사를 통과해야 한다. [장치 검증 절차](jetank/README.md)와 9장 기준을 완료한 하드웨어 담당자가 실제 구동으로 넘어간다. 먼저 궤도를 안전하게 띄운 상태에서 실제 정지를 확인한다. 프로그램 종료나 경로 계산 성공만으로 실기 안전을 확정하지 않는다.

### 10.7 결과 파일

| 파일 | 의미 |
| --- | --- |
| outputs/demo/bev.png | 합성 시나리오 패널 |
| jetank/outputs/segmentation/*_panel.jpg | RGB + mask + overlay |
| jetank/outputs/bev/*_bev.png | Local BEV |
| jetank/outputs/bev/*_bev_grid.npy | 계산용 0/128/255 grid |
| jetank/outputs/planning/planning.png | 로컬 costmap과 경로 |
| outputs/room/map.npz | 누적 grid, center, resolution, xy, yaw_deg |
| outputs/check/bev.png | 카메라, Local BEV, Global Costmap 및 경로 |

최종 패널에서 좌측 상단 카메라/overlay, 좌측 하단 Local BEV, 우측 누적 costmap을 확인한다. 파란 점은 시작, 빨간 점은 목적지, 흰 화살표는 현재 추정 자세, 하늘색 선은 계획 경로, 분홍색 선은 추정 이동 기록이다.

~~~bash
# Jetson 호스트: /workspace/AD 배포 예
sudo docker cp jetbot_jupyter:/workspace/AD/outputs/check /home/jetbot/nav_check
sudo chown -R jetbot:jetbot /home/jetbot/nav_check
~~~

~~~bat
REM PC CMD
scp -r jetbot@192.168.0.2:/home/jetbot/nav_check outputs\nav_check
~~~

## 11. 설정 및 좌표계

- 로봇 회전 중심 (0,0), +X 전방, +Y 왼쪽, 각도 반시계 양수.
- Local grid F=전방 길이, L=측면 반폭, r=해상도. H=F/r, W=2L/r.
- row = H - 1 - floor(x/r), col = floor((L-y)/r).
- 셀 중심: x=(H-1-row+0.5)×r, y=L-(col+0.5)×r.
- Global grid에서도 전역 +X 및 +Y 방향으로 행·열이 감소한다. --yaw 0은 지도 위쪽 +X, --yaw 90은 왼쪽 +Y.

| 설정 파일 / 인자 | 현재 값 | 의미 |
| --- | --- | --- |
| bev_calibration.json / image_width,height | 320,240 | 보정하는 이미지 규격 |
| homography_image_to_ground_xy | 3×3 | 픽셀→로컬 미터 좌표 |
| pixel_corners/world_corners_m | 네 점씩 | 물리적 대응점 |
| resolution_m_per_cell | 0.02 | grid 간격 |
| forward_range_m / lateral_half_range_m | 1.0 / 0.3 | 지도 범위 |
| planning.json / robot_width_m,robot_length_m | 0.20,0.25 | footprint 근사, 실측 필요 |
| safety_margin_m | 0.03 | 팽창 여유 |
| start_x_m,start_y_m / goal_x_m,goal_y_m | (0,0)/(0.75,0) | 로컬 검사 목표 |
| verified_clear_front_m / verified_clear_half_width_m | 0 / 0 | 통제된 시험에서만 검증 후 사용 |
| adaptive_goal | false | 로컬 플래너의 목표 row 대체 후보, 전역 목표 미변경 |
| planning_hz / max_bev_age_sec | 5 / 2.0 | 이전 파일 기반 planning_app 전용 |
| control.json / lookahead_m | 0.30 | 추종 거리 |
| speed_mps | 0.06 | 계산 기준 속도(실측값 아님) |
| track_m | null | 실제 궤도 중심 간격 |
| left_command_per_mps / right_command_per_mps | null / null | 장치별 실측 gain |
| max_output | 0.20 | 정규화 최대 모터 출력 |
| timeout_s | 0.20 | 명령 만료 시간 |
| hardware_verified | false | 실기 검증 gate |

| run.py 인자 | 기능 |
| --- | --- |
| 인자 없음 | synthetic 데모 |
| --check | all-floor local geometry 검사 |
| --masks DIR | 0/1 PNG mask로 로컬 계획 및 제어 판단 |
| --video FILE | PC 이미지/영상 ONNX 재생 |
| --live | 실제 카메라 dry-run |
| --drive | 모터 가동 모드(실기 검증 전 사용하지 않음) |
| --start X Y | 초기 전역 좌표(m) |
| --end X Y | 고정 전역 목표(m), 생략 시 mapping |
| --yaw DEG | 초기 방위각 |
| --map FILE | 저장 지도 로드, 실제 초기 자세 및 start 입력 필요 |
| --engine / --onnx / --calibration | 해당 파일 경로 지정 |
| --seconds | 라이브 실행 시간, 기본 10초, 0초과~300초 |
| --show | OpenCV GUI |
| --output DIR | 결과 저장 폴더 |

planning.json의 로컬 goal과 전역 모드의 --end는 별개이다. --check에는 start/end/map/show 인자를 결합하지 않는다.

## 12. 트러블슈팅

### 12.1 런타임 상태

| 상태 | 의미 / 해결 |
| --- | --- |
| PATH_FOUND | 통과 가능한 계획 및 추종 원호. 실제 안전 보장은 아님 |
| MAPPING | 목표 없이 누적 지도 작성 |
| START_BLOCKED | 시작이 Unknown/팽창/non-floor. 사각지대, 보정, 로봇 크기 확인 |
| GOAL_OUT_OF_BOUNDS | 로컬 목표가 지도 밖. 범위 내 실측 목표로 변경 |
| GOAL_BLOCKED | 목표 주변 관측 범위 및 팽창 여유 부족 |
| GOAL_UNKNOWN | 전역 목표 미관측. 수동 mapping에서 목적지 주변 관측 |
| NO_PATH | 연결된 Free 경로 없음 |
| TRACKING_LOST | 특징점/정합 실패, 실제 위치·방향에서 다시 시작 |
| OUT_OF_MAP | 전역 지도 경계 이탈 또는 drift, 새 지도 작성 검토 |
| ARC_BLOCKED | 추종 원호가 차단됨 |
| LOCAL_BLOCKED | 전역 경로가 있으나 현재 관측 기준 원호가 차단 |
| STALE / CAMERA_STALE / CAMERA_TIMEOUT | 입력 또는 처리 지연, 프레임 중단. 카메라·GPU·CPU 점검 |
| ARRIVED | 추정 위치 기준 목표 반경 8cm 이내. 실제 도착·정지 별도 검증 |

### 12.2 이전 개발 과정 오류

| 오류 | 원인 및 대응 방향 |
| --- | --- |
| No module named data/models | 저장소 루트에서 python -m tools.파일명 사용 |
| planning.astar; planning is not a package | jetank/planning.py와 루트 planning 충돌; path_planning.astar 사용 |
| No module named jetbot/torch | 호스트에서 실행했을 가능성; jetbot_jupyter 컨테이너 확인 |
| SyntaxError at flush=True | Python 2 실행 가능성; python3 사용 |
| VS Code Remote-SSH LinuxPrereqs | Ubuntu 18.04 glibc/libstdc++ 부족; 일반 SSH/SCP/Git 또는 호환 도구 사용 |
| Docker socket Permission denied | 호스트에서 권한 있는 계정으로 sudo docker |
| scp Permission denied | 사용자 홈으로 전송, 필요 파일만 올바른 권한으로 이동 |
| TLS x509 / Git SSL | date -u, timedatectl, CA 인증서 및 네트워크 점검. SSL 검증 비활성화 금지 |
| Registry DNS timeout / wlan0 IPv4 없음 | ip -br addr, ip route, DHCP/연결/DNS부터 확인 |
| SD카드 부족 | APP partition 크기 확인. 백업 및 장치 확인 없이 파티션 변경 금지 |
| GPU is lost / WHEA 17 / nvlddmkm 153 | PCIe·드라이버·전원·장착 문제 가능성(원인 미확정), 장치 진단 및 정상 GPU에서 학습 |
| TensorRT parsing failed / .onnx.data 누락 | opset11, legacy exporter, external_data=False로 다시 export |
| Mask pair 0 | 최신 --dataset, train/valid, 동일 stem의 _mask.png 검증 |
| Preview EXTS import 실패 | IMAGE_EXTS as EXTS로 변경 |
| Web MJPEG 미표시 | 컨테이너 포트/마운트 확인 후 저장 PNG를 SCP로 확인 |
| 보정 성공했는데 NO_PATH | 실측 4점이 맞아도 관측 폭 및 시작 사각지대가 부족(9장) |

## 13. 검증 및 KPI

### 13.1 현재 코드의 테스트 재실행

기준 커밋의 65개 Python 파일을 syntax compile로 검사하고 독립 실행 환경(Python 3.12.16, NumPy 2.3.5, OpenCV 5.1.0 headless)에서 모의 데모/14개 test를 재실행했다. 모든 의존성 및 실제 Jetson/학습 환경까지 검증한 것은 아니다.

~~~text
SIMULATION | synthetic masks and geometry | motors disabled
forward  PATH_FOUND     v=0.060 w=+0.000 L=0.120 R=0.120
left     PATH_FOUND     v=0.033 w=+0.092 L=0.050 R=0.081
right    PATH_FOUND     v=0.031 w=-0.097 L=0.078 R=0.045
blocked  NO_PATH        v=0.000 w=+0.000 L=0.000 R=0.000
Synthetic camera replay: ARRIVED [approximately 0.62, 0.0]
Ran 14 tests ... OK
All-floor geometry check: ('START_BLOCKED', 0.0, 0.0) visible cells: 103
~~~

합성 목표는 (0.70,0), 영상은 미리 정해진 2cm/frame 이동을 재생한다. 허용 반경 8cm로 ARRIVED를 판정한다. 계산한 좌우 모터 값은 합성용 gain이다.

| 테스트 그룹 | 테스트 이름 | 결과 |
| --- | --- | --- |
| 직진/좌·우회전 | test_forward, test_turns | PASS |
| 사각지대, floor 소실, 연결 및 목표 | test_no_clearance, test_lost_floor, test_disconnected, test_goal | PASS |
| 원호 및 설정 검사 | test_arc, test_invalid | PASS |
| 감시/만료, 소실 시 mock stop, 연결 종료 | test_watchdog_elapsed, test_full_loop_stops_on_lost_floor, test_motor_disconnect, test_timeout | PASS |
| 전역 위치, 지도 복원 및 추적 실패 | test_global_tracking, test_saved_map | PASS |

실제 모터를 제어한 시험이 아니며 mock stop 호출 성공은 물리적 정지거리 검증 결과가 아니다.

### 13.2 실기 시험 계획

| ID | 시나리오 | 확인할 항목 |
| --- | --- | --- |
| T01 | 넓은 보정 ROI 및 독립 표식 | 좌표 오차, Free 폭, all-floor 검사 |
| T02 | 실제 영상 dry-run | 오분류, 특징점 수, 명령 및 상태 |
| T03 | 수동 0.5m/1m 직진·회전 | x/y/yaw 오차, tracking loss 및 drift |
| T04 | 궤도를 안전하게 고정/띄운 상태 | 채널·방향·gain·비상 정지 |
| T05 | 카메라 단절, 추론 지연, 프로그램/통신 종료 | 실제 모터 명령 차단 및 물리적 정지 |
| T06 | 폐쇄된 저속 단거리 시험 | 실제 목표 도착, 오차 및 정지 |
| T07 | 곡선 및 정적 모형 | 추종 오차, 최소 여유, 차단 상태 |
| T08 | 연결 끊김, 미관측 목표 | 명령 0, 자동 재출발 없음 |
| T09 | 조명 변화, 반사, 바닥 특징 부족 | false-free, tracking loss 및 정지 |
| T10 | 60초 이상 지도 작성 dry-run | FPS, P95/P99, CPU/GPU/RAM, 온도 |

시험은 안전 조건 충족 후 담당자가 승인한다. 장애물 시험은 사람과의 상호작용 대신 저위험 모형을 충분한 간격에 배치하고 초기에 모터를 물리적으로 움직이지 않는 상태에서 검증한다.

### 13.3 KPI: 아직 달성하지 않은 목표와 실제 측정 구분

| KPI | 목표 또는 기준 | 측정 방법 |
| --- | --- | --- |
| Validation Floor IoU | 기존 0.9693 (보고값) | 독립 holdout에도 재평가 |
| False-free | 감소, 기준 실험 후 목표 설정 | FP/(FP+TN), 실패 장면 별 분석 |
| 투영 오차 | 최대 5cm 이하 | 보정에 쓰지 않은 실측점 |
| 위치 추정 오차 | 실제 x/y/yaw와 비교, 기준 수립 | 표식 기반 오차/m, 반복 측정 |
| 신규 프레임 처리 | 10FPS 이상 목표 | steady-state unique frame |
| 수신→명령 지연 | 100ms 이하 목표 | P50/P95/P99/max, ACK 계측 추가 |
| 입력 단절→정지 명령 | 250ms 이내 목표 | 실제 제어·감시기 계측 |
| 정지거리 | 미측정, 실측 후 허용 한계 설정 | 저속 실기 정지거리 |
| 도착 accuracy | 추정 반경 8cm, 실물 오차 별도 | 실측 최종 위치 |
| 주행 성공률/충돌 | 실측 성공 횟수/시도 횟수, 시험 충돌 0 목표 | 실패·중단 포함, 시험 수와 환경 기록 |
| 메모리 | OOM 및 과도한 SWAP 없이 동작 | RAM, SWAP, 온도, GPU/CPU 사용률 |

~~~bash
# Jetson 호스트에서 별도 모니터링
tegrastats --interval 1000
free -h
sudo docker stats --no-stream
~~~

현재 loop 시간은 카메라 **수신 이후**를 기준으로 하므로 센서 노출→수신까지의 지연은 포함하지 않는다. 이전 분할 처리 41~42ms를 전체 자율주행 latency로 주장하지 않는다. 최종 성능은 실제 장치·모델·보정·코드 버전을 고정한 로그 및 반복 실험으로 측정해야 한다.

## 14. 남은 작업 체크리스트

### P0 — 실기 진행을 막는 문제

- [ ] 이전 fine-tuned best.pth, ONNX, engine, 데이터와 split manifest, history 확보
- [ ] 공개 Roboflow API 키 폐기 및 환경변수 방식 수정
- [ ] 보정용 표식 설치 및 이미지 촬영
- [ ] 넓은 ROI Homography 작성, 독립 좌표 검증
- [ ] 로봇 width/length 실측 및 시작/회전 사각지대 검토
- [ ] all-floor geometry에서 PATH_FOUND 확인
- [ ] 실제 Jetson에서 camera→TRT→BEV→계획 dry-run
- [ ] 수동 이동으로 visual odometry 및 누적 지도 검증
- [ ] 모터 SDK/인터페이스, 좌우 채널·gain·track_m 실측, 물리적 비상 정지 확보

### P1 — 실기 통합과 정량 평가

- [ ] 궤도를 안전하게 띄운 상태에서 프레임 중단/추론 지연/프로그램 종료/통신 이상 정지 시험
- [ ] 폐쇄 코스의 저속 직진 → 안전한 곡선 → 목표 도착 → 통과 불가 조건 순서 검증
- [ ] 실제 자세 오차, 주행 성공률, 정지 시간/거리, 충돌 여부를 측정
- [ ] 수신/추론/BEV/VO/계획/ACK timestamp와 상태의 CSV 로깅
- [ ] P95/P99/max latency, FPS, 메모리, 온도 계측
- [ ] 동일 시나리오의 반복 검증, 실패 분석 및 시연 영상 정리

### P2 — 고도화

- [ ] map cell별 timestamp/confidence 및 stale evidence 처리
- [ ] false-free 및 약한 조명/반사 테스트, uncertainty 기반 정책
- [ ] odometry drift 감소 및 위치 품질 로깅
- [ ] 계획 병목 개선, feedback 제어 검토
- [ ] 독립 근접 감지 및 모터 드라이버 수준 watchdog

**인수인계 완료 기준:** 새 팀원이 깨끗한 PC 환경에서 모의 앱을 재현하고, Jetson에서 모델을 배포하며, 실측 보정과 지도·위치 검증을 수행하고 실패 원인을 설명할 수 있어야 한다. 실제 자율주행 완료는 반복된 실물 도착·정지 결과를 확보한 다음에 선언한다.

## 15. 기술적 한계와 확장 방향

### 15.1 기존 ScanNet 실험 경로

ADE20K는 이 프로젝트의 데이터에서 정확한 이미지별 카메라 높이와 metric depth, camera pose가 확보되지 않았기 때문에 추정 카메라만으로 정확한 BEV 검증을 하기 어려웠다. 실제 JETANK 미확보 기간에는 ScanNet의 RGB-D, intrinsic/extrinsic, 프레임별 pose를 이용하여 3D 역투영, 바닥 plane, 높이 기반 costmap, 전역 좌표 정합, A*를 확인했다.

단일 scene의 .sens 파일을 이용 조건에 맞게 확보했다면 아래 방식으로 재현한다. 20장은 원본 scene 전체가 아닌 추출 설정에 의한 수이다.

~~~bat
python -m data_preprocess.prepare_scannet --sens datasets/ScanNet/scene0000_00.sens --count 20 --stride 30
python -m tools.visualize_scannet_bev --scene_dir datasets/ScanNet/scene0000_00 --device cuda --count 10
python -m tools.build_costmap --scene_dir datasets/ScanNet/scene0000_00 --device cuda --count 10
python -m tools.build_global_map --scene_dir datasets/ScanNet/scene0000_00 --device cuda --count 20
python -m tools.plan_global_path --map_dir outputs/evaluation/scannet_global_map/scene0000_00
~~~

ScanNet은 depth와 pose를 사용한 **오프라인 검증**이다. 해당 결과를 실제 단안 JETANK의 성과로 혼동하지 않는다. ADE20K용 tools/visualize_bev.py는 GeoCalib 추가 의존성이 필요한 과거 카메라 추정 실험이다.

### 15.2 현 방식의 한계

| 한계 | 개선 |
| --- | --- |
| 단안 이미지의 높이·거리 및 occlusion 불확실성 | 독립 거리 센서, 실제 metric depth 검증 |
| 시야 밖 공간 및 카메라 근접 사각지대 | 카메라 재배치, 근접 감지, 추가 센서 |
| Floor segmentation false-free | hard example 및 독립 검증 데이터, calibrated uncertainty |
| Visual Odometry drift | encoder/IMU, EKF, fiducial 또는 SLAM |
| 과거 관측 유지, 최신 값 덮어쓰기 | 시간·신뢰도 기반 map update, 동적 영역 decay |
| A*의 곡률 제약 부재 | 실제 차량 제약에 맞는 Hybrid A* 또는 trajectory optimization |
| 저속 개방루프 모터 모델 | 실제 속도 피드백과 gain 보정 |
| 소프트웨어 watchdog의 한계 | 드라이버/하드웨어 감시 및 비상 전원 차단 |
| 실시간 요구 충족 미확인 | 실제 시스템 지연 및 메모리 프로파일링 |

### 15.3 후속 확장(현 버전 미구현)

1. LiDAR 도입: 카메라의 의미론적 바닥 인지와 LiDAR의 점유 관측을 동일 base frame에서 결합. marking/clearing과 센서 calibration, timestamp 검증.
2. Adaptive Fusion: 강한 조명, 카메라 가림, LiDAR scan 누락 등 품질 저하 상황에서 confidence/age/valid ratio에 따른 융합 변경과 주행 제한.
3. ROS 2/Nav2: 카메라, 인지, localization, mapping, planning, control 모듈을 노드화하고 TF, QoS, rosbag 및 watchdog 검토. Nano의 구형 OS 제약과 지원할 플랫폼부터 결정.
4. Data Flywheel: false-free, 센서 판단 불일치, tracking loss, 재계획, 급정지 이벤트 전후 로그를 수집해 학습 및 회귀 검증에 활용.

---

**결론:** 인지·측위·지도·경로·제어의 소프트웨어 통합과 모의 검증까지 완료했다. 지금 가장 중요한 것은 새 AI 모델이나 LiDAR가 아니라 현재 15cm 보정 ROI와 사각지대를 해결하고, 실물 위치·모터·정지를 검증한 뒤 제한된 환경에서 폐루프 주행 결과를 기록하는 일이다.
