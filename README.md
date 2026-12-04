# 과제 3 — 카메라 기반 자율주행 (PerspectiveNet + OdomSpine + Rollout MPC)

전방 RGB 카메라(`320×180`, 50Hz)와 차량 속도·조향각만으로 차선 주행, 동적 장애물(승용차·트럭·오토바이) 회피, 신호등 정지·출발을 수행하여 1바퀴(959m)를 완주하는 자율주행 시스템입니다.  
과제 원문 규정과 시뮬레이터 설명은 [`ASSIGNMENT_README.md`](ASSIGNMENT_README.md)에 있습니다.

---

## 1. 핵심 성능 요약

- **빠른 모드 (lock-step, 128개 시드 전수 평가)**:
  - **완주율: 128 / 128 (100%)** (`seed 1~24, 101~108, 201~216, 301~316, 401~432, 501~532`)
  - **총 충돌: 0회 (128/128 무충돌)** · **신호위반: 0회**
  - **평균 차선 유지율: 99.95%** · **평균 주행시간: 154.45초** (최대 197.32초 ≤ 제한 300초)
- **실시간 50Hz 모드 (`launch.py --headless`, 1워커)**:
  - 대표 고난도 시드 3개(`101, 411, 527`): **3/3 완주**, 신호위반 **0**, 평균 차선유지 **100.00%**, **2/3 무충돌** (`101`: 0, `411`: 0, `527`: 1)
  - 1프레임 평균 추론·제어 시간(`Seed 527` 기준): **평균 12.04ms / p95 12.53ms** (50Hz 예산 20ms 이내)
- **제출물 용량**: `tools/make_zip.py` 기준 **`submission.zip` 1.24 MiB** (제한 300 MiB 이하)

---

## 2. 처음 실행부터 제출까지 (단계별 가이드)

`launch.py`는 상위 폴더의 **`../assignment1/.venv`** 가상환경을 자동으로 찾아 실행합니다. 아래와 같이 `assignment1/`과 같은 부모 폴더 아래에 위치시키면 별도 환경 설정 없이 바로 동작합니다.

```text
car/                        (또는 aiad/)
├── assignment1/
│   └── .venv/              ← 과제 1·2에서 만든 Python 가상환경
└── <이 레포 폴더>/          ← git clone 후 이 이름으로 위치
    ├── launch.py
    ├── controller.py
    ├── perception.py
    ├── odom_spine.py
    ├── perspective_net.onnx
    ├── requirements.txt
    ├── env/
    └── tools/
```

### Step 1. 클론 및 기본 주행 확인

```powershell
# Windows PowerShell 기준 (macOS/Linux는 .venv/bin/python 사용)
cd car
git clone https://github.com/LseongJ/car.git car_mpc
cd car_mpc

# 1) 화면을 띄워서 실제 50Hz 주행 확인 (특정 맵: --seed 411)
..\assignment1\.venv\Scripts\python.exe launch.py
..\assignment1\.venv\Scripts\python.exe launch.py --seed 411

# 2) 화면 없이 빠르게 100스텝 IPC 통신 정상 여부 확인
..\assignment1\.venv\Scripts\python.exe launch.py --headless --max-steps 100
```

> `launch.py` 실행 시 `requirements.txt`(`numpy`, `onnxruntime`, `opencv-python==4.11.0.86`)와 로컬 시뮬레이터 패키지(`panda3d==1.10.16`, `opencv-python==4.11.0.86`)가 없으면 자동 설치됩니다.

### Step 2. 여러 시드 일괄 평가 (`tools/eval.py`)

`tools/` 아래 스크립트는 `.venv`의 Python으로 직접 실행합니다. 결과는 `output/eval/<시각>.csv`에 저장됩니다.

```powershell
# 빠른 lock-step 모드 (기본 1~12번 맵)
..\assignment1\.venv\Scripts\python.exe tools/eval.py --jobs 9

# 전체 세트 평가 (--suite: 24, 32, unseen16 또는 --seeds 직접 지정)
..\assignment1\.venv\Scripts\python.exe tools/eval.py --suite 32 --jobs 9
..\assignment1\.venv\Scripts\python.exe tools/eval.py --seeds 401 411 421 423 431 --jobs 5

# 실시간 50Hz 채점 동일 조건 검증 (launch.py 서브프로세스, 1워커 순차 실행)
..\assignment1\.venv\Scripts\python.exe tools/eval.py --realtime --seeds 101 411 527
```

- **주의**: `--realtime` 모드는 비동기 50Hz 벽시계 루프이므로 CPU 경합이 생기면 프레임 스킵이 발생합니다. 로컬에서는 1개씩 순차 실행해 정확히 확인하세요.

### Step 3. 제출용 ZIP 생성 (`tools/make_zip.py`)

```powershell
..\assignment1\.venv\Scripts\python.exe tools/make_zip.py
```

- `submission.zip`을 생성하며 **루트에 `launch.py`**가 들어가도록 묶습니다.
- 제출 필수 파일만 포함(`launch.py`, `requirements.txt`, `controller.py`, `perception.py`, `odom_spine.py`, `perspective_net.onnx`, `env/`)하고, `tools/`, `output/`, `__pycache__/`, `.git` 등은 자동 제외합니다.

---

## 3. 시스템 구조 및 파일 설명

```text
전방 RGB(320×180)
  └─▶ PerspectivePerception (perception.py + perspective_net.onnx, 1-thread ONNX Runtime)
        ├─ 6채널 원근 세그멘테이션 + IPM 역투영 → 도로 중심 다항식 + 도로 반폭
        ├─ CenterNet 3D + 종/횡 속도 헤드 → 차종·크기·위치·속도 검출
        └─ 정지선 BEV + 신호등 HSV ROI → 빨강/초록 상태 및 정지선 거리
              │
              ▼
      OdomSpineTracker (odom_spine.py)
        ├─ 50Hz 자전거 오도메트리 + 가시 road_x_k 결합 (-20m ~ +25m 로컬 도로 스파인)
        └─ 2D Frenet 칼만 필터(s, v_s, q, v_q) + 시야 밖 사각지대(blind spot) 영속 추적
              │
              ▼
      RolloutMPCDriver (controller.py)
        ├─ 후보 목표 (q_tgt × v_tgt) 궤적 동역학 롤아웃
        ├─ 2-서클 강체 충돌·스퀴즈·사각지대 코리더·횡가속도·도로 경계 비용 평가
        └─ Pure Pursuit + Stanley 조향 합성 → [목표 조향각(-30~30°), 목표 속도(0~100km/h)]
```

| 파일 | 역할 |
| :--- | :--- |
| `controller.py` | JSON/Base64 입출력, 웜업(`prev_f8` 포함), `RolloutMPCDriver` / `AutonomousDriver` 제어기 |
| `perception.py` | `PerspectivePerception` — ONNX 추론(시간적 링 버퍼 `prev_f8` 지원), IPM 도로 피팅, 3D 장애물·신호등 디코딩 |
| `odom_spine.py` | `LocalRoadSpine` + `OdomSpineTracker` — 커브·사각지대에서도 장애물 위치를 놓치지 않는 오도메트리 기반 추적기 |
| `perspective_net.onnx` | 경량 ONNX 비전 모델 (`1.85 MiB`, DAgger 포함 학습, `CPUExecutionProvider` 1스레드 구동) |
| `launch.py` | 과제 실행 진입점 (원본 실행 규약 유지) |
| `requirements.txt` | `numpy`, `onnxruntime`, `opencv-python==4.11.0.86` |
| `env/` | 로컬 시뮬레이터·카메라 렌더러 (원본 동일) |
| `tools/` | `eval.py` (일괄 평가), `make_zip.py` (제출 ZIP 생성) — 제출물에는 미포함 |

- **좌표계**:
  - `perception.py`: 카메라 기준 앞쪽 `y_fwd (+)`, 오른쪽 `x_right (+)` (카메라는 차체 중심보다 `+1.20m` 앞).
  - `odom_spine.py` / `controller.py`: 도로 중심선 Frenet `(s, q)` (`s`: 전방 호 길이, `q`: 도로 중심 대비 오른쪽 `+`).

---

## 4. 상세 검증 결과

### A. Lock-step 전수 검증 (`128/128` 시드, `eval_suite.py --workers 9 --threads 1`)

| 평가 세트 | 시드 범위 | 시드 수 | 완주 | 총 충돌 | 신호위반 | 평균 차선유지 | 평균 시간 (최대) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 기본/튜닝 세트 | `1..24, 101..108` | 32 | **32/32** | **0** | 0 | **99.99%** | 160.13s (191.02s) |
| └─ `1..12` | `1..12` | 12 | **12/12** | **0** | 0 | **100.00%** | 157.72s |
| └─ `13..24` | `13..24` | 12 | **12/12** | **0** | 0 | **99.97%** | 162.20s |
| └─ `101..108` | `101..108` | 8 | **8/8** | **0** | 0 | **99.99%** | 160.65s |
| 미공개 검증 1 | `201..216` | 16 | **16/16** | **0** | 0 | **99.96%** | 154.28s (192.78s) |
| 블라인드 검증 2 | `301..316` | 16 | **16/16** | **0** | 0 | **99.91%** | 151.04s (189.82s) |
| 외삽(OOS) 3 | `401..432` | 32 | **32/32** | **0** | 0 | **99.92%** | 150.19s (197.26s) |
| 외삽(OOS) 4 | `501..532` | 32 | **32/32** | **0** | 0 | **99.97%** | 154.80s (197.32s) |
| **전체 합계** | **`1..532` (5개 세트)** | **128** | **128/128** | **0** | **0** | **99.95%** | **154.45s (197.32s)** |

### B. 실시간 50Hz 모드 & 처리 속도 (`launch.py --headless`, 1워커)

| 시드 | 종료 상태 | 진행률 | 차선유지 | 충돌 | 신호위반 | 주행시간 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `101` | finished | 100.00% | 100.00% | **0** | 0 | 174.88s |
| `411` | finished | 100.00% | 100.00% | **0** | 0 | 225.62s |
| `527` | finished | 100.00% | 100.00% | **1** | 0 | 145.90s |

- 1워커 lock-step 기준 프레임당 스텝 소요시간(`Seed 527`): **평균 12.04ms / p95 12.53ms** (`<= 20ms`).
- 참고: `Seed 527`은 lock-step에서는 무충돌이나, 실시간 비동기 50Hz 루프 특유의 제어 위상 지터로 인해 급커브 12m 대형 트럭 구간에서 1회 접촉이 남았습니다.

---

## 5. 주요 개선 내역 (0충돌 달성을 위한 일반화 보강)

1. **시간축 원근 인식 + DAgger (`PerspectiveNet`)**:
   - 현재 프레임과 80ms 전(`t-4`) 잠재 특징(`prev_f8` 링 버퍼)을 결합해 차량 상대 속도와 근거리 잘림(`y_fwd >= -3.5m`)까지 예측하며, `160×320` 크롭과 1스레드 ONNX Runtime으로 12ms대 추론을 달성했습니다.
2. **오도메트리 로컬 스파인 기반 사각지대 추적 (`OdomSpineTracker`)**:
   - 카메라 시야 밖 측면·후방에 들어온 차량을 삭제하지 않고 도로 스파인 `(s, q)` 위에서 칼만 예측으로 유지하며, 가시 커브 예측을 왜곡하던 `arc_ob` 이중 보정을 제거했습니다.
3. **급커브·진입 구간 은폐 오토바이 보호 (`sharp_c_m`, `st_rear_m`, `q175`, `bq`)**:
   - 급커브(`eff_curv >= 0.085`) 및 커브 진입 구간(`eff_curv < 0.085`)에서 추월 직후 시야에서 사라진 오토바이의 후방 회피 코리더(`c_lo = -11.5m / -4.5m`)가 끊기면서 조기 복귀 충돌하던 문제를 수정했습니다.
   - `blind_q_pad` 부스트를 실제 저속 은폐 오토바이(`v_ob_y < 1.85 m/s`)로 한정하고, 장기 정체 오토바이 유지(`max_persist = 750`)를 자차 차로 인접(`|q - q0| < 3.4m`) 트랙으로 제한해 원거리 고스트 간섭을 차단했습니다.
4. **초대형 차량 급커브 스윕 반경 보정 (`is_heavy`)**:
   - 길이 `9.7m` 이상 대형 트럭·버스가 광폭 커브(`hw >= 4.1m`)를 돌 때 차체 직선 현(chord)·요각(`|tx|`)으로 후방 코너가 바깥 차로로 밀려 나오는 물리적 스윕을 `curv_bulge`에 반영했습니다.
