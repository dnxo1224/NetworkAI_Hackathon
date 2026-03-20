# Network AI Hackathon 2025

ETRI 주최 네트워크 데이터 기반 AI 해커톤 프로젝트. 네트워크 트래픽 시계열 데이터를 활용한 **회귀(Task1)** 및 **분류(Task2)** 문제를 딥러닝으로 해결합니다.

## 프로젝트 구조

```
.
├── Task1/                          # 트래픽 피크 볼륨 예측 (회귀)
│   ├── train.py                    # TCN 학습 파이프라인
│   ├── load_model.py               # 모델 로드 및 테스트 평가
│   ├── Model.py                    # TimesNet 아키텍처
│   ├── pkl_read.py                 # pickle 데이터 확인
│   ├── task.ipynb                  # 실험 노트북
│   ├── layers/
│   │   ├── Embed.py                # DataEmbedding 레이어
│   │   └── Conv_Blocks.py          # Inception Block V1
│   ├── model/
│   │   ├── lstm_model.py           # LSTM 모델 정의
│   │   ├── *_meta.json             # 모델별 하이퍼파라미터 메타데이터
│   │   ├── *.pth                   # 학습된 가중치 (git 미포함)
│   │   └── *.pkl                   # scaler 객체 (git 미포함)
│   └── task1_data/                 # 데이터셋 (git 미포함)
└── Task2/                          # 트래픽 플로우 분류 (멀티태스크)
    ├── train.py                    # Multi-Task LSTM 학습 파이프라인
    ├── task.ipynb                  # 실험 노트북
    ├── model/
    │   ├── *_meta.json             # 모델 메타데이터
    │   └── *.pth                   # 학습된 가중치 (git 미포함)
    └── task2_data/                 # 데이터셋 (git 미포함)
```

## Task 1 - 트래픽 피크 볼륨 예측

시계열 네트워크 트래픽 데이터(27개 피처)로부터 `peak_volume`을 예측하는 회귀 문제입니다.

### 입력 피처 (27차원)

패킷 카운트 (`fwd_pkt_count`, `bwd_pkt_count`, `fwd_tcp_pkt_count`, ...), TCP 플래그 카운트 (`fwd_tcp_flags_ack_count`, `bwd_tcp_flags_syn_count`, ...), TCP 윈도우 사이즈 (`fwd_tcp_window_size_avg`, `bwd_tcp_window_size_max`, ...), 트래픽 볼륨 등

### 모델 아키텍처

| 모델 | 시퀀스 길이 | 핵심 구조 | 하이퍼파라미터 |
|------|-----------|----------|-------------|
| **LSTM** | 100 | 2-Layer FC Head | hidden=128, layers=1, dropout=0.2 |
| **TCN** | 100 | Dilated Causal Conv + Residual | channels=[64,64,64], kernel=3, dilation=2^i |
| **TimesNet** | 100 | FFT Period Detection + 2D Inception Conv | d_model=64, d_ff=128, top_k=5, e_layers=2 |

### 학습 설정

- **전처리**: `StandardScaler`로 입력/출력 각각 정규화
- **데이터 분할**: 80/20 시계열 순서 유지 split
- **Optimizer**: Adam (lr=1e-3)
- **Loss**: MSELoss
- **평가 지표**: MAE, MSE
- **Framework**: PyTorch Lightning (auto accelerator)

### TCN 구조 상세

```
Input (batch, seq_len, features)
  → transpose → (batch, features, seq_len)
  → TemporalBlock x3 (dilation: 1, 2, 4)
      ├─ Conv1d → ReLU → Dropout
      ├─ Conv1d → ReLU → Dropout
      └─ Residual Connection (1x1 Conv downsample)
  → transpose → Linear → Output (batch, 1)
```

### TimesNet 구조 상세

```
Input (batch, seq_len, features)
  → Instance Normalization (mean/std)
  → DataEmbedding → Linear(seq_len → seq_len+pred_len)
  → TimesBlock x2:
      ├─ FFT → Top-K 주기 탐지
      ├─ Reshape to 2D (period × freq)
      ├─ Inception Conv2D (multi-kernel)
      └─ Softmax 가중합 + Residual
  → Projection → Denormalization → Output
```

## Task 2 - 트래픽 플로우 분류

패킷 레벨 데이터(19개 피처)로부터 `duration_class`와 `volume_class`를 동시에 분류하는 **멀티태스크 분류** 문제입니다.

### 입력 피처 (19차원)

| 카테고리 | 피처 |
|---------|------|
| IP 헤더 | `protocol`, `ip_len`, `ip_hdr_len`, `ip_tos`, `ip_ttl` |
| TCP 헤더 | `tcp_len`, `tcp_hdr_len`, `tcp_seq`, `tcp_ack`, `tcp_window_size` |
| TCP 플래그 | `tcp_flags_ns`, `tcp_flags_cwr`, `tcp_flags_ecn`, `tcp_flags_urg`, `tcp_flags_ack`, `tcp_flags_push`, `tcp_flags_reset`, `tcp_flags_syn`, `tcp_flags_fin` |

### 모델 아키텍처

```
Input (batch, 3, 19)  ← 3개 패킷 시퀀스
  → LSTM (hidden=64, layers=1)
  → last hidden state
  → head_duration: Linear(64 → 4)  ← duration_class (4-class)
  → head_volume:   Linear(64 → 4)  ← volume_class (4-class)

Loss = CrossEntropy(duration) + CrossEntropy(volume)
```

### 학습 설정

- **Batch Size**: 64
- **Optimizer**: Adam (lr=1e-3)
- **Loss**: CrossEntropyLoss (멀티태스크 합산)
- **Epochs**: 1
- **데이터**: 50K~600K 패킷 단위 pkl 파일 + flow 레이블

## 기술 스택

- **Python** 3.9
- **PyTorch** + **PyTorch Lightning**
- **scikit-learn** (StandardScaler, evaluation metrics)
- **pandas** / **numpy**

## 실행 방법

```bash
# Task1 - TCN 학습
cd Task1
python train.py

# Task1 - 학습된 LSTM 모델 평가
python load_model.py

# Task2 - Multi-Task LSTM 학습
cd Task2
python train.py
```
