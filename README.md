# 손글씨 숫자 인식 (MNIST)

MNIST 데이터셋으로 학습한 CNN 모델과 Tkinter 기반 손글씨 GUI 앱입니다.
캔버스에 숫자를 직접 그리면 모델이 실시간으로 예측합니다.

---

## 파일 구조

```
digit-num/
├── train.py            # CNN 모델 학습 스크립트
├── draw_predict.py     # 손글씨 GUI 앱
├── digit_model.keras   # 학습 완료된 모델 (바로 사용 가능)
└── train.csv.zip       # MNIST 학습 데이터
```

---

## 환경 설정

```bash
# 1. python3-tk 설치 (GUI용)
sudo apt install -y python3-tk

# 2. 가상환경 생성 및 패키지 설치
python3 -m venv .venv
.venv/bin/pip install tensorflow pandas pillow
```

---

## 실행 방법

### GUI 앱 바로 실행 (학습된 모델 사용)
```bash
.venv/bin/python3 draw_predict.py
```

### 모델 직접 학습 후 실행
```bash
# 학습 (digit_model.keras 생성됨)
.venv/bin/python3 train.py

# GUI 실행
.venv/bin/python3 draw_predict.py
```

---

## GUI 사용법

| 동작 | 설명 |
|------|------|
| 마우스 드래그 | 검은 캔버스에 흰색으로 숫자 그리기 |
| **Predict** 버튼 | 그린 숫자를 모델이 예측 |
| **Clear** 버튼 | 캔버스 초기화 |

예측 결과로 숫자(72pt)와 신뢰도(%)가 표시됩니다.

---

## 모델 구조

```
Input (28×28×1)
  └─ RandomRotation / RandomTranslation / RandomZoom  ← 데이터 증강
  └─ Conv2D(32, 3×3, relu) × 2
  └─ MaxPooling2D(2×2) + Dropout(0.25)
  └─ Conv2D(64, 3×3, relu) × 2
  └─ MaxPooling2D(2×2) + Dropout(0.25)
  └─ Flatten
  └─ Dense(128, relu) + Dropout(0.3)
  └─ Dense(10, softmax)            ← 0~9 분류
```

- Optimizer: Adam
- Loss: Sparse Categorical Crossentropy
- EarlyStopping: patience=5, restore_best_weights=True

---

## 전처리 방식 (MNIST 스타일)

GUI에서 그린 필기를 MNIST와 동일한 방식으로 전처리합니다.

```
280×280 캔버스
  → 바운딩박스 크롭 (숫자 영역만 추출)
  → 정사각형 패딩 (비율 유지)
  → 20×20 리사이즈
  → 28×28 중앙 배치
  → 픽셀값 /255 정규화
  → 모델 입력 (1, 28, 28, 1)
```

---

## 개발 환경

- Python 3.12
- TensorFlow 2.20.0
- NumPy 2.4.2
- Pillow 12.1.1
- WSLg (Ubuntu on Windows)
