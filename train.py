import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "digit_model.keras")

# 데이터 로드
print("데이터 로드 중...")
train_df = pd.read_csv(os.path.join(BASE_DIR, "train.csv.zip"))

# 특징/레이블 분리 (CNN용으로 28×28×1 형태로 reshape)
X = train_df.drop("label", axis=1).values.astype("float32") / 255.0
X = X.reshape(-1, 28, 28, 1)
y = train_df["label"].values

print(f"학습 데이터: {X.shape}, 레이블: {y.shape}")

# CNN 모델 정의
model = keras.Sequential([
    # 데이터 증강 (학습 시만 적용)
    keras.layers.RandomRotation(0.1),
    keras.layers.RandomTranslation(0.1, 0.1),
    keras.layers.RandomZoom(0.1),

    # CNN 블록 1
    keras.layers.Conv2D(32, 3, activation="relu", padding="same"),
    keras.layers.Conv2D(32, 3, activation="relu", padding="same"),
    keras.layers.MaxPooling2D(2),
    keras.layers.Dropout(0.25),

    # CNN 블록 2
    keras.layers.Conv2D(64, 3, activation="relu", padding="same"),
    keras.layers.Conv2D(64, 3, activation="relu", padding="same"),
    keras.layers.MaxPooling2D(2),
    keras.layers.Dropout(0.25),

    # 분류기
    keras.layers.Flatten(),
    keras.layers.Dense(128, activation="relu"),
    keras.layers.Dropout(0.3),
    keras.layers.Dense(10, activation="softmax"),
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

model.build(input_shape=(None, 28, 28, 1))
model.summary()

# 콜백 설정
early_stopping = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True,
)

# 학습
print("\n모델 학습 시작...")
history = model.fit(
    X, y,
    epochs=30,
    batch_size=64,
    validation_split=0.2,
    callbacks=[early_stopping],
)

# 결과 출력
val_acc = max(history.history["val_accuracy"])
print(f"\n최고 검증 정확도: {val_acc * 100:.2f}%")

# 모델 저장
model.save(MODEL_PATH)
print(f"모델 저장 완료: {MODEL_PATH}")
