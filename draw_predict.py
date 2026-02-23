import os
import math
import numpy as np
import tkinter as tk
from tkinter import font as tkfont
from PIL import Image, ImageDraw
from tensorflow import keras

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "digit_model.keras")

CANVAS_SIZE = 280
BRUSH_RADIUS = 12

# 모델 로드
print("모델 로드 중...")
model = keras.models.load_model(MODEL_PATH)
print("모델 로드 완료.")


class DrawApp:
    def __init__(self, root):
        self.root = root
        self.root.title("손글씨 숫자 인식")
        self.root.resizable(False, False)

        # PIL 이미지 버퍼 (Grayscale 280×280, 검은 배경)
        self.pil_image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 0)
        self.draw = ImageDraw.Draw(self.pil_image)

        self._build_ui()
        self._bind_events()

        self.last_x = None
        self.last_y = None

    def _build_ui(self):
        # 캔버스 (검은 배경)
        self.canvas = tk.Canvas(
            self.root,
            width=CANVAS_SIZE,
            height=CANVAS_SIZE,
            bg="black",
            cursor="crosshair",
        )
        self.canvas.pack(padx=10, pady=10)

        # 버튼 영역
        btn_frame = tk.Frame(self.root)
        btn_frame.pack(pady=5)

        btn_style = {"width": 10, "height": 2, "font": ("Arial", 12, "bold")}
        tk.Button(btn_frame, text="Predict", command=self._predict, bg="#4CAF50", fg="white", **btn_style).pack(side=tk.LEFT, padx=10)
        tk.Button(btn_frame, text="Clear", command=self._clear, bg="#f44336", fg="white", **btn_style).pack(side=tk.LEFT, padx=10)

        # 결과 표시
        result_frame = tk.Frame(self.root)
        result_frame.pack(pady=10)

        big_font = tkfont.Font(family="Arial", size=72, weight="bold")
        self.result_label = tk.Label(result_frame, text="-", font=big_font, width=2)
        self.result_label.pack()

        self.confidence_label = tk.Label(result_frame, text="", font=("Arial", 16))
        self.confidence_label.pack()

    def _bind_events(self):
        self.canvas.bind("<Button-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)

    # ── 그리기 ──────────────────────────────────────────────

    def _draw_circle(self, x, y):
        """캔버스와 PIL 버퍼에 흰 원을 그린다."""
        r = BRUSH_RADIUS
        self.canvas.create_oval(x - r, y - r, x + r, y + r, fill="white", outline="white")
        self.draw.ellipse([x - r, y - r, x + r, y + r], fill=255)

    def _interpolate(self, x0, y0, x1, y1):
        """두 점 사이를 선형 보간하여 촘촘히 채운다."""
        dist = math.hypot(x1 - x0, y1 - y0)
        step = max(1, BRUSH_RADIUS // 2)
        n = max(1, int(dist / step))
        for i in range(n + 1):
            t = i / n
            xi = x0 + t * (x1 - x0)
            yi = y0 + t * (y1 - y0)
            self._draw_circle(xi, yi)

    def _on_press(self, event):
        self._draw_circle(event.x, event.y)
        self.last_x = event.x
        self.last_y = event.y

    def _on_drag(self, event):
        if self.last_x is not None:
            self._interpolate(self.last_x, self.last_y, event.x, event.y)
        self.last_x = event.x
        self.last_y = event.y

    def _on_release(self, event):
        self.last_x = None
        self.last_y = None

    # ── 예측 ──────────────────────────────────────────────

    def _to_mnist_style(self):
        """그린 숫자를 MNIST 스타일로 전처리한다.
        1. 바운딩박스 크롭  2. 정사각형 패딩  3. 20×20 리사이즈
        4. 28×28 중앙 배치  5. 정규화
        반환: (28, 28, 1) float32 배열, 또는 빈 캔버스이면 None
        """
        arr = np.array(self.pil_image, dtype="float32")

        # 빈 캔버스 감지
        if arr.sum() < 10:
            return None

        # 바운딩박스 계산
        rows = np.any(arr > 0, axis=1)
        cols = np.any(arr > 0, axis=0)
        rmin, rmax = np.where(rows)[0][[0, -1]]
        cmin, cmax = np.where(cols)[0][[0, -1]]
        cropped = arr[rmin:rmax + 1, cmin:cmax + 1]

        # 정사각형 패딩 (비율 유지)
        h, w = cropped.shape
        size = max(h, w)
        square = np.zeros((size, size), dtype="float32")
        y_off = (size - h) // 2
        x_off = (size - w) // 2
        square[y_off:y_off + h, x_off:x_off + w] = cropped

        # 20×20 리사이즈 후 28×28 중앙에 배치 (MNIST 스타일)
        img = Image.fromarray(square)
        img = img.resize((20, 20), Image.LANCZOS)
        canvas28 = Image.new("L", (28, 28), 0)
        canvas28.paste(img, (4, 4))

        result = np.array(canvas28, dtype="float32") / 255.0
        return result.reshape(1, 28, 28, 1)

    def _predict(self):
        inp = self._to_mnist_style()

        if inp is None:
            self.result_label.config(text="?", fg="gray")
            self.confidence_label.config(text="먼저 숫자를 그려주세요!")
            return

        probs = model.predict(inp, verbose=0)[0]
        digit = int(np.argmax(probs))
        confidence = float(probs[digit]) * 100

        self.result_label.config(text=str(digit), fg="white")
        self.confidence_label.config(text=f"신뢰도: {confidence:.1f}%")

    # ── 초기화 ──────────────────────────────────────────────

    def _clear(self):
        self.canvas.delete("all")
        self.pil_image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 0)
        self.draw = ImageDraw.Draw(self.pil_image)
        self.result_label.config(text="-", fg="white")
        self.confidence_label.config(text="")


if __name__ == "__main__":
    root = tk.Tk()
    app = DrawApp(root)
    root.mainloop()
