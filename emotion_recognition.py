# -*- coding: utf-8 -*-
"""
表情识别 - 最终版本
使用 DeepFace 预训练模型，无需网络即可运行
"""
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import cv2
from pathlib import Path
import json
from datetime import datetime
import time
import sys
import ctypes
import numpy as np

try:
    from deepface import DeepFace
except Exception as e:
    DeepFace = None

CLASSES = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
WIN_NAME = "Emotion Recognition"


def get_screen_size():
    """获取主屏幕分辨率（Windows 优先 ctypes，跨平台 fallback tkinter）"""
    try:
        if os.name == "nt":
            user32 = ctypes.windll.user32
            return int(user32.GetSystemMetrics(0)), int(user32.GetSystemMetrics(1))
    except Exception:
        pass
    try:
        import tkinter as tk
        r = tk.Tk()
        r.withdraw()
        w, h = r.winfo_screenwidth(), r.winfo_screenheight()
        r.destroy()
        return int(w), int(h)
    except Exception:
        return 1280, 720


def fit_frame(frame, screen_w, screen_h, mode="letterbox"):
    """把 frame 缩放到 screen_w x screen_h；letterbox 保持比例，stretch 拉满。"""
    h, w = frame.shape[:2]
    if mode == "stretch":
        if (w, h) == (screen_w, screen_h):
            return frame
        return cv2.resize(frame, (screen_w, screen_h), interpolation=cv2.INTER_AREA)
    # letterbox
    if w <= 0 or h <= 0:
        return np.zeros((screen_h, screen_w, 3), dtype=np.uint8)
    scale = min(screen_w / w, screen_h / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    if (new_w, new_h) != (w, h):
        resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
    else:
        resized = frame
    canvas = np.zeros((screen_h, screen_w, 3), dtype=np.uint8)
    y_off = (screen_h - new_h) // 2
    x_off = (screen_w - new_w) // 2
    canvas[y_off:y_off + new_h, x_off:x_off + new_w] = resized
    return canvas


def put_text_scaled(img, text, org, scale, color, thickness=None, line_type=cv2.LINE_AA):
    if thickness is None:
        thickness = max(1, int(round(scale * 2)))
    return cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, float(scale),
                       color, int(thickness), line_type)


# 表情配置
EMOTIONS = CLASSES
EMOTION_COLORS = {
    'angry': (0, 0, 255),
    'disgust': (0, 128, 0),
    'fear': (128, 0, 128),
    'happy': (0, 255, 255),
    'sad': (255, 0, 0),
    'surprise': (0, 165, 255),
    'neutral': (128, 128, 128)
}

# 使用英文标签避免中文显示问题
EMOTION_LABELS = {
    'angry': 'ANGRY',
    'disgust': 'DISGUST',
    'fear': 'FEAR',
    'happy': 'HAPPY',
    'sad': 'SAD',
    'surprise': 'SURPRISE',
    'neutral': 'NEUTRAL'
}


class EmotionRecognizer:
    def __init__(self, camera_id=0, fullscreen: bool = True):
        print("=" * 50)
        print("Emotion Recognition System")
        print("=" * 50)

        # Load config
        self.config = self._load_config()
        self.classifier_type = self.config.get("default_classifier", "cnn")
        print(f"Classifier: {self.classifier_type}")

        face_cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.face_detector = cv2.CascadeClassifier(face_cascade_path)
        if self.face_detector.empty():
            raise RuntimeError("HaarCascade 加载失败")

        self.cap = cv2.VideoCapture(camera_id, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(camera_id)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera {camera_id}")

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # 屏幕信息 + 全屏
        self.screen_w, self.screen_h = get_screen_size()
        self.fullscreen = bool(fullscreen)
        self.fit_mode = "letterbox"  # "letterbox" 或 "stretch"

        # UI 文字缩放：按屏幕高度算一个系数
        self.ui_scale = max(0.8, self.screen_h / 720.0)

        print(f"Camera: {self.width}x{self.height}")
        print(f"Screen: {self.screen_w}x{self.screen_h}  fullscreen={self.fullscreen}")
        print("\nControls: q=quit, s=screenshot, 0-6=capture labeled face")
        print("          f = toggle fullscreen, L = letterbox/stretch")
        print("=" * 50)

        # 状态
        self.last_emotion = None
        self.frame_count = 0
        self.toast_text = ""
        self.toast_until = 0.0
        self.show_menu = False

        self.train_root = Path("data") / "train"
        for cls in CLASSES:
            (self.train_root / cls).mkdir(parents=True, exist_ok=True)

        self.screenshot_dir = Path("outputs") / "screenshots"
        self.screenshot_dir.mkdir(parents=True, exist_ok=True)

        self.keymap_lines = [
            "TAB: toggle menu",
            "q : quit",
            "s : screenshot (outputs/screenshots)",
            "f : toggle fullscreen",
            "L : toggle letterbox <-> stretch",
            "0 angry / 1 disgust / 2 fear",
            "3 happy / 4 sad / 5 surprise / 6 neutral",
        ]

        self.model_path = Path("models") / "emotion_cnn.keras"
        self.emotion_model = None
        if self.classifier_type == "cnn" and self.model_path.exists():
            try:
                import keras
                self.emotion_model = keras.models.load_model(str(self.model_path))
                self._set_toast("Loaded trained model")
            except Exception:
                self.emotion_model = None

    @staticmethod
    def _load_config():
        cfg = {
            'default_detector': 'haar',
            'default_classifier': 'cnn',
        }
        p = Path('config.json')
        if p.exists():
            try:
                with open(p, 'r', encoding='utf-8') as f:
                    u = json.load(f)
                cfg.update({k: u.get(k, cfg[k]) for k in cfg.keys()})
            except Exception:
                pass
        return cfg

    def analyze_emotion(self, face_img):
        try:
            if self.emotion_model is not None:
                gray48 = self._preprocess_face(face_img, size=48).astype(np.float32) / 255.0
                x = gray48.reshape(1, 48, 48, 1)
                probs = self.emotion_model.predict(x, verbose=0)[0]
                idx = int(np.argmax(probs))
                emotion = CLASSES[idx]
                confidence = float(probs[idx])
                emotions_dict = {CLASSES[i]: float(probs[i]) for i in range(len(CLASSES))}
                return emotion, confidence, emotions_dict

            if DeepFace is None:
                return "neutral", 0.5, {}

            result = DeepFace.analyze(
                face_img,
                actions=["emotion"],
                enforce_detection=False,
                detector_backend="opencv",
            )
            if isinstance(result, list):
                result = result[0]
            emotion = (result.get("dominant_emotion") or "neutral").lower()
            emotions_dict = result.get("emotion", {}) or {}
            if emotion not in CLASSES:
                emotion = "neutral"
            confidence = 0.5
            if isinstance(emotions_dict, dict) and emotions_dict:
                raw = float(emotions_dict.get(emotion, 0.0))
                total = float(sum(emotions_dict.values()))
                if total > 0:
                    confidence = max(0.0, min(1.0, raw / total))
            return emotion, confidence, emotions_dict
        except Exception:
            return "neutral", 0.5, {}

    def _set_toast(self, text: str, seconds: float = 1.2):
        self.toast_text = str(text)
        self.toast_until = time.time() + float(seconds)

    def _preprocess_face(self, face_bgr, size: int = 48):
        gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        gray = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
        return gray

    def _draw_menu(self, frame):
        pad = int(10 * self.ui_scale)
        line_h = int(24 * self.ui_scale)
        x0 = int(10 * self.ui_scale)
        y0 = int(90 * self.ui_scale)
        w = int(540 * self.ui_scale)
        h = pad * 2 + line_h * (len(self.keymap_lines) + 2)

        cv2.rectangle(frame, (x0, y0), (x0 + w, y0 + h), (0, 0, 0), -1)
        cv2.rectangle(frame, (x0, y0), (x0 + w, y0 + h), (255, 255, 255), 1)

        title_y = y0 + pad + int(18 * self.ui_scale)
        put_text_scaled(frame, "Help / Keymap", (x0 + pad, title_y),
                        0.7 * self.ui_scale, (255, 255, 255))
        y = title_y + line_h
        for line in self.keymap_lines:
            put_text_scaled(frame, line, (x0 + pad, y),
                            0.55 * self.ui_scale, (255, 255, 255))
            y += line_h


    def _apply_fullscreen(self):
        try:
            cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
            cv2.setWindowProperty(
                WIN_NAME, cv2.WND_PROP_FULLSCREEN,
                cv2.WINDOW_FULLSCREEN if self.fullscreen else cv2.WINDOW_NORMAL,
            )
        except Exception:
            pass

    def run(self):
        # 创建可缩放窗口，并按需进入全屏
        self._apply_fullscreen()

        fps = 0
        start_time = time.time()

        while True:
            ret, frame = self.cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_detector.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(80, 80),
            )
            faces = [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces]

            analyze = (self.frame_count % 3 == 0)

            for f in faces:
                x, y, w, h = f
                face_img = frame[y:y+h, x:x+w]
                if face_img.size == 0:
                    continue

                color = (0, 255, 0)
                emotion_text = "detecting..."
                conf_text = ""

                if analyze:
                    try:
                        emotion, confidence, all_emotions = self.analyze_emotion(face_img)
                        self.last_emotion = (emotion, confidence)
                    except:
                        emotion = 'neutral'
                        confidence = 0.5
                        self.last_emotion = (emotion, confidence)

                if self.last_emotion:
                    emotion, confidence = self.last_emotion
                    color = EMOTION_COLORS.get(emotion, (0, 255, 0))
                    emotion_text = EMOTION_LABELS.get(emotion, emotion.upper())
                    conf_percent = int(confidence * 100)
                    conf_text = f"{conf_percent}%"

                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                cv2.putText(frame, emotion_text, (x, y-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
                if conf_text:
                    cv2.putText(frame, conf_text, (x, y-40),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            # FPS
            self.frame_count += 1
            if self.frame_count % 30 == 0:
                end_time = time.time()
                fps = 30 / (end_time - start_time)
                start_time = end_time

            # 顶部信息（按缩放系数放大，保证全屏时清晰可读）
            s = self.ui_scale
            put_text_scaled(frame, f"Faces: {len(faces)}", (int(10 * s), int(30 * s)), 0.7 * s, (255, 255, 255))
            put_text_scaled(frame, f"FPS: {fps:.1f}", (int(10 * s), int(60 * s)), 0.6 * s, (0, 255, 0))

            now = time.time()
            if self.toast_text and now < self.toast_until:
                put_text_scaled(frame, self.toast_text, (int(10 * s), int(self.height - 20 * s)),
                                0.7 * s, (0, 255, 255))

            if self.show_menu:
                self._draw_menu(frame)

            # 适配屏幕：letterbox 或 stretch
            disp = fit_frame(frame, self.screen_w, self.screen_h, self.fit_mode)
            cv2.imshow(WIN_NAME, disp)

            key = cv2.waitKey(1) & 0xFF
            if key == 9:
                self.show_menu = not self.show_menu
                self._set_toast("Menu: ON" if self.show_menu else "Menu: OFF")
            elif key == ord('f'):
                self.fullscreen = not self.fullscreen
                self._apply_fullscreen()
                self._set_toast("Fullscreen: ON" if self.fullscreen else "Fullscreen: OFF")
            elif key == ord('l'):
                self.fit_mode = "stretch" if self.fit_mode == "letterbox" else "letterbox"
                self._set_toast(f"Fit: {self.fit_mode}")
            elif key == ord('q'):
                break
            elif key == ord('s'):
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                path = self.screenshot_dir / f"emotion_{ts}.jpg"
                cv2.imwrite(str(path), disp)
                print(f"Screenshot saved: {path}")
                self._set_toast(f"Saved screenshot: {path.name}")
            elif key in [ord(str(i)) for i in range(7)]:
                if not faces:
                    self._set_toast("No face detected")
                    continue

                idx = int(chr(key))
                label = CLASSES[idx]
                x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
                crop = frame[max(0, y):y + h, max(0, x):x + w]
                if crop.size == 0:
                    self._set_toast("Invalid face crop")
                    continue

                face48 = self._preprocess_face(crop, size=48)
                ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                out_path = self.train_root / label / f"{label}_{ts}.png"
                ok = cv2.imwrite(str(out_path), face48)
                if ok:
                    msg = f"Captured {label}: {out_path.name}"
                    print(msg)
                    self._set_toast(msg)
                else:
                    self._set_toast("Save failed")

        self.cap.release()
        cv2.destroyAllWindows()


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Emotion Recognition (摄像头实时识别)")
    parser.add_argument("camera_id", nargs="?", default="0", help="摄像头 ID，默认 0")
    parser.add_argument("--no-fullscreen", action="store_true", help="不进入全屏，使用窗口模式")
    parser.add_argument("--fit", choices=["letterbox", "stretch"], default="letterbox",
                        help="全屏适配方式：letterbox 保持比例留黑边，stretch 拉满")
    a = parser.parse_args()

    try:
        recognizer = EmotionRecognizer(int(a.camera_id), fullscreen=not a.no_fullscreen)
        recognizer.fit_mode = a.fit
        recognizer.run()
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
