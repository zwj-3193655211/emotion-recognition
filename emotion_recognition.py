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
import numpy as np

try:
    from deepface import DeepFace
except Exception as e:
    DeepFace = None

CLASSES = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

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
    def __init__(self, camera_id=0):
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

        print(f"Camera: {self.width}x{self.height}")
        print("\nControls: q=quit, s=screenshot, 0-6=capture labeled face")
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
            "q: quit",
            "s: screenshot (outputs/screenshots)",
            "0 angry",
            "1 disgust",
            "2 fear",
            "3 happy",
            "4 sad",
            "5 surprise",
            "6 neutral",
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
        pad = 10
        line_h = 24
        x0 = 10
        y0 = 90
        w = 440
        h = pad * 2 + line_h * (len(self.keymap_lines) + 2)

        cv2.rectangle(frame, (x0, y0), (x0 + w, y0 + h), (0, 0, 0), -1)

        title_y = y0 + pad + 18
        cv2.putText(frame, "Help / Keymap", (x0 + pad, title_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        y = title_y + line_h
        for line in self.keymap_lines:
            cv2.putText(frame, line, (x0 + pad, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            y += line_h


    def run(self):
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

            cv2.putText(frame, f"Faces: {len(faces)}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            now = time.time()
            if self.toast_text and now < self.toast_until:
                cv2.putText(frame, self.toast_text, (10, self.height - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            if self.show_menu:
                self._draw_menu(frame)

            cv2.imshow('Emotion Recognition', frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 9:
                self.show_menu = not self.show_menu
                self._set_toast("Menu: ON" if self.show_menu else "Menu: OFF")
            elif key == ord('q'):
                break
            elif key == ord('s'):
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                path = self.screenshot_dir / f"emotion_{ts}.jpg"
                cv2.imwrite(str(path), frame)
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
    camera_id = 0
    args = sys.argv[1:]
    if len(args) >= 1 and args[0].isdigit():
        camera_id = int(args[0])

    try:
        recognizer = EmotionRecognizer(camera_id)
        recognizer.run()
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
