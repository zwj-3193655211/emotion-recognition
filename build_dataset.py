#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据集构建工具 —— 从任意图片文件夹采集真实人脸，手动打标签写入 data/train/<label>/。

适用场景：
- 你自己拍的照片、下载的网红/明星/路人照片、朋友合照……
- 不限来源，只要里面有人脸即可（Haar 检测，取最大框）。

用法：
  venv/Scripts/python.exe build_dataset.py --input my_dataset_raw
  venv/Scripts/python.exe build_dataset.py --input D:/Photos/faces --output data/train
  venv/Scripts/python.exe build_dataset.py --input photos --auto    # 用模型自动猜标签

交互（每弹出一张人脸，按需选择）：
  0-6  按类别标签并保存：0 angry 1 disgust 2 fear 3 happy 4 sad 5 surprise 6 neutral
  n/空格  跳过这张脸（不保存，去看下一张）
  p      上一张
  a      用已训练模型自动猜一个标签并保存（需 models/emotion_cnn.keras）
  q      退出

输出：
  data/train/<label>/<label>_<时间戳>.png（已标准化为 48x48 灰度，与训练流程一致）
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

CLASSES = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
EMOTION_COLORS = {
    'angry': (0, 0, 255), 'disgust': (0, 128, 0), 'fear': (128, 0, 128),
    'happy': (0, 255, 255), 'sad': (255, 0, 0), 'surprise': (0, 165, 255),
    'neutral': (128, 128, 128),
}
WIN_NAME = "Build Dataset - Label Faces"


def get_haar():
    face_cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    haar = cv2.CascadeClassifier(face_cascade_path)
    if haar.empty():
        raise RuntimeError("HaarCascade 加载失败")
    return haar


def detect_faces(gray, haar, min_size=60):
    faces = haar.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(min_size, min_size))
    return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces]


def preprocess_face(face_bgr, size=48):
    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    gray = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    return gray


def load_model(model_path: Path):
    if not model_path.exists():
        return None
    import keras
    try:
        return keras.models.load_model(str(model_path))
    except Exception:
        return None


def auto_label(face_bgr, model, size=48):
    if model is None:
        return None
    gray = preprocess_face(face_bgr, size=size).astype(np.float32) / 255.0
    x = gray.reshape(1, size, size, 1)
    probs = model.predict(x, verbose=0)[0]
    idx = int(np.argmax(probs))
    return CLASSES[idx], float(probs[idx])


def iter_images(root: Path):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in exts:
            yield p


def draw_face_card(face_bgr, idx, total, label_hint=None):
    """把单张人脸放大展示，并叠加提示文字。"""
    h, w = face_bgr.shape[:2]
    scale = max(1.0, 480.0 / max(h, w))
    disp = cv2.resize(face_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LINEAR)

    info = f"Face {idx + 1}/{total}  |  0-6 label   n skip   p prev   a auto   q quit"
    cv2.rectangle(disp, (0, 0), (disp.shape[1], 36), (0, 0, 0), -1)
    cv2.putText(disp, info, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    if label_hint:
        color = EMOTION_COLORS.get(label_hint, (0, 255, 0))
        cv2.putText(disp, f"saved -> {label_hint.upper()}", (8, disp.shape[0] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    return disp


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="包含人脸图片的文件夹（递归搜索）")
    parser.add_argument("--output", default="data/train", help="输出训练集根目录（默认 data/train）")
    parser.add_argument("--size", type=int, default=48, help="人脸标准化尺寸（默认 48）")
    parser.add_argument("--min-face", type=int, default=60, help="最小人脸像素（默认 60）")
    parser.add_argument("--auto", action="store_true", help="用模型自动猜标签（无需手动按键）")
    args = parser.parse_args()

    in_root = Path(args.input)
    out_root = Path(args.output)
    if not in_root.exists():
        raise SystemExit(f"输入目录不存在: {in_root}")

    haar = get_haar()
    model = load_model(Path("models") / "emotion_cnn.keras") if args.auto else None
    if args.auto and model is None:
        print("[warn] 未找到 models/emotion_cnn.keras，--auto 退化为不可用，请手动标注。")

    for cls in CLASSES:
        (out_root / cls).mkdir(parents=True, exist_ok=True)

    cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)

    saved_total = 0
    files = list(iter_images(in_root))
    if not files:
        raise SystemExit(f"输入目录没有图片: {in_root}")

    print(f"待处理文件: {len(files)}  输出: {out_root}  auto={args.auto}")

    fi = 0  # 文件索引
    while fi < len(files):
        img_path = files[fi]
        img = cv2.imread(str(img_path))
        if img is None:
            fi += 1
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = detect_faces(gray, haar, min_size=args.min_face)
        if not faces:
            print(f"[skip] 未检测到人脸: {img_path.name}")
            fi += 1
            continue

        # 一张图内逐张人脸处理
        face_idx = 0
        while face_idx < len(faces):
            x, y, w, h = faces[face_idx]
            crop = img[y:y+h, x:x+w]
            if crop.size == 0:
                face_idx += 1
                continue

            hint = None
            disp = draw_face_card(crop, face_idx, len(faces), hint)
            cv2.imshow(WIN_NAME, disp)

            if args.auto and model is not None:
                lab, conf = auto_label(crop, model, size=args.size)
                if lab:
                    ts = __import__("datetime").datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                    out_path = out_root / lab / f"{lab}_{ts}.png"
                    if cv2.imwrite(str(out_path), preprocess_face(crop, size=args.size)):
                        saved_total += 1
                        print(f"[auto] {img_path.name} -> {lab} ({conf:.2f})")
                face_idx += 1
                continue

            key = cv2.waitKey(0) & 0xFF
            if key == ord('q'):
                print(f"已退出。共保存 {saved_total} 张。")
                cv2.destroyAllWindows()
                return
            elif key in (ord('n'), ord(' ')):
                face_idx += 1
            elif key == ord('p'):
                face_idx = max(0, face_idx - 1)
            elif key == ord('a') and model is not None:
                lab, conf = auto_label(crop, model, size=args.size)
                if lab:
                    ts = __import__("datetime").datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                    out_path = out_root / lab / f"{lab}_{ts}.png"
                    if cv2.imwrite(str(out_path), preprocess_face(crop, size=args.size)):
                        saved_total += 1
                        print(f"[auto] {img_path.name} -> {lab} ({conf:.2f})")
                face_idx += 1
            elif key in [ord(str(i)) for i in range(7)]:
                label = CLASSES[int(chr(key))]
                ts = __import__("datetime").datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                out_path = out_root / label / f"{label}_{ts}.png"
                if cv2.imwrite(str(out_path), preprocess_face(crop, size=args.size)):
                    saved_total += 1
                    print(f"[save] {img_path.name} -> {label}  ({out_path.name})")
                face_idx += 1
            else:
                # 其他键忽略
                pass

        fi += 1

    cv2.destroyAllWindows()
    print(f"完成。共保存 {saved_total} 张真实人脸到 {out_root}")


if __name__ == '__main__':
    main()
