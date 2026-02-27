#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse
from pathlib import Path
import json
import cv2
import numpy as np

try:
    from deepface import DeepFace
except Exception as e:
    DeepFace = None

CLASSES = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]


def load_config():
    cfg = {
        'default_detector': 'haar',
        'default_classifier': 'deepface',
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


def _get_haar():
    face_cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    haar = cv2.CascadeClassifier(face_cascade_path)
    if haar.empty():
        raise RuntimeError("HaarCascade 加载失败")
    return haar


def _iter_images(root: Path):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            yield p


def _crop_largest_face(img_bgr, haar, min_size=64):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    faces = haar.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_size, min_size))
    faces = [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces]
    if not faces:
        return None, None
    x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
    crop = img_bgr[max(0, y):y + h, max(0, x):x + w]
    if crop.size == 0:
        return None, None
    return crop, (x, y, w, h)

def _load_emotion_model(model_path: Path):
    if not model_path.exists():
        return None
    import keras
    return keras.models.load_model(str(model_path))


def _preprocess_face_for_model(face_bgr, size: int = 48):
    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    gray = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    x = gray.astype(np.float32) / 255.0
    x = x.reshape(1, size, size, 1)
    return x


def export_dataset(in_dir: str, out_dir: str, size: int = 48, grayscale: bool = True, min_size: int = 64):
    in_dir_p = Path(in_dir)
    out_dir_p = Path(out_dir)
    if not in_dir_p.exists():
        raise SystemExit(f"输入目录不存在: {in_dir_p}")

    haar = _get_haar()
    out_dir_p.mkdir(parents=True, exist_ok=True)

    total = 0
    ok = 0
    no_face = 0
    for cls in CLASSES:
        src = in_dir_p / cls
        if not src.exists():
            continue
        dst = out_dir_p / cls
        dst.mkdir(parents=True, exist_ok=True)

        for img_path in _iter_images(src):
            total += 1
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            crop, _ = _crop_largest_face(img, haar, min_size=min_size)
            if crop is None:
                no_face += 1
                continue

            if grayscale:
                crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                crop = cv2.equalizeHist(crop)
                crop = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
                out_path = dst / (img_path.stem + ".png")
            else:
                crop = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
                out_path = dst / (img_path.stem + img_path.suffix.lower())

            cv2.imwrite(str(out_path), crop)
            ok += 1

    print(f"导出完成: total={total}, ok={ok}, no_face={no_face}, out_dir={out_dir_p}")


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--image', help='输入图片路径')
    group.add_argument('--dataset-in', help='数据集根目录（需包含 7 个类别子目录）')
    parser.add_argument('--dataset-out', default='my_dataset', help='导出数据集目录（默认 my_dataset）')
    parser.add_argument('--size', type=int, default=48, help='导出人脸尺寸（默认 48）')
    parser.add_argument('--grayscale', action='store_true', help='导出为灰度图（默认关闭）')
    parser.add_argument('--min-face', type=int, default=64, help='最小人脸尺寸阈值（默认 64）')
    args = parser.parse_args()

    if args.dataset_in:
        export_dataset(
            in_dir=args.dataset_in,
            out_dir=args.dataset_out,
            size=int(args.size),
            grayscale=bool(args.grayscale),
            min_size=int(args.min_face),
        )
        return

    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f"无法读取图片: {args.image}")

    model = _load_emotion_model(Path("models") / "emotion_cnn.keras")
    if model is None and DeepFace is None:
        raise SystemExit("缺少 DeepFace 且未找到训练模型 models/emotion_cnn.keras")

    haar = _get_haar()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = haar.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(64, 64))
    faces = [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces]

    results = []
    for (x, y, w, h) in faces:
        crop = img[max(0, y):y + h, max(0, x):x + w]
        if crop.size == 0:
            continue
        if model is not None:
            xin = _preprocess_face_for_model(crop, size=int(args.size))
            probs = model.predict(xin, verbose=0)[0]
            idx = int(np.argmax(probs))
            emo = CLASSES[idx]
            confidence = float(probs[idx])
            dist = {CLASSES[i]: float(probs[i]) for i in range(len(CLASSES))}
            results.append({'box': [int(x), int(y), int(w), int(h)], 'emotion': emo, 'confidence': confidence, 'dist': dist, 'source': 'model'})
        else:
            result = DeepFace.analyze(
                crop,
                actions=["emotion"],
                enforce_detection=False,
                detector_backend="opencv",
            )
            if isinstance(result, list):
                result = result[0]
            emo = (result.get("dominant_emotion") or "neutral").lower()
            if emo not in CLASSES:
                emo = "neutral"
            dist = result.get("emotion", {}) or {}
            confidence = 0.5
            if isinstance(dist, dict) and dist:
                raw = float(dist.get(emo, 0.0))
                total = float(sum(dist.values()))
                if total > 0:
                    confidence = max(0.0, min(1.0, raw / total))
            results.append({'box': [int(x), int(y), int(w), int(h)], 'emotion': emo, 'confidence': float(confidence), 'dist': dist, 'source': 'deepface'})
        color = (0, 255, 0)
        cv2.rectangle(img, (x, y), (x+w, y+h), color, 2)
        cv2.putText(img, emo.upper(), (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)


    out = Path('outputs')
    out.mkdir(exist_ok=True)
    out_path = out / (Path(args.image).stem + '_pred.jpg')
    cv2.imwrite(str(out_path), img)

    print('检测与表情结果:')
    for r in results:
        print(r)
    print(f'可视化已保存: {out_path}')


if __name__ == '__main__':
    main()

