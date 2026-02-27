#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse
from pathlib import Path
import time
import cv2
import numpy as np

import tensorflow as tf
import keras


CLASSES = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]


def get_haar():
    face_cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    haar = cv2.CascadeClassifier(face_cascade_path)
    if haar.empty():
        raise RuntimeError("HaarCascade 加载失败")
    return haar


def preprocess_face(face_bgr, size: int = 48):
    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    gray = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    return gray


def crop_largest_face(img_bgr, haar, min_size: int = 64):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    faces = haar.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_size, min_size))
    faces = [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces]
    if not faces:
        return None
    x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
    crop = img_bgr[max(0, y):y + h, max(0, x):x + w]
    if crop.size == 0:
        return None
    return crop


def iter_images(root: Path):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            yield p


def prepare_test_set(test_src: Path, test_out: Path, size: int = 48, min_face: int = 64):
    haar = get_haar()
    test_out.mkdir(parents=True, exist_ok=True)
    for cls in CLASSES:
        (test_out / cls).mkdir(parents=True, exist_ok=True)

    total = 0
    ok = 0
    no_face = 0
    for cls in CLASSES:
        src_dir = test_src / cls
        if not src_dir.exists():
            continue
        dst_dir = test_out / cls
        for p in iter_images(src_dir):
            total += 1
            img = cv2.imread(str(p))
            if img is None:
                continue
            crop = crop_largest_face(img, haar, min_size=min_face)
            if crop is None:
                no_face += 1
                continue
            face = preprocess_face(crop, size=size)
            out_path = dst_dir / (p.stem + ".png")
            cv2.imwrite(str(out_path), face)
            ok += 1
    print(f"准备测试集完成: total={total}, ok={ok}, no_face={no_face}, out_dir={test_out}")


def make_datasets(train_dir: Path, test_dir: Path, size: int = 48, batch: int = 64):
    train_ds = keras.utils.image_dataset_from_directory(
        str(train_dir),
        labels="inferred",
        label_mode="int",
        color_mode="grayscale",
        image_size=(size, size),
        batch_size=batch,
        shuffle=True,
        seed=42,
    )
    test_ds = keras.utils.image_dataset_from_directory(
        str(test_dir),
        labels="inferred",
        label_mode="int",
        color_mode="grayscale",
        image_size=(size, size),
        batch_size=batch,
        shuffle=False,
    )

    rescale = keras.layers.Rescaling(1.0 / 255.0)
    train_ds = train_ds.map(lambda x, y: (rescale(x), y)).prefetch(tf.data.AUTOTUNE)
    test_ds = test_ds.map(lambda x, y: (rescale(x), y)).prefetch(tf.data.AUTOTUNE)
    return train_ds, test_ds


def build_model(size: int = 48, num_classes: int = 7):
    inputs = keras.Input(shape=(size, size, 1))
    x = keras.layers.Conv2D(32, 3, padding="same", activation="relu")(inputs)
    x = keras.layers.MaxPool2D()(x)
    x = keras.layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = keras.layers.MaxPool2D()(x)
    x = keras.layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dropout(0.3)(x)
    outputs = keras.layers.Dense(num_classes, activation="softmax")(x)
    model = keras.Model(inputs, outputs)
    return model


def _confusion_matrix(y_true, y_pred, num_classes: int):
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[int(t), int(p)] += 1
    return cm


def _classification_report_from_cm(cm, class_names):
    lines = []
    header = f"{'class':<12} {'precision':>9} {'recall':>9} {'f1':>9} {'support':>9}"
    lines.append(header)

    precisions = []
    recalls = []
    f1s = []
    supports = []

    for i, name in enumerate(class_names):
        tp = float(cm[i, i])
        fp = float(cm[:, i].sum() - cm[i, i])
        fn = float(cm[i, :].sum() - cm[i, i])
        support = float(cm[i, :].sum())

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
        supports.append(support)

        lines.append(f"{name:<12} {precision:9.4f} {recall:9.4f} {f1:9.4f} {int(support):9d}")

    total = float(cm.sum())
    correct = float(np.trace(cm))
    accuracy = correct / total if total > 0 else 0.0
    macro_precision = float(np.mean(precisions)) if precisions else 0.0
    macro_recall = float(np.mean(recalls)) if recalls else 0.0
    macro_f1 = float(np.mean(f1s)) if f1s else 0.0

    lines.append("")
    lines.append(f"{'accuracy':<12} {accuracy:9.4f}")
    lines.append(f"{'macro avg':<12} {macro_precision:9.4f} {macro_recall:9.4f} {macro_f1:9.4f} {int(total):9d}")
    return "\n".join(lines), accuracy, macro_f1


def evaluate_model(model: keras.Model, test_ds):
    y_true = []
    y_pred = []
    for x, y in test_ds:
        probs = model.predict(x, verbose=0)
        pred = np.argmax(probs, axis=1)
        y_true.extend(y.numpy().tolist())
        y_pred.extend(pred.tolist())

    cm = _confusion_matrix(y_true, y_pred, num_classes=len(CLASSES))
    report, acc, f1m = _classification_report_from_cm(cm, CLASSES)
    print(f"Test accuracy: {acc:.4f}")
    print(f"Test macro-F1: {f1m:.4f}")
    print(report)
    print("Confusion matrix:")
    print(cm)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dir", default=str(Path("data") / "train"), help="训练集目录")
    parser.add_argument("--test-src", default="test_dataset", help="固定测试集源目录（原始）")
    parser.add_argument("--test-dir", default=str(Path("data") / "test"), help="标准化后的测试集目录")
    parser.add_argument("--size", type=int, default=48, help="输入尺寸（默认 48）")
    parser.add_argument("--min-face", type=int, default=64, help="测试集构建最小人脸阈值")
    parser.add_argument("--batch", type=int, default=64, help="batch size")
    parser.add_argument("--epochs", type=int, default=15, help="训练轮数")
    parser.add_argument("--lr", type=float, default=1e-3, help="学习率")
    parser.add_argument("--model-out", default=str(Path("models") / "emotion_cnn.keras"), help="模型输出路径")
    parser.add_argument("--rebuild-test", action="store_true", help="强制重建测试集")
    args = parser.parse_args()

    train_dir = Path(args.train_dir)
    test_src = Path(args.test_src)
    test_dir = Path(args.test_dir)
    model_out = Path(args.model_out)

    if not train_dir.exists():
        raise SystemExit(f"训练集不存在: {train_dir}")
    has_train_images = any(p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"} for p in train_dir.rglob("*"))
    if not has_train_images:
        raise SystemExit(f"训练集为空: {train_dir}（请先用摄像头采集 0~6 写入 data/train）")

    need_test = args.rebuild_test or (not test_dir.exists())
    if not need_test and test_dir.exists():
        any_png = any(p.suffix.lower() in {".png", ".jpg", ".jpeg"} for p in test_dir.rglob("*") if p.is_file())
        need_test = not any_png

    if need_test:
        if not test_src.exists():
            raise SystemExit(f"测试集源不存在: {test_src}")
        prepare_test_set(test_src=test_src, test_out=test_dir, size=int(args.size), min_face=int(args.min_face))

    train_ds, test_ds = make_datasets(train_dir=train_dir, test_dir=test_dir, size=int(args.size), batch=int(args.batch))

    model = build_model(size=int(args.size), num_classes=len(CLASSES))
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=float(args.lr)),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True),
    ]

    print(f"Start training: train_dir={train_dir}, test_dir={test_dir}")
    t0 = time.time()
    model.fit(train_ds, validation_data=test_ds, epochs=int(args.epochs), callbacks=callbacks)
    print(f"Training done in {time.time() - t0:.1f}s")

    model_out.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(model_out))
    print(f"Model saved: {model_out}")

    evaluate_model(model, test_ds)


if __name__ == "__main__":
    main()
