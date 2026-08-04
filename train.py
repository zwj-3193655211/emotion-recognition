#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
表情识别训练脚本 v2 — FER2013 数据增强 + 类别平衡 + 升级模型 + 日志
"""
import argparse
from pathlib import Path
import time
import logging
import json
from datetime import datetime

import cv2
import numpy as np
import tensorflow as tf
import keras

CLASSES = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]


def setup_logging(log_dir: Path):
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"train_{ts}.log"

    logger = logging.getLogger("train")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.INFO)
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    fh.setFormatter(fmt)
    ch.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(ch)
    logger.propagate = False
    return logger, log_file


def get_haar():
    face_cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    haar = cv2.CascadeClassifier(face_cascade_path)
    if haar.empty():
        raise RuntimeError("HaarCascade 加载失败")
    return haar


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


def preprocess_face(face_bgr, size: int = 48):
    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    gray = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    return gray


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
    return total, ok, no_face


def compute_class_weights(train_dir: Path):
    """Compute balanced class weights based on sample counts."""
    counts = {}
    for cls in CLASSES:
        cls_dir = train_dir / cls
        counts[cls] = len(list(cls_dir.glob("*.png"))) + len(list(cls_dir.glob("*.jpg"))) + len(list(cls_dir.glob("*.jpeg")))
    
    total = sum(counts.values())
    n_classes = len(CLASSES)
    weights = {i: total / (n_classes * counts[cls]) for i, cls in enumerate(CLASSES)}
    return weights


def make_datasets(train_dir: Path, test_dir: Path, size: int = 48, batch: int = 64):
    # Data augmentation for training
    augmentation = keras.Sequential([
        keras.layers.RandomFlip("horizontal"),
        keras.layers.RandomRotation(0.05),
        keras.layers.RandomZoom(0.1),
        keras.layers.RandomContrast(0.1),
    ], name="augmentation")

    rescale = keras.layers.Rescaling(1.0 / 255.0)

    train_ds = keras.utils.image_dataset_from_directory(
        str(train_dir),
        labels="inferred",
        label_mode="int",
        color_mode="grayscale",
        class_names=CLASSES,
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
        class_names=CLASSES,
        image_size=(size, size),
        batch_size=batch,
        shuffle=False,
    )

    # Apply rescale + augmentation to train, rescale only to test
    train_ds = train_ds.map(lambda x, y: (rescale(augmentation(x, training=True)), y)).prefetch(tf.data.AUTOTUNE)
    test_ds = test_ds.map(lambda x, y: (rescale(x), y)).prefetch(tf.data.AUTOTUNE)
    return train_ds, test_ds


def build_model(size: int = 48, num_classes: int = 7):
    """Upgraded 5-layer CNN with BatchNorm (~300K params)."""
    inputs = keras.Input(shape=(size, size, 1))

    # Block 1
    x = keras.layers.Conv2D(32, 3, padding="same", use_bias=False)(inputs)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.Activation("relu")(x)
    x = keras.layers.Conv2D(32, 3, padding="same", use_bias=False)(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.Activation("relu")(x)
    x = keras.layers.MaxPool2D(2)(x)
    x = keras.layers.Dropout(0.2)(x)

    # Block 2
    x = keras.layers.Conv2D(64, 3, padding="same", use_bias=False)(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.Activation("relu")(x)
    x = keras.layers.Conv2D(64, 3, padding="same", use_bias=False)(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.Activation("relu")(x)
    x = keras.layers.MaxPool2D(2)(x)
    x = keras.layers.Dropout(0.25)(x)

    # Block 3
    x = keras.layers.Conv2D(128, 3, padding="same", use_bias=False)(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.Activation("relu")(x)
    x = keras.layers.Conv2D(128, 3, padding="same", use_bias=False)(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.Activation("relu")(x)
    x = keras.layers.MaxPool2D(2)(x)
    x = keras.layers.Dropout(0.3)(x)

    # Block 4
    x = keras.layers.Conv2D(256, 3, padding="same", use_bias=False)(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.Activation("relu")(x)
    x = keras.layers.Conv2D(256, 3, padding="same", use_bias=False)(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.Activation("relu")(x)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dropout(0.4)(x)

    outputs = keras.layers.Dense(num_classes, activation="softmax")(x)
    model = keras.Model(inputs, outputs, name="emotion_cnn_v2")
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


def evaluate_model(model: keras.Model, test_ds, logger: logging.Logger):
    y_true = []
    y_pred = []
    for x, y in test_ds:
        probs = model.predict(x, verbose=0)
        pred = np.argmax(probs, axis=1)
        y_true.extend(y.numpy().tolist())
        y_pred.extend(pred.tolist())

    cm = _confusion_matrix(y_true, y_pred, num_classes=len(CLASSES))
    report, acc, f1m = _classification_report_from_cm(cm, CLASSES)

    logger.info(f"Test accuracy: {acc:.4f}")
    logger.info(f"Test macro-F1: {f1m:.4f}")
    for line in report.split("\n"):
        logger.info(line)
    logger.info("Confusion matrix:")
    logger.info(str(cm))

    return acc, f1m


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dir", default=str(Path("data") / "train"), help="训练集目录")
    parser.add_argument("--test-src", default="test_dataset", help="固定测试集源目录（备选，仅在 data/test 为空时使用）")
    parser.add_argument("--test-dir", default=str(Path("data") / "test"), help="测试集目录")
    parser.add_argument("--size", type=int, default=48, help="输入尺寸")
    parser.add_argument("--min-face", type=int, default=64, help="最小人脸阈值")
    parser.add_argument("--batch", type=int, default=64, help="batch size")
    parser.add_argument("--epochs", type=int, default=30, help="训练轮数")
    parser.add_argument("--lr", type=float, default=1e-3, help="学习率")
    parser.add_argument("--model-out", default="", help="模型输出路径（默认 models/emotion_cnn_v2_时间戳.keras）")
    parser.add_argument("--rebuild-test", action="store_true", help="强制重建测试集")
    args = parser.parse_args()

    train_dir = Path(args.train_dir)
    test_src = Path(args.test_src)
    test_dir = Path(args.test_dir)

    # Setup logging
    logger, log_file = setup_logging(Path("logs"))
    logger.info("=" * 60)
    logger.info("Emotion Recognition Training v2")
    logger.info(f"Train dir: {train_dir}")
    logger.info(f"Test dir: {test_dir}")

    # Validate train set
    if not train_dir.exists():
        raise SystemExit(f"训练集不存在: {train_dir}")
    has_train_images = any(p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"} for p in train_dir.rglob("*"))
    if not has_train_images:
        raise SystemExit(f"训练集为空: {train_dir}")

    # Validate/build test set
    need_test = args.rebuild_test or (not test_dir.exists())
    if not need_test and test_dir.exists():
        any_png = any(p.suffix.lower() in {".png", ".jpg", ".jpeg"} for p in test_dir.rglob("*") if p.is_file())
        need_test = not any_png

    if need_test:
        if test_src.exists():
            total, ok, no_face = prepare_test_set(test_src, test_out=test_dir, size=args.size, min_face=args.min_face)
            logger.info(f"Test set built from {test_src}: total={total}, ok={ok}, no_face={no_face}")
        else:
            raise SystemExit(f"测试集目录 {test_dir} 为空，且备选源 {test_src} 不存在。请将 FER2013 CSV 解析到 data/test/ 或用 --test-src 指定源目录")

    # Compute class weights
    class_weights = compute_class_weights(train_dir)
    logger.info("Class weights:")
    for i, cls in enumerate(CLASSES):
        logger.info(f"  {cls}: {class_weights[i]:.4f}")

    # Build datasets
    train_ds, test_ds = make_datasets(train_dir=train_dir, test_dir=test_dir, size=args.size, batch=args.batch)

    # Build model
    model = build_model(size=args.size, num_classes=len(CLASSES))
    model.summary(print_fn=lambda x: logger.info(x))

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=float(args.lr)),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1),
    ]

    logger.info(f"Start training: epochs={args.epochs}, batch={args.batch}, lr={args.lr}")
    t0 = time.time()
    history = model.fit(
        train_ds,
        validation_data=test_ds,
        epochs=int(args.epochs),
        callbacks=callbacks,
        class_weight=class_weights,
    )
    elapsed = time.time() - t0
    logger.info(f"Training done in {elapsed:.1f}s ({elapsed/60:.1f} min)")

    # Log best epoch metrics
    best_epoch = int(np.argmax(history.history["val_accuracy"]) + 1)
    best_acc = float(np.max(history.history["val_accuracy"]))
    logger.info(f"Best epoch: {best_epoch}, val_accuracy: {best_acc:.4f}")

    # Save model with timestamp
    if args.model_out:
        model_out = Path(args.model_out)
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_out = Path("models") / f"emotion_cnn_v2_{ts}.keras"
    model_out.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(model_out))
    logger.info(f"Model saved: {model_out}")

    # Also save as the default model for emotion_recognition.py
    default_model = Path("models") / "emotion_cnn.keras"
    model.save(str(default_model))
    logger.info(f"Default model updated: {default_model}")

    # Evaluate
    acc, f1m = evaluate_model(model, test_ds, logger)
    logger.info(f"Log saved to: {log_file}")

    # Print summary to stdout
    print(f"\n{'='*50}")
    print(f"Training complete: acc={acc:.4f}, macro-F1={f1m:.4f}")
    print(f"Model: {model_out}")
    print(f"Log: {log_file}")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
