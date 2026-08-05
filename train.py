#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
表情识别训练脚本 v3 — FER+ 清洗标签 + 标准 train/val/test 三段划分 + 诚实评估

数据划分（data/ 下三份互斥）：
  train/  —— FER2013 官方 Training（FER+ 重标注，多数票>=5/10）+ 自己采集样本
  val/    —— FER2013 官方 PublicTest（FER+ 重标注），仅用于早停/调参/选模型
  test/   —— FER2013 官方 PrivateTest（FER+ 重标注），训练结束后只评估一次

注意：验证集和测试集完全分离，测试集绝不参与早停、调参或模型选择。
"""
import argparse
from pathlib import Path
import time
import logging
import json
from datetime import datetime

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


def compute_class_weights(train_dir: Path, mode: str = "sqrt", max_weight: float = 10.0):
    """
    类别权重。
    mode="balanced":  w = total / (n_classes * count)  —— 完全平衡，但对极少数类过激
    mode="sqrt"    :  w = min(sqrt(balanced), max)      —— 温和加权，避免少数类被过度预测
    """
    counts = {}
    for cls in CLASSES:
        cls_dir = train_dir / cls
        counts[cls] = len(list(cls_dir.glob("*.png"))) + len(list(cls_dir.glob("*.jpg"))) + len(list(cls_dir.glob("*.jpeg")))

    total = sum(counts.values())
    n_classes = len(CLASSES)
    weights = {}
    for i, cls in enumerate(CLASSES):
        base = (total / (n_classes * counts[cls])) if counts[cls] > 0 else max_weight
        if mode == "sqrt":
            weights[i] = min(base ** 0.5, max_weight)
        else:
            weights[i] = min(base, max_weight)
    return weights


def make_datasets(train_dir: Path, val_dir: Path, test_dir: Path, size: int = 48, batch: int = 64):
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
    val_ds = keras.utils.image_dataset_from_directory(
        str(val_dir),
        labels="inferred",
        label_mode="int",
        color_mode="grayscale",
        class_names=CLASSES,
        image_size=(size, size),
        batch_size=batch,
        shuffle=False,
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

    # Apply rescale + augmentation to train, rescale only to val/test
    train_ds = train_ds.map(lambda x, y: (rescale(augmentation(x, training=True)), y)).prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.map(lambda x, y: (rescale(x), y)).prefetch(tf.data.AUTOTUNE)
    test_ds = test_ds.map(lambda x, y: (rescale(x), y)).prefetch(tf.data.AUTOTUNE)
    return train_ds, val_ds, test_ds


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
    parser.add_argument("--val-dir", default=str(Path("data") / "val"), help="验证集目录（仅用于早停/调参）")
    parser.add_argument("--test-dir", default=str(Path("data") / "test"), help="测试集目录（最后只评估一次）")
    parser.add_argument("--size", type=int, default=48, help="输入尺寸")
    parser.add_argument("--batch", type=int, default=64, help="batch size")
    parser.add_argument("--epochs", type=int, default=40, help="训练轮数")
    parser.add_argument("--lr", type=float, default=1e-3, help="学习率")
    parser.add_argument("--class-weight-mode", choices=["sqrt", "balanced"], default="sqrt",
                        help="类别权重策略：sqrt=温和（默认），balanced=完全平衡但可能过度预测少数类")
    parser.add_argument("--model-out", default="", help="模型输出路径（默认 models/emotion_cnn_v3_时间戳.keras）")
    args = parser.parse_args()

    train_dir = Path(args.train_dir)
    val_dir = Path(args.val_dir)
    test_dir = Path(args.test_dir)

    # Setup logging
    logger, log_file = setup_logging(Path("logs"))
    logger.info("=" * 60)
    logger.info("Emotion Recognition Training v3 (FER+ labels, train/val/test split)")
    logger.info(f"Train dir: {train_dir}")
    logger.info(f"Val dir:   {val_dir}")
    logger.info(f"Test dir:  {test_dir}")

    # Validate train/val/test sets
    for name, d in [("训练集", train_dir), ("验证集", val_dir), ("测试集", test_dir)]:
        if not d.exists():
            raise SystemExit(f"{name}不存在: {d}（可用 --{name} 指定）")
        has_imgs = any(p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"} for p in d.rglob("*"))
        if not has_imgs:
            raise SystemExit(f"{name}为空: {d}")

    # Compute class weights
    class_weights = compute_class_weights(train_dir, mode=args.class_weight_mode)
    logger.info("Class weights:")
    for i, cls in enumerate(CLASSES):
        logger.info(f"  {cls}: {class_weights[i]:.4f}")

    # Build datasets (train/val/test 三份互斥)
    train_ds, val_ds, test_ds = make_datasets(train_dir=train_dir, val_dir=val_dir, test_dir=test_dir, size=args.size, batch=args.batch)

    # Build model
    model = build_model(size=args.size, num_classes=len(CLASSES))
    model.summary(print_fn=lambda x: logger.info(x))

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=float(args.lr)),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=6, restore_best_weights=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1),
    ]

    logger.info(f"Start training: epochs={args.epochs}, batch={args.batch}, lr={args.lr}")
    t0 = time.time()
    # 早停/调参只看 val，test 不进入训练循环
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=int(args.epochs),
        callbacks=callbacks,
        class_weight=class_weights,
    )
    elapsed = time.time() - t0
    logger.info(f"Training done in {elapsed:.1f}s ({elapsed/60:.1f} min)")

    # Log best epoch metrics (基于验证集)
    best_epoch = int(np.argmax(history.history["val_accuracy"]) + 1)
    best_acc = float(np.max(history.history["val_accuracy"]))
    logger.info(f"Best epoch: {best_epoch}, val_accuracy: {best_acc:.4f}")

    # Save training history (val curve 用于观察是否过拟合)
    hist_path = Path("logs") / f"history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    hist_path.write_text(
        json.dumps({"epoch": list(range(1, len(history.history["accuracy"]) + 1)),
                    "train_accuracy": history.history["accuracy"],
                    "val_accuracy": history.history["val_accuracy"],
                    "train_loss": history.history["loss"],
                    "val_loss": history.history["val_loss"]}, indent=2),
        encoding="utf-8")
    logger.info(f"History saved: {hist_path}")

    # Save model with timestamp
    if args.model_out:
        model_out = Path(args.model_out)
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_out = Path("models") / f"emotion_cnn_v3_{ts}.keras"
    model_out.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(model_out))
    logger.info(f"Model saved: {model_out}")

    # Also save as the default model for emotion_recognition.py
    default_model = Path("models") / "emotion_cnn.keras"
    model.save(str(default_model))
    logger.info(f"Default model updated: {default_model}")

    # 训练结束后才用测试集做一次诚实评估（不参与任何调参/选模型）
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
