# 表情识别（最优版）

本项目已精简为“最优可用版本”：Haar 人脸检测 + DeepFace 表情分类，面向直接运行与演示。

## 方案总结

- 人脸检测：OpenCV Haar Cascade（本地自带，无需额外权重）
- 表情分类：DeepFace 预训练模型（首次使用可能会下载权重，之后离线可用）
- 输出形式：
  - 摄像头实时识别：窗口内叠加表情标签与置信度
  - 单张图片识别：输出检测框与表情，并保存可视化图片

## 目录结构

```
emotion-recognition/
├── emotion_recognition.py   # 摄像头实时识别（入口）
├── predict_image.py         # 单图预测与可视化
├── train.py                 # 训练 + 评估
├── build_dataset.py         # 从图片文件夹采集人脸并打标签
├── run.bat                  # 一键启动入口
├── requirements.txt         # 依赖
├── config.json              # 运行配置（haar + deepface）
├── data/                    # 训练/测试数据（train/ test/，按类别子目录）
├── test_dataset/            # 示例图片
├── models/                  # 训练好的 .keras 模型
├── logs/                    # 训练日志
└── outputs/                 # 预测/截图输出
```

## 快速运行

### 1) 安装依赖

```bash
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2) 启动摄像头实时识别（默认全屏）

```bash
venv\Scripts\python.exe emotion_recognition.py
```

指定摄像头 ID / 窗口模式 / 适配方式：

```bash
venv\Scripts\python.exe emotion_recognition.py 1
venv\Scripts\python.exe emotion_recognition.py --no-fullscreen
venv\Scripts\python.exe emotion_recognition.py --fit stretch   # 拉满屏幕（变形）；默认 letterbox 保持比例
```

窗口控制：

- q：退出
- s：截图（保存到 outputs/screenshots/）
- f：切换全屏 / 窗口
- L：切换 letterbox（保持比例留黑边）↔ stretch（拉满变形）
- TAB：显示/隐藏帮助菜单
- 0~6：把当前最大人脸裁剪并保存到 data/train/<label>/

### 3) 收集真实人脸做训练集

把任意含人脸的图片丢进一个文件夹（例如 `photos/`），运行：

```bash
venv\Scripts\python.exe build_dataset.py --input photos
```

交互：每张人脸弹出窗口，按 `0-6` 标签并保存，`n/空格` 跳过，`p` 上一张，`a` 用模型自动猜，`q` 退出。
输出已标准化为 48x48 灰度，直接进 `data/train/<label>/`。

### 4) 训练 + 固定测试集评估

```bash
venv\Scripts\python.exe train.py --epochs 40 --batch 64
```

训练结束自动评估 accuracy / macro-F1 / 混淆矩阵，并保存 `models/emotion_cnn.keras`。

### 5) 单张图片预测

```bash
venv\Scripts\python.exe predict_image.py --image test_dataset\happy\happy_000.jpg
```

输出可视化图片默认保存到 `outputs/`。

## 支持的表情类别

`angry, disgust, fear, happy, sad, surprise, neutral`

## 配置说明

`config.json` 当前只用于记录默认运行方式（本最优版只使用 haar + deepface）。如需改动默认 detector/classifier，可编辑：

- default_detector
- default_classifier

## 常见问题

- 摄像头打不开：检查系统权限，或尝试 `emotion_recognition.py 1` 切换摄像头 ID
- 第一次运行很慢：DeepFace 可能在初始化/下载权重，等待完成后会明显变快
- 全屏有黑边：默认 letterbox 保持画面比例；按 `L` 切换为 stretch 可拉满（会轻微变形）
