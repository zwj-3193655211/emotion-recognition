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
├── emotion_recognition.py   # 摄像头实时识别（最优版入口）
├── predict_image.py         # 单图预测与可视化
├── requirements.txt         # 依赖
├── config.json              # 运行配置（当前默认 haar + deepface）
├── test_dataset/            # 示例图片（按类别目录组织）
└── outputs/                 # 单图预测可视化输出
```

## 快速运行

### 1) 安装依赖

```bash
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2) 启动摄像头实时识别

```bash
venv\Scripts\python.exe emotion_recognition.py
```

指定摄像头 ID：

```bash
venv\Scripts\python.exe emotion_recognition.py 1
```

窗口控制：

- q：退出
- s：截图（保存到 screenshots/）

### 3) 单张图片预测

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
