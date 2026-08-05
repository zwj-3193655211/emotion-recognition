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
├── train.py                 # 训练 + 评估（train/val/test 三段）
├── build_dataset.py         # 从图片文件夹采集人脸并打标签
├── run.bat                  # 一键启动入口
├── requirements.txt         # 依赖
├── config.json              # 运行配置（haar + cnn）
├── data/                    # 标准预处理数据（48x48 灰度，按类别子目录）
│   ├── train/               #   训练集：FER+ 重标注的 FER2013 Training + 自己采集样本
│   ├── val/                 #   验证集：FER2013 PublicTest（仅早停/调参，不参与最终评估）
│   └── test/                #   测试集：FER2013 PrivateTest（训练结束只评估一次）
├── raw/                     # 原始数据存档（只读，训练脚本不依赖）
│   ├── fer2013new.csv       #   FER+ 重标注标签（微软官方，10人投票）
│   ├── fer2013_original/    #   被清洗丢弃的样本（弱一致/非人脸，保留原始标签）+ 自采样本备份
│   └── test_dataset_examples/  # 原 test_dataset 示例图片（已归档）
├── models/                  # 训练好的 .keras 模型
├── logs/                    # 训练日志 + 每轮 history json
└── outputs/                 # 预测/截图输出
```

### 数据集说明

- 图片本体来自 FER2013（已全部预处理为 48x48 灰度 PNG，文件名 `fer_<索引>.png`）。
- **标签使用 FER+（微软官方 10 人重标注）**：比原版单标签干净得多。清洗规则：多数票 ≥5/10 保留，
  票数过低 / 未知 / 非人脸样本丢弃，contempt 归入其余 7 类中票数最高者。
- 划分：`train`=官方 Training（25423 张 + 自己采集 14 张）、`val`=PublicTest（3235 张）、
  `test`=PrivateTest（3174 张），三份互斥，测试集绝不参与训练/调参。
- 自己用摄像头/图片采集的样本（`<label>_<时间戳>.png`）只进入 `data/train/`。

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

- 早停 / 学习率调整只看 `data/val`（验证集）
- 训练结束后才用 `data/test` 做一次诚实评估（accuracy / macro-F1 / 混淆矩阵）
- 保存 `models/emotion_cnn_v3_<时间戳>.keras` 并同步为 `models/emotion_cnn.keras`
- 每轮 train/val 曲线保存到 `logs/history_<时间戳>.json`

### 5) 单张图片预测

```bash
venv\Scripts\python.exe predict_image.py --image raw\test_dataset_examples\happy\happy_000.jpg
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
