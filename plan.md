## 目标
在摄像头模式下完成「采集 → 标准化处理 → 打标签 → 写入训练集」，并提供一个统一训练程序：每次训练结束自动用固定测试集评估并保存模型。

## 目录结构（精简且固定）
- data/
  - train/
    - angry/ disgust/ fear/ happy/ sad/ surprise/ neutral/
  - test/
    - angry/ disgust/ fear/ happy/ sad/ surprise/ neutral/
- outputs/
  - screenshots/
  - preds/
- test_dataset/（固定外部/网络数据集的原始样例，用于构建 data/test）
- models/
  - emotion_cnn.keras

说明：
- 摄像头采集只写入 data/train（已标准化到同一尺寸与灰度）。
- test_dataset 保留为“只读”固定测试集源；训练程序会在首次运行时构建 data/test（标准化后缓存），后续训练直接复用，保证可比性。

## 摄像头采集（emotion_recognition.py）
交互要求：
- 在摄像头窗口获得焦点后：
  - 按 0~6：把当前最大人脸裁剪 → 灰度化 → resize → 保存到 data/train/<label>/
  - 按 s：保存整帧截图到 outputs/screenshots/（同时在画面上提示保存成功/失败原因）
  - 按 q：退出

标准化策略（训练一致性优先）：
- 人脸：Haar 检测，取最大框
- 裁剪：按框裁剪
- 预处理：灰度 + resize(48,48) + equalizeHist（可选）
- 保存：PNG（避免 JPEG 多次压缩）

## 训练与评估（train.py：一个程序完成）
功能：
- 自动准备测试集：
  - 若 data/test 不存在或为空：从 test_dataset 构建（同一套人脸裁剪与标准化）
- 训练：
  - 从 data/train 读取
  - 轻量 CNN（48x48x1，7 类）
  - 训练结束保存 models/emotion_cnn.keras
- 评估：
  - 在 data/test 上计算 accuracy、macro-F1、混淆矩阵
  - 输出到终端；可选把混淆矩阵保存到 outputs/

运行方式：
- 采集：venv\Scripts\python.exe emotion_recognition.py
- 训练+评估：venv\Scripts\python.exe train.py

## 里程碑
M1：摄像头采集写入训练集（含成功提示与标准化）
M2：train.py 训练 + 固定测试集评估 + 保存模型
M3：训练数据质量与流程优化（类别均衡、去重、失败样本统计、阈值/参数可配置）
