# Android 端侧深度学习实验日志

## 2026-12-01 第一次离线推理

EfficientNet‑Lite0 的模型文件包含 TFLite 图和元数据。核对模型结构时确认，输入为 `float32[1, 224, 224, 3]`，输出为 `float32[1, 1000]`，最后一个算子是 Softmax。模型附带的标签文件名是 `labels_without_background.txt`，从第一个类别开始计数。把标签索引和文件里的行号一起核对，可以及时发现多插了一个背景标签造成的偏移。

Pixel 2 模拟器运行 Android 14（x86_64）。飞行模式下连续分类两次，Top‑3 的类别顺序和 Logcat 原始分数一致。第一项为 `Labrador retriever`，索引 208，分数 0.43051738。[实验步骤和完整结果](../labs/01-first-inference/README.md)

下一篇使用这张照片保留一份参考输入和输出，分别检查 RGB 顺序和归一化，定位预处理引起的偏差。
