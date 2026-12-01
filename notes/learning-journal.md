# Android 端侧深度学习实验日志

## 2026-12-01 第一次离线推理

EfficientNet‑Lite0 的模型文件包含 TFLite 图和元数据。核对模型结构时确认，输入为 `float32[1, 224, 224, 3]`，输出为 `float32[1, 1000]`，最后一个算子是 Softmax。模型附带的标签文件名是 `labels_without_background.txt`，从第一个类别开始计数。把标签索引和文件里的行号一起核对，可以及时发现多插了一个背景标签造成的偏移。

Pixel 2 模拟器运行 Android 14（x86_64）。飞行模式下连续分类两次，Top‑3 的类别顺序和 Logcat 原始分数一致。第一项为 `Labrador retriever`，索引 208，分数 0.43051738。[实验步骤和完整结果](../labs/01-first-inference/README.md)

## 2026-12-01 Python 和 Android 输入对照

复用 Android 缩放后的 RGB 字节后，Kotlin 和 NumPy 得到的 Float32 输入完全相同。Android 的 LiteRT 与 Python 的 TensorFlow Lite Interpreter 在 CPU 上运行同一模型，1000 个输出的最大绝对差约为 `4.17e-7`。只把归一化改成除以 255 时，前 3 的索引都没变。以后换模型时，回归对照应保留固定图片和完整分数向量。[实验 02 和实测数据](../labs/02-preprocessing-parity/README.md)

## 三类花卉模型的训练和部署

冻结 MobileNetV2 骨干后训练 3,843 个分类层参数。第 8 轮训练样本全对，验证集为 55/60，Keras 和 LiteRT 在独立测试集上同为 67/75。Android 14 模拟器的三个固定测试样本通过数值对照。后续跨平台实验沿用同一个训练产物和同一批固定输入。[实验 03 和实测数据](../labs/03-train-three-classes/README.md)

## KMP 和 iOS 跨平台对照

同一个 TensorFlow 推理入口分别导出 LiteRT 和 Core ML。Core ML 转换需要取出一个确定的推理函数，并在转换过程中持有 SavedModel 对象。Kotlin 负责标签和排序。Android 14 与 iOS 17.5 模拟器在三个固定样本上 Top‑3 一致，分别相对 Python 基线记录了最大分数偏差。[实验 04](../labs/04-kmp-ios-parity/README.md)

## CameraX 的相机帧和结果更新

软件相机输出的分析帧分辨率为 640 × 480，方向标记为 90 度。启用额外等待后，收到的分析帧间隔变大。该时间戳反映已分析帧的节奏；预览帧率和模型推理耗时需要分别测。[实验 05](../labs/05-camera-backpressure/README.md)

## INT8 量化对照

从训练集抽 90 张校准，仍用 75 张独立图片测试。INT8 文件小约 61%，测试集从 67/75 降到 62/75，净变化出现在雏菊。Android 14 模拟器完成了两版的会话初始化、首次推理和热态测量。延迟结果限定在这次模拟器运行。[实验 06](../labs/06-int8-quantization/README.md)

## 人脸打码的时序和坐标

Android 14 模拟器离线检测到样本照片的人脸。两秒素材中，500 ms 间隔只在 0 ms 检测到脸，125 ms 间隔在 0、125、750、875 ms 都返回框。先核对是否取到有脸的画面，再统计检测和遮挡覆盖。[实验 07](../labs/07-face-mosaic/README.md)

## 专用分类和视觉语言模型选型

在同一 Intel Mac 上用同四张 PNG 比较花卉模型和 SmolVLM。拉布拉多在闭集分类中被归为雏菊；视觉语言模型能描述狗站在草地上，在四选一提示下却答蒲公英。分类器记录热态执行，视觉语言模型记录每次启动进程到完整生成，时间各按对应口径解读。[实验 08](../labs/08-classifier-vs-vlm/README.md)
