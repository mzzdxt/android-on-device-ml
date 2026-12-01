# 实验 06 对照浮点和 INT8 花卉模型

使用[实验 03](../03-train-three-classes/README.md)的同一权重与随机拆分。模型内部启用 INT8，保持浮点输入输出。使用同一批 75 张独立测试图验证分类效果，然后在 Android 模拟器上验证时间采集和运行路径。

## 生成 INT8 和比较测试集

用实验 03 的 Python 3.12、TensorFlow 2.16.2 环境，假设训练结果存在 `/tmp/edge-flowers/trained`。转换使用该版本的 TFLiteConverter，并验证数据拆分与第 03 篇记录一致。

```sh
python labs/06-int8-quantization/quantize.py \
  /tmp/edge-flowers/flower_photos.tgz /tmp/edge-flowers/trained /tmp/edge-flowers/int8
cp /tmp/edge-flowers/trained/android-assets/* app/lab-assets/
cp /tmp/edge-flowers/int8/flowers-int8.tflite app/lab-assets/
```

脚本只用训练集每类 30 张作校准，两个模型在相同的 75 张测试图上评估。

## Android 计时

在当前代码安装 APK 与调试测试 APK。模拟器上需要显式传 `allow_emulator true`。连接实体手机时去掉这一参数，并用 `ANDROID_SERIAL` 定位设备。

```sh
./gradlew :app:installDebug :app:installDebugAndroidTest
adb shell am instrument -w -r -e model benchmark -e allow_emulator true \
  dev.edgelearning.classifier.test/dev.edgelearning.classifier.PreprocessingProbe \
  > /tmp/edge-flowers/benchmark.txt
python labs/06-int8-quantization/summarize_device.py /tmp/edge-flowers/benchmark.txt
```

三轮配对，交换先后顺序。每次分别计会话初始化、首次执行和预热 10 次后 60 次推理。热态数字含写入缓冲区、执行、读取分数。每个模型 180 次热态测量，日志保留每次耗时、设备标志和系统热状态。

## 记录

| 指标 | Float32 | 内部 INT8 |
| --- | ---: | ---: |
| 模型文件大小 | 1,607,492 B | 624,056 B |
| 测试集正确数量 | 67 / 75 | 62 / 75 |
| AVD 热态中位数 | 2.31 ms | 2.03 ms |
| AVD 热态 P95 | 3.69 ms | 3.30 ms |

模型与准确率来自同一次 Python 对照。时间来自 Pixel 2 AVD（Android 14 / API 34、x86_64，LiteRT 2.3.0 CPU）。当前报告使用模拟器时间。目标设备的 CPU、GPU 或 NPU 收益要另外测。

[量化与准确率](results/python-accuracy.json) · [Android 原始记录](results/android14-emulator.txt) · [统计摘要](results/android14-emulator-summary.json)
