# 实验 04 比较 Android 和 iOS 的同源模型

使用[实验 03](../03-train-three-classes/README.md)的 TensorFlow SavedModel 和三张固定测试图。Android 用 LiteRT，iOS 用 Core ML，最终都调用 KMP 模块里的 Top‑3 和标签映射。Android 构建复用 JVM 产物。iOS 模拟器用 Kotlin/Native 静态框架和一个最小 Swift App。

## 准备 Android 数据

完成实验 03 的训练与 Android 资产安装。用当前代码重新构建 Android 调试 APK 和调试测试 APK。在根目录执行：

```sh
./gradlew :app:installDebug :app:installDebugAndroidTest
adb shell am instrument -w -r -e model flowers \
  dev.edgelearning.classifier.test/dev.edgelearning.classifier.PreprocessingProbe \
  > /tmp/edge-flowers/android.txt
```

日志现在会同时打印按类索引排列的分数和由共享 Kotlin 返回的排名。

## 生成并在 iOS 模拟器运行

使用 macOS、带 iOS 模拟器运行时的 Xcode、JDK 17，以及实验 03 的 Python 3.12 环境。实测用 Core ML Tools 8.3.0。若输出路径已存在，换一个空目录以保留上一次模型。

```sh
python -m pip install 'coremltools==8.3.0'
python labs/04-kmp-ios-parity/export_coreml.py \
  /tmp/edge-flowers/trained /tmp/edge-flowers/ios-assets
xcrun simctl list devices available
xcrun simctl boot SIMULATOR_UDID
labs/04-kmp-ios-parity/run_ios_simulator.sh \
  /tmp/edge-flowers/ios-assets SIMULATOR_UDID /tmp/edge-flowers/ios.json
```

替换命令中的 SIMULATOR_UDID。脚本根据 Mac 选择 iOS 模拟器的框架架构，链接 Swift，安装 App 并导出结果。iOS 最小 App 读取固定的小端 Float32 张量，用 Core ML 的 CPU 路径计算分数。当前结果由 Intel Mac 和 iOS 17.5 模拟器产生。

```sh
python labs/04-kmp-ios-parity/compare.py \
  /tmp/edge-flowers/trained/metrics.json \
  /tmp/edge-flowers/android.txt /tmp/edge-flowers/ios.json
```

## 结果

Pixel 2 AVD（Android 14、x86_64、CPU）与 iPhone 15 Pro 模拟器（iOS 17.5、x86_64、CPU）在三个固定样本上均得到和 Python 参考相同的 Top‑3。Android 的最大绝对差是约 6.33e-7，iOS 是约 6.85e-7。分数检查使用 1e-5 绝对容差和 1e-4 相对容差。输入相册的解码一致性和真实硬件性能适合在单独实验里采样。

[Android 原始日志](results/android14.txt) · [iOS 原始结果](results/ios17-5.json) · [对照摘要](results/comparison.json)
