# 实验 01 在 Android 上运行第一次离线推理

使用一张固定照片和一个预训练分类模型，在 Android 上得到可核对的 Top‑3。实验可在真机或支持 `arm64-v8a`、`armeabi-v7a`、`x86_64` 的 Android 模拟器中运行。

## 环境和运行步骤

需要 JDK 17、Android SDK Platform 36、Python 3、`curl` 和 Android API 24 或更新版本的运行设备。初次构建会下载 Gradle 和 Maven 依赖，模型也只在准备阶段下载。模型、标签和照片都随 APK 安装。

在仓库根目录执行：

```sh
python3 labs/01-first-inference/prepare_assets.py
./gradlew :app:assembleDebug
```

如果你已经从下面的模型来源下载文件，准备脚本也接受本地副本：

```sh
python3 labs/01-first-inference/prepare_assets.py --model-file /path/to/efficientnet_lite0.tflite
```

用 Android Studio 打开仓库根目录，选择 `app` 并运行。也可以用命令行在已连接的设备上安装和启动：

```sh
./gradlew :app:installDebug
adb shell am start -n dev.edgelearning.classifier/.MainActivity
```

打开应用后点击「运行分类」。界面应显示三项，第一项应为 `Labrador retriever`。用下面的命令可以看到界面背后的原始索引和分数：

```sh
adb logcat -d -s EdgeClassifier:I
```

## 参考结果

2026-12-01 在 Pixel 2 AVD（Android 14 / API 34、x86_64）中开启飞行模式后运行，得到以下结果。界面将分数显示为百分比。
[查看运行截图](results/android-14-top3.png)

| 排名 | 索引 | 标签 | Logcat 分数 |
| --- | ---: | --- | ---: |
| 1 | 208 | Labrador retriever | 0.43051738 |
| 2 | 211 | vizsla | 0.030970255 |
| 3 | 207 | golden retriever | 0.030161452 |

## 输入和输出约定

| 项目 | 实验使用的值 |
| --- | --- |
| 模型 | EfficientNet‑Lite0，MediaPipe 发布的 Float32 第 1 版 |
| 输入 | 一张 RGB 图片，缩放为 224 × 224，按 NHWC 排列成 `float32[1, 224, 224, 3]` |
| 归一化 | 每个通道使用 `(channel - 127.5) / 127.5` |
| 输出 | `float32[1, 1000]`，输出层为 Softmax，按模型所附标签文件的原始顺序映射 |
| 推理后端 | LiteRT 2.3.0 的 `CompiledModel`，CPU |

## 验收

- 断网时，点「运行分类」仍然能得到三个结果。
- Logcat 中 Top‑1 的索引为 `208`，标签是 `Labrador retriever`。
- 同一设备上再运行一次，三个类别的顺序保持一致。
- 把 `.take(3)` 改成 `.take(5)` 后，前面三项保持一致。

输入缩放、通道归一化、LiteRT 调用和 Top‑3 逻辑都在 [LiteRtClassifier.kt](../../app/src/main/java/dev/edgelearning/classifier/LiteRtClassifier.kt)。

## 素材

- 模型来自 Google MediaPipe 的官方模型仓库，附带有序标签。 [官方示例中的模型地址](https://github.com/google-ai-edge/mediapipe-samples-web/blob/main/src/tasks/image-classifier.ts) · [模型文件](https://storage.googleapis.com/mediapipe-models/image_classifier/efficientnet_lite0/float32/1/efficientnet_lite0.tflite)
- 样本照片为 *YellowLabradorLooking new.jpg*，摄影者 Elf，编辑 Djmirko 和 FT2。仓库中的 JPEG 来自 TensorFlow 的镜像，使用 CC BY-SA 3.0。应用推理时将照片缩放为正方形。 [Wikimedia Commons 来源](https://commons.wikimedia.org/wiki/File:YellowLabradorLooking_new.jpg) · [许可](https://creativecommons.org/licenses/by-sa/3.0/) · [TensorFlow 镜像](https://storage.googleapis.com/download.tensorflow.org/example_images/YellowLabradorLooking_new.jpg)
