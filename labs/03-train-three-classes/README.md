# 实验 03 训练三类花卉模型并部署到 Android

从三个固定类别的公开数据开始，用预训练的 MobileNetV2 提取特征，训练一个新的三类分类层。保留数据拆分、模型和两端预测分数，下一篇可用同一个训练产物对照 iOS。

## 准备与训练

需要 Python 3.12、TensorFlow 2.16.2、Pillow 12.3.0，以及[实验 01 的 Android 工程环境](../01-first-inference/README.md)。以下命令从仓库根目录执行，训练产物放在临时目录，Android 资产放在 Git 忽略的 `app/lab-assets/`。

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install 'tensorflow==2.16.2' 'keras==3.15.1' 'Pillow==12.3.0'
mkdir -p /tmp/edge-flowers
curl -fL https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz \
  -o /tmp/edge-flowers/flower_photos.tgz
python labs/03-train-three-classes/train.py \
  /tmp/edge-flowers/flower_photos.tgz /tmp/edge-flowers/trained
```

Keras 默认从官方地址下载 ImageNet 权重。如本机 Python 证书配置影响下载，可以用 `curl` 下载[同一份权重](https://storage.googleapis.com/tensorflow/keras-applications/mobilenet_v2/mobilenet_v2_weights_tf_dim_ordering_tf_kernels_0.35_96_no_top.h5)，然后加 `--weights /path/to/weights.h5`。照片归档带有原始许可和作者信息。实验的固定图片从公开数据按 [split.json](results/split.json) 生成。[数据集出处](https://www.tensorflow.org/tutorials/images/classification#download_and_explore_the_dataset)

每类固定抽样 70 张训练、20 张验证、25 张测试，用文件哈希排除完全相同的副本。测试集只在确定模型后评分。训练保存 `flowers.keras`、可执行签名的 `saved-model/`、`metrics.json` 和 `split.json`。可部署资产包括 `.tflite`、标签表和三个预先选定的测试 PNG。

## 在同一 Android App 上验证

已经跑过实验 01 的环境可以直接拷贝训练资产。连接单台 Android 设备或模拟器，多设备时用 `ANDROID_SERIAL` 指定目标。

```sh
python labs/01-first-inference/prepare_assets.py
cp /tmp/edge-flowers/trained/android-assets/* app/lab-assets/
./gradlew :app:installDebug :app:installDebugAndroidTest
adb shell am instrument -w -r -e model flowers \
  dev.edgelearning.classifier.test/dev.edgelearning.classifier.PreprocessingProbe \
  > /tmp/edge-flowers/android.txt
python labs/03-train-three-classes/verify_android.py \
  /tmp/edge-flowers/trained/metrics.json /tmp/edge-flowers/android.txt
```

图像进模型前缩为 `96 × 96`，按 RGB 读入 `float32[1,96,96,3]`，逐通道映射到 `[-1, 1]`。模型按 `daisy`、`dandelion`、`sunflowers` 输出三个分数。安装包含花卉资产的 App 后，也可以从相册选入一张花卉照片，点「用花卉模型分类」。三个测试 PNG 的输入尺寸已固定，用于隔离平台的 JPEG 解码和缩放差异。

## 实测记录

环境为 Intel Mac（Python 3.12、TensorFlow 2.16.2、Keras 3.15.1、Pillow 12.3.0）与飞行模式下的 Pixel 2 AVD（Android 14 / API 34、x86_64、LiteRT 2.3.0 CPU）。8 轮训练完成后，训练准确率 100%，验证准确率 55/60，测试准确率 67/75。Keras 和 LiteRT 对 75 张测试图的准确率一致，分数的最大绝对差约为 0.00000462。Float32 模型大小 1,607,492 字节。

三张固定样本的 Android 第一名分别为雏菊 99.49%、蒲公英 93.25%、向日葵 93.11%。所有 9 个分数都满足与 Python 对照的容差。 [训练和测试结果](results/metrics.json) · [Android 原始日志](results/android14.txt)
