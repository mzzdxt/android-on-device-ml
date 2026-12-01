# 实验 02 对比 Python 和 Android 的图像预处理

本实验沿用第一篇的 EfficientNet‑Lite0 和拉布拉多照片。导出 Android 缩放后的 RGB 字节、送进模型的 Float32 数组以及输出的 1000 个分数。Python 先用同一份 RGB 字节复算，再分别改变归一化、颜色顺序和读图缩放流程。

## 获取 Android 数据

准备 [实验 01](../01-first-inference/README.md) 的模型和 Android 开发环境。连接一个 Android 设备或模拟器，用 `adb devices` 检查连接状态。以下命令在仓库根目录执行。

```sh
./gradlew :app:installDebug :app:installDebugAndroidTest
./labs/02-preprocessing-parity/capture_android.sh /tmp/edge-preprocessing
```

实验工具在调试测试 APK 里，使用 App 的同一套缩放、归一化和推理代码。多台设备同时在线时，用 `ANDROID_SERIAL` 指定同一个目标。

| 文件 | 内容 |
| --- | --- |
| `resize-rgb.bin` | `224 × 224 × 3` 字节，从左到右、从上到下，每个像素按 RGB 排列 |
| `input-f32le.bin` | 同一尺寸的输入，元素为小端 Float32，逻辑形状 `[1, 224, 224, 3]` |
| `output-f32le.bin` | 1000 个小端 Float32 模型分数，索引与标签文件一致 |

## 用 Python 逐层对照

创建 Python 3.12 虚拟环境。支持 LiteRT Python wheel 的平台可以安装 `ai-edge-litert`。

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install numpy Pillow ai-edge-litert
```

用于复测的 Intel Mac 环境安装的是 `tensorflow==2.16.2` 和 `Pillow==12.3.0`，脚本会使用 TensorFlow 附带的 LiteRT Interpreter。可用 `python -m pip install 'tensorflow==2.16.2' 'Pillow==12.3.0'` 配置该环境。[LiteRT Python 运行方式](https://developers.google.com/edge/litert/microcontrollers/python)

```sh
python labs/02-preprocessing-parity/compare_inputs.py /tmp/edge-preprocessing
```

脚本要求同一份 RGB 字节在两端得到完全相同的输入张量，并对全部 1000 个原始分数检查绝对容差 `1e-6`、相对容差 `1e-4`。其他场景输出差异和 Top‑3，方便观察单个变量对结果的影响。

参考环境为 Pixel 2 AVD（Android 14 / API 34、x86_64）和 Intel Mac（Python 3.12、TensorFlow 2.16.2、NumPy 1.26.4、Pillow 12.3.0）。输入差异为 0，1000 个输出分数的最大绝对差为 `4.172325e-7`。[完整 JSON](results/android14-python-parity.json)

## 从相册选择一张图

打开 App，点「选择照片」，从系统选择器打开一张本地图片，再点「运行分类」。取消选择时，应用继续使用当前照片。选图后会在后台解码并校正方向，再沿用固定图片的分类流程。

要用实验的固定图验证选图路径，可以先把原图传到模拟器，再从系统选择器的最近照片或「下载内容」打开它。

```sh
adb push app/src/main/assets/labrador.jpg /sdcard/Download/EdgeLab-Labrador.jpg
```

比较自带照片和从下载目录选择的同一照片，观察第一名的标签与分数。再换一张照片，确认界面和推理结果一起更新。

Android 14 模拟器上的实测结果是两条路径都返回 `Labrador retriever`，界面分数同为 43.05%。
