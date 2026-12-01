# 实验 07 检测坐标、马赛克和视频抽帧

同一 Android App 内置 ML Kit 人脸检测和抽样帧预览。在缩小的图像上检测，把框映射回预览帧，再用 Canvas 将 6 × 6 像素放回检测区域。视频预览查看前两秒的请求帧。

## 准备公开样本并运行

需要实验 01 的 Android 环境、Python 3、Pillow、curl 和 FFmpeg。测试照片来自 NASA，scikit-image 提供的图像注明为公共领域；实验对照片裁剪和缩放后合成背景。[原始照片和许可来源](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut)

```sh
python -m pip install 'Pillow==12.3.0'
python labs/07-face-mosaic/prepare_fixtures.py
./gradlew :app:installDebug
adb shell am start -n dev.edgelearning.classifier/.MainActivity
```

点「打开人脸打码预览」，依次运行「样本照片」和「两秒样本视频」。保持默认 500 毫秒抽样验证一次，勾选每 125 毫秒后再运行视频。用「查看下一张抽样帧」翻看图像。

```sh
adb logcat -d -s FaceMosaicLab:I
```

## 验收条件

可预先从合成时间表预测结果。视频长两秒，每秒八帧，人物出现在帧 0、1、6、7。500 毫秒间隔拿到 4 张，请求中只有 0 毫秒有脸。125 毫秒间隔拿到 16 张，期望在 0、125、750、875 毫秒都看到脸。照片预览应返回一个框，视频两次出现的脸应该分别位于画面左、右侧。

Pixel 2 AVD（Android 14、x86_64、飞行模式）实际符合上述预测。单张预览左侧框为 `Rect(114, 78 - 302, 267)`，750 毫秒的右侧框为 `Rect(323, 77 - 514, 266)`，均为 640 × 480 预览帧的像素坐标。

[原始结果](results/android14.txt) · [单张照片预览](results/photo-preview.png) · [右侧人脸的视频抽样帧](results/video-750ms.png)
