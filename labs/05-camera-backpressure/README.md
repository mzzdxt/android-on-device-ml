# 实验 05 观察 CameraX 背压和分析延迟

在 Android App 上同时绑定 CameraX Preview 和 ImageAnalysis。前者负责画面预览，后者使用 KEEP_ONLY_LATEST 和一个后台线程，把旋转到正向的分析帧送给复用的 LiteRT 会话。

## 运行

完成[实验 01](../01-first-inference/README.md)的资产准备，连接 Android 设备，或启动带模拟相机的 Android 模拟器。目录根部执行：

```sh
./gradlew :app:installDebug
adb shell am start -n dev.edgelearning.classifier/.MainActivity
```

点击「打开实时分类」，允许相机权限。先保持延迟开关关闭，让画面持续产生分类结果。至少看到 35 个分析结果后，开启「加入 120 ms 分析延迟」，继续保持约半分钟，或直到日志有足够样本。

```sh
adb logcat -d -s CameraLab:I > /tmp/camera-lab.log
python3 labs/05-camera-backpressure/summarize_frames.py /tmp/camera-lab.log
```

建议每次单独保存一次运行的日志。脚本对每种设置选择最长的连续区段、跳过 5 帧，再汇总连续 30 帧。分位数使用最邻近秩。可传 `--samples` 改变记录数量。

## 结果和范围

实测为 Android 14、Pixel 2 x86_64 AVD、软件后置相机（启动参数 `-camera-back emulated`）、CPU LiteRT 2.3.0。分析帧为 640 × 480，方向标记为 90 度，两组按时间顺序运行。

| 指标 | 常规分析 | 增加 120 ms 等待 |
| --- | ---: | ---: |
| 相邻已分析帧时间戳差的中位数 | 355.0 ms | 610.6 ms |
| 预处理中位数 | 172.8 ms | 282.5 ms |
| 推理阶段中位数 | 113.2 ms | 173.4 ms |
| 回调到界面准备更新的中位数 | 392.3 ms | 634.7 ms |
| 回调到界面准备更新的 P95 | 565.4 ms | 825.0 ms |

本次结果演示分析器交付的帧变稀，预处理与推理阶段也受模拟器负载影响。帧的时间戳差用于比较已分析样本的节奏。实际相机丢帧数量、预览刷新率和从曝光到绘制的时间需要另外测量。

[原始样本](results/android14-frames.log) · [统计结果](results/summary.json) · [模拟器截图](results/android14-camera.png)
