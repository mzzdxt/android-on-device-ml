# Android 端侧深度学习实战

一名 Kotlin 开发者的端侧深度学习实践笔记。从在 Android 上跑通一次离线图像分类开始，逐步学到自己训练和导出模型、用 KMP 验证 Android 与 iOS 的共享边界，以及在真机上做性能判断。每篇公众号稿可以独立阅读，代码、运行步骤和原始数据收在配套实验里。

| 进度 | 公众号文章 | 配套实验 |
| --- | --- | --- |
| 01 | [手机开着飞行模式，怎么认出这是一只拉布拉多？](articles/01-first-on-device-inference.md) | [用 LiteRT 跑第一次 CPU 推理](labs/01-first-inference/README.md) |
| 02 | [把归一化写错后，模型反而更有把握了](articles/02-python-android-preprocessing.md) | [导出并比较两端的输入和输出](labs/02-preprocessing-parity/README.md) |
| 03 | [训练集全对了，为什么我的花卉模型还是认错了八张？](articles/03-train-three-classes.md) | [训练三类花卉模型并部署到 Android](labs/03-train-three-classes/README.md) |
| 04 | [同一个花卉模型跑到 iPhone，KMP 到底共享了什么？](articles/04-kmp-ios-parity.md) | [Android 与 iOS 的推理和排名对照](labs/04-kmp-ios-parity/README.md) |
| 05 | [相机一直在拍，分类却跟不上，CameraX 会怎么处理？](articles/05-camera-backpressure.md) | [相机预览、背压和分段计时](labs/05-camera-backpressure/README.md) |
| 06 | [模型小了 61%，推理就一定更快吗？](articles/06-int8-quantization.md) | [INT8 的体积、准确率和计时对照](labs/06-int8-quantization/README.md) |
| 07 | [人脸闪过四分之一秒，为什么每 500 毫秒抽一帧会漏掉？](articles/07-face-mosaic.md) | [人脸检测、马赛克和短视频抽帧预览](labs/07-face-mosaic/README.md) |
| 08 | [给模型看一只狗，它为什么回答「蒲公英」？](articles/08-classifier-vs-vlm.md) | [固定分类和视觉语言模型的选型对照](labs/08-classifier-vs-vlm/README.md) |

[学习路线和后续选题](docs/roadmap.md) · [学习日志](notes/learning-journal.md)

根目录是系列共用的 Android 工程。首次构建前，请按实验 01 的步骤准备模型。打开 Android Studio 时选择根目录。

公众号排版时，把正文中的运行截图和实验照片作为图片插入，保留图注和素材署名。图片原文件和复现入口由配套实验提供。
