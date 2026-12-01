# 一张照片如何在 Android 上变成三个分类结果

给 App 一张拉布拉多的照片，点一下「运行分类」，它就能在设备上给出最可能的三个类别。这是系列的第一个实验。我们用已经训练好的 EfficientNet‑Lite0，让 Android 在 CPU 上完成一次推理，然后沿着代码看照片是怎么变成三个标签的。[实验步骤](../labs/01-first-inference/README.md)

## 机器学习、深度学习、OpenCV 和大模型各管什么

假设你想让程序区分杯子和水瓶。可以给它一批标注好的照片，先计算颜色、轮廓等特征，再用这些特征训练分类器。分类器从样本中学出怎样区分杯子和水瓶，这是一种有监督的**机器学习**。[Google 机器学习入门](https://developers.google.com/machine-learning/intro-to-ml/what-is-ml)

**深度学习**属于机器学习。我们这次用的图像分类模型是一种多层神经网络。训练时，模型逐步从像素数据中学出有助于区分类别的特征。开发者依然要把照片整理成符合模型要求的输入。

**OpenCV** 是计算机视觉工具库。读图、缩放、颜色空间转换、在画面上画框，都是它能做的事。它也有 DNN 模块，可以运行受支持的深度学习模型。这次实验由 Android 的 `Bitmap` 负责读图和缩放，由 LiteRT 执行模型。[OpenCV DNN 文档](https://docs.opencv.org/4.x/d2/d58/tutorial_table_of_content_dnn.html)

**大模型**通常指规模较大的深度学习模型。「视觉语言大模型」可以围绕照片回答开放式问题，比如「这只狗在做什么」。本实验的分类模型针对有固定类别的任务，每次输出同一组类别的分数。「大语言模型」通常缩写为 LLM，是这类大模型中以语言为主要能力的一类。

## 训练、模型和推理

训练是用样本调整模型参数的过程。训练结束后，导出的 `.tflite` 文件包含可供 LiteRT 执行的计算图和参数。推理是用已经确定的参数处理一份新输入。在这个 App 里，点击按钮触发一次推理，返回当前照片对各类别的分数。[LiteRT 模型转换](https://developers.google.com/edge/litert/conversion/overview)

```text
固定照片 → Bitmap 缩放与归一化 → 输入张量
        → LiteRT 执行 EfficientNet‑Lite0 → 1000 个分数
        → Kotlin 排序并查标签 → 界面显示 Top‑3
```

## Bitmap 怎么变成 Tensor

Tensor（张量）可以先理解为有形状和数据类型的数组。本实验模型的输入形状是 `[1, 224, 224, 3]`，类型是 `float32`。四个维度分别是一张图片、224 行、224 列、三个颜色通道。最后一维按红、绿、蓝排列，所以连续三个浮点数对应同一个像素，整个输入共 `150528` 个浮点数。

Android 读到的颜色通道是 `0…255`。实验模型要求用均值和标准差各 `127.5` 做归一化，把范围映射到 `[-1, 1]`。例如通道值 `204` 经过 `(204 - 127.5) / 127.5` 变成约 `0.6`。这个约定随模型而定。下一篇会试着只改这一处，看看为什么张量尺寸正确也会得到不同结果。[图像分类模型和输入约定](https://github.com/google-ai-edge/litert-samples/tree/main/samples/litert/image_classification)

## 从 1000 个分数找出三个标签

LiteRT 接收浮点数组，把它作为模型输入，运行后返回输出张量。核心代码只有三步，输入和输出缓冲区在完整实现里由 Kotlin 管理并关闭。[LiteRT Kotlin CPU 推理](https://developers.google.com/edge/litert/next/android_kotlin)

```kotlin
inputs.single().writeFloat(input)
model.run(inputs, outputs)
val scores = outputs.single().readFloat()
```

输出的索引就是标签的位置。例如，实验模型的索引 `208` 对应标签文件的第 `209` 行，即 `Labrador retriever`。标签从模型文件内附带的元数据标签文件中提取，保留原始顺序。Top‑3 就是按分数从高到低取三个索引，再用索引查标签。

这个模型的输出已经过 Softmax。Softmax 把一组原始分数转换为总和约为 1 的分数，所以界面可以显示百分比。百分比描述的是模型在这些预设类别之间如何分配分数。衡量模型的准确率，则要用一组已知正确标签的测试图片，统计答对了多少张。

## 飞行模式下跑一次

在 Android 14 的 x86_64 模拟器上开启飞行模式，点一下「运行分类」，CPU 给出下面这三个结果。[运行和核对方法](../labs/01-first-inference/README.md)

![飞行模式下的分类结果，第一项为拉布拉多寻回犬](../labs/01-first-inference/results/android-14-top3.png)

样本照片由 Elf 拍摄，Djmirko 和 FT2 编辑，采用 CC BY-SA 3.0 许可。[照片来源](https://commons.wikimedia.org/wiki/File:YellowLabradorLooking_new.jpg) · [许可](https://creativecommons.org/licenses/by-sa/3.0/)

| 排名 | 模型输出索引 | 类别 | 界面分数 |
| --- | ---: | --- | ---: |
| 1 | 208 | Labrador retriever（拉布拉多寻回犬） | 43.05% |
| 2 | 211 | vizsla（维兹拉犬） | 3.10% |
| 3 | 207 | golden retriever（金毛寻回犬） | 3.02% |

对照自己的界面和 Logcat，找出 `Labrador retriever` 的原始分数和索引。也可以顺手查标签文件，看为什么索引 `208` 对应第 `209` 行。

给自己一个小挑战。把代码里的 `.take(3)` 改成 `.take(5)`，重新构建后比较前后结果。前三项应该保持一致，因为这次改的是展示范围，模型仍然输出同样的 1000 个分数。

下一篇，我们会固定同一张照片，比较 Android 和 Python 喂给模型的输入，看看预处理走错一步时，要从哪里找原因。
