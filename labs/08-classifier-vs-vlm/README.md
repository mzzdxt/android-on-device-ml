# 实验 08 比较固定分类和视觉语言模型

用同四张 96 × 96 RGB PNG 复核同一份花卉模型及一个视觉语言模型。三张来自[实验 03](../03-train-three-classes/README.md)固定测试图，第四张来自[实验 01](../01-first-inference/README.md)的拉布拉多照片，当作超出花卉分类范围的图片。报告记录每张 PNG 的 SHA‑256、分类分数、生成模型两种提示的原始输出和计时。

## 准备本地模型和运行工具

Python 环境使用实验 03 的 Python 3.12、TensorFlow 2.16.2 与 Pillow 12.3.0。另需 curl、CMake 和能编译 C++ 的工具链。下列步骤在仓库根目录执行，模型与工具放在临时目录。

```sh
mkdir -p /tmp/edge-vlm/src
curl -fL https://codeload.github.com/ggml-org/llama.cpp/tar.gz/refs/tags/v1.1.0 \
  -o /tmp/edge-vlm/llama.cpp.tgz
tar -xzf /tmp/edge-vlm/llama.cpp.tgz -C /tmp/edge-vlm/src --strip-components=1
cmake -S /tmp/edge-vlm/src -B /tmp/edge-vlm/build \
  -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=OFF -DLLAMA_CURL=OFF
cmake --build /tmp/edge-vlm/build --target llama-mtmd-cli -j 4
base=https://huggingface.co/ggml-org/SmolVLM-256M-Instruct-GGUF/resolve/b9e4379
curl -fL "$base/SmolVLM-256M-Instruct-Q8_0.gguf" -o /tmp/edge-vlm/model.gguf
curl -fL "$base/mmproj-SmolVLM-256M-Instruct-Q8_0.gguf" -o /tmp/edge-vlm/mmproj.gguf
```

下载的语言权重 SHA‑256 为 `2a31195d3769c0b0fd0a4906201666108834848db768af11de1d2cef7cd35e65`，视觉组件为 `7e943f7c53f0382a6fc41b6ee0c2def63ba4fded9ab8ed039cc9e2ab905e0edd`。[GGUF 文件来源](https://huggingface.co/ggml-org/SmolVLM-256M-Instruct-GGUF/tree/b9e4379) · [llama.cpp 版本](https://github.com/ggml-org/llama.cpp/releases/tag/v1.1.0)

## 对照结果

```sh
python labs/08-classifier-vs-vlm/compare_models.py \
  /tmp/edge-flowers/trained /tmp/edge-vlm/build/bin/llama-mtmd-cli \
  /tmp/edge-vlm/model.gguf /tmp/edge-vlm/mmproj.gguf /tmp/edge-vlm/run
```

每张图在 LiteRT 分类器中先运行一次，再计时 30 次热态执行。VLM 每个提示都新建进程，固定 4 个 CPU 线程、温度 0、种子 1701、上下文 2,048，最多生成 40 个 token。记录时间包括启动、加载、视觉编码和生成。两种耗时有各自的口径。

实测环境为 macOS 26.7.3、Intel Core i7‑9750H x86_64 CPU。分类模型为 1,607,492 字节，两个 VLM 文件合计 278,824,384 字节。分类器三张花卉图的第一名各自正确，拉布拉多被归成雏菊。VLM 将狗描述为站在草地上，给定四选一时回答蒲公英。这个实验为 Mac 上的开发对照，目标手机需单独验证运行时兼容性、内存和延迟。

[完整输出与时间](results/comparison.json) · [蒲公英输入图](results/dandelion-96.png)

蒲公英输入图由 revolution540 拍摄，使用 CC BY 2.0 授权。实验将图片缩为 96 × 96。[原图](https://www.flickr.com/photos/128043305@N05/20754920332/) · [许可](https://creativecommons.org/licenses/by/2.0/)
