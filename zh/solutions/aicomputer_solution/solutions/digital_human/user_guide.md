---
title: 数字人使用指南
sidebar_position: 1
---

# 数字人使用指南

**数字人（Avatar）** 在 SpacemiT K3 本地用语音驱动人物口型，生成带声音的 MP4 视频。可以选择函姐或进迭小哥作为讲解人物，用于产品讲解、展厅播报和课程制作。

首次体验时，可用项目自带的测试语音[生成视频](#快速开始)。制作自己的视频时，可录制讲解语音，也可用 [AI SDK](../../../../application_tools/service_stack/ai-sdk.md) 的 TTS 组件从文字合成。语音文件须为 16 kHz、单声道、PCM16 格式的 WAV，转换方法见[使用自己的语音](#使用自己的语音)。

## 产品特点

- **语音驱动口型**：根据语音逐帧生成嘴部画面，并贴回人物原图
- **两个内置人物**：提供函姐（`zihan`）和进迭小哥（`feifan`），模型和素材可直接下载使用
- **快于实时**：在 K3 上渲染约 29 fps，高于输出视频的 25 fps
- **本地推理**：模型和素材下载完成后，语音处理与画面生成均在设备上完成，无需上传云端
- **硬件加速**：使用 SpacemiT EP 加速画面生成，使用 K3 视频硬件编码器生成 MP4
- **便于集成**：提供命令行工具、Python 包和 C++ 静态库，支持流式提取语音特征和逐帧渲染

## 平台支持

| 平台 & 系统 | 支持情况 |
| --- | --- |
| K1 Buildroot | ❌ 不支持 |
| K1 OpenHarmony | ❌ 不支持 |
| K1 Bianbu LXQt/GNOME | ❌ 不支持 |
| K3 Buildroot | ❌ 不支持 |
| K3 OpenHarmony | ❌ 不支持 |
| K3 Bianbu LXQt/GNOME | ✅ 支持 |

## 技术架构

### 核心技术栈

| 模型 | 作用 | 推理方式 |
| --- | --- | --- |
| FeatherHuBERT | 从语音中提取特征 | CPU，4 线程 |
| 人物专属 UNet（INT8） | 根据语音特征和人脸画面生成嘴部 | SpacemiT EP，2 个 A100 核 |

模型通过 ONNX Runtime 运行，图像处理使用 OpenCV，视频编码使用 FFmpeg。

每个人物都有单独训练的 UNet 模型，并配有 750 帧底图和人脸关键点。模型与素材必须配套使用，不能直接换成其他人的照片或视频。

### 处理流程图

![数字人处理流程](../../../static/digital_human/architecture.svg)

### 工作流程

1. **特征提取**：FeatherHuBERT 将语音转换为逐帧的音频特征。
2. **人脸预处理**：读取人物底图和关键点，裁剪人脸并构造模型输入。
3. **口型生成**：人物专属 UNet 根据音频特征生成对应的嘴部画面。
4. **合成输出**：将生成结果贴回底图，编码为带声音的 MP4，或保存为 PNG 图片。

## 安装

以下命令均在 K3 的 Bianbu 4.0 终端中执行。

### 1. 安装依赖

```bash
sudo apt update
sudo apt install -y --no-install-recommends \
  git build-essential cmake ninja-build pkg-config \
  libopencv-core-dev libopencv-imgproc-dev libopencv-imgcodecs-dev \
  libyaml-cpp-dev spacemit-onnxruntime \
  python3-dev python3-venv pybind11-dev python3-pybind11 \
  python3-build python3-wheel python3-setuptools \
  python3-numpy python3-yaml zstd ffmpeg
```

### 2. 获取代码

```bash
git clone https://github.com/spacemit-com/model-zoo-avatar.git
cd model-zoo-avatar
```

后续命令均在 `model-zoo-avatar` 目录下执行。

### 3. 下载模型和人物素材

下载进迭小哥：

```bash
./scripts/download_models.sh --persona feifan
./scripts/download_assets.sh --persona feifan --frames 0
```

下载函姐：

```bash
./scripts/download_models.sh --persona zihan
./scripts/download_assets.sh --persona zihan --frames 0
```

可以只下载需要的人物。单个人物约需下载 77 MB，两个人物共约 141 MB。下载程序会自动校验文件，输出中包含 `"ok": true` 即表示成功。

> ⚠️ **注意**：请保留 `--frames 0`，它表示下载全部 750 帧素材。省略时只下载前 32 帧，人物动作会在很短的画面内反复。

文件保存在以下位置：

| 内容 | 位置 |
| --- | --- |
| 模型 | `~/.cache/models/avatar/` |
| 人物底图和关键点 | `~/.cache/assets/avatar/<人物>/` |
| 测试语音 | `~/.cache/assets/avatar/audio/` |

### 4. 编译

```bash
cmake -S . -B build
cmake --build build -j4
```

编译完成后，`build` 目录中包含示例程序 `avatar_file_demo` 和命令行工具 `avatar_worker`。

### 在 AI SDK 中编译（可选）

本组件也是 [AI SDK](../../../../application_tools/service_stack/ai-sdk.md) 的 `avatar` 子模块。已经获取 AI SDK 代码时，可以在 SDK 根目录下执行：

```bash
source build/envsetup.sh
cd avatar
mm
```

编译完成后，可以直接使用 `avatar_file_demo` 和 `avatar_worker` 命令，无需添加 `./build/` 前缀。模型和素材的下载方法与上文相同。

## 快速开始

使用自带的测试语音，生成进迭小哥说话的视频：

```bash
./build/avatar_file_demo --persona feifan
```

生成的文件位于 `output` 目录：

| 文件 | 内容 |
| --- | --- |
| `output/feifan.mp4` | 带声音的数字人视频 |
| `output/feifan-frames/` | 逐帧 PNG 图片 |

用视频播放器打开 `output/feifan.mp4`，即可查看效果。

> 💡 **提示**：`avatar_file_demo` 逐帧依次处理，用于快速体验和演示接口用法。正式生成视频时，建议使用速度更快的 [`avatar_worker`](#快速生成视频)。

## 功能使用

### 切换人物

通过 `--persona` 选择人物：

| 人物 | 参数 | 配置文件 |
| --- | --- | --- |
| 函姐 | `--persona zihan` | `configs/zihan.yaml` |
| 进迭小哥 | `--persona feifan` | `configs/feifan.yaml` |

例如生成函姐的视频：

```bash
./build/avatar_file_demo --persona zihan
```

### 使用自己的语音

语音文件必须是 16 kHz、单声道、PCM16 格式的 WAV。其他格式先用 FFmpeg 转换：

```bash
ffmpeg -i input.mp3 -ar 16000 -ac 1 -c:a pcm_s16le speech.wav
```

然后指定语音文件和输出位置：

```bash
./build/avatar_file_demo --persona zihan \
  --audio speech.wav \
  --output output/my-frames \
  --video output/my-video.mp4
```

视频长度由语音决定。语音超过 30 秒时，人物底图会按正序、倒序往返使用。

> ⚠️ **使用提示**：请仅使用已获得授权的声音，并在发布时按照适用规定标明内容由 AI 生成。

`avatar_file_demo` 的常用参数如下：

| 参数 | 说明 |
| --- | --- |
| `--persona` | 人物，可选 `feifan` 或 `zihan`，默认为 `feifan` |
| `--audio` | 语音文件，默认使用该人物的测试语音 |
| `--output` | PNG 图片目录，必须为空或不存在 |
| `--video` | MP4 文件路径 |
| `--no-video` | 只生成 PNG 图片 |
| `--max-frames` | 最多生成的帧数，可用于快速预览 |

### 快速生成视频

`avatar_worker` 会并行执行画面读取、推理、合成和编码，直接生成 MP4，不保存中间图片。生成过程分为两步。

**第一步：提取语音特征**

```bash
./build/avatar_worker extract \
  --config configs/feifan.yaml \
  --audio ~/.cache/assets/avatar/audio/feifan_test.wav \
  --output output/feifan.ftf
```

**第二步：渲染视频**

```bash
./build/avatar_worker render \
  --config configs/feifan.yaml \
  --features output/feifan.ftf \
  --audio ~/.cache/assets/avatar/audio/feifan_test.wav \
  --output output/feifan-worker.mp4
```

两步中的 `--audio` 必须是同一个文件。渲染时省略 `--audio`，会生成没有声音的视频。

默认使用 K3 视频硬件编码器。硬件编码器不可用时，会自动改用软件编码。

### 输出 PNG 图片

将 `render` 的 `--output` 指定为目录，可以输出从 `00000000.png` 开始的图片序列，便于后期处理：

```bash
./build/avatar_worker render \
  --config configs/feifan.yaml \
  --features output/feifan.ftf \
  --output output/feifan-png
```

### 查看性能报告

`avatar_worker` 执行结束时会显示性能报告，例如：

```text
avatar_worker render: 225 frames, 9.00 s of video -> output/feifan-worker.mp4
  total      8.23 s  (model load 0.31 s, render 7.73 s, ffmpeg finish 0.02 s)
  speed      29.0 fps, steady 29.9 fps, RTF 0.861 (model load excluded)
  per frame  decode 9.1 | landmarks 0.2 | preprocess 2.7 | UNet 34.2 | compose 5.7 | to ffmpeg 3.2 ms
  encoder    h264_stcodec (K3 hardware), ffmpeg 5.9 ms CPU per frame
  bottleneck UNet, at most 29.3 fps
```

| 字段 | 含义 |
| --- | --- |
| `total` | 总耗时，包括加载模型、渲染和完成编码 |
| `speed` | 渲染速度；`steady` 是第一帧之后的稳定帧率；`RTF` 是处理时间与视频时长之比，小于 1 表示快于实时 |
| `per frame` | 各环节处理每帧的平均耗时 |
| `encoder` | 使用的视频编码器；`h264_stcodec` 为硬件编码，`libx264` 为软件编码 |
| `bottleneck` | 当前限制速度的环节 |

## 应用集成

### Python

编译并安装 Python 包：

```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m build --wheel --no-isolation python
pip install --no-deps python/dist/spacemit_avatar-*.whl
```

运行示例，视频保存为 `output/feifan-python.mp4`：

```bash
python python/examples/avatar_file_demo.py --persona feifan
```

在自己的程序中调用：

```python
from pathlib import Path

import spacemit_avatar

audio = Path.home() / ".cache/assets/avatar/audio/feifan_test.wav"

with spacemit_avatar.AvatarService("configs/feifan.yaml") as engine:
    result = engine.render_file(audio, "output/python-frames")
    print(result.frames)          # 生成的帧数
    print(result.render_metrics)  # 性能指标
```

`render_file()` 输出 PNG 图片。合成 MP4 的方法见 `python/examples/avatar_file_demo.py`。

| 接口 | 说明 |
| --- | --- |
| `AvatarService(config)` | 使用指定配置创建服务 |
| `render_file(audio, output_dir, max_frames=0)` | 根据语音生成 PNG 图片 |
| `cancel()` | 取消正在执行的任务 |
| `close()` | 关闭服务，使用 `with` 时会自动调用 |

### C++

将组件作为子目录加入 CMake 工程：

```cmake
add_subdirectory(model-zoo-avatar)
target_link_libraries(your_target PRIVATE avatar)
```

在代码中包含 `avatar_service.h`，主要接口如下：

| 接口 | 说明 |
| --- | --- |
| `FeatherHubertExtractor` | 分块输入 PCM 语音，流式输出特征 |
| `UnetLipGenerator` | 根据人脸画面和语音特征生成嘴部 |
| `PreparedFrame` | 裁剪人脸、构造模型输入，并将结果贴回底图 |
| `ReadWav16k()` | 读取 16 kHz 单声道 WAV |
| `ReadLandmarks()` | 读取人脸关键点 |

完整示例见 [`examples/avatar_file_demo.cpp`](https://github.com/spacemit-com/model-zoo-avatar/blob/main/examples/avatar_file_demo.cpp)，接口说明见 [API 文档](https://github.com/spacemit-com/model-zoo-avatar/blob/main/API.md)。

> 💡 **提示**：同一个模型实例不能被多个线程同时调用。语音特征提取结束后，需要调用 `Reset()` 才能处理下一段语音。

## 高级设置

人物配置文件位于 `configs` 目录。建议复制一份后再修改，并通过 `avatar_worker` 的 `--config` 或 Python 的 `AvatarService` 使用。

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `hubert.model`、`unet.model` | - | 模型路径 |
| `assets.person` | - | 人物素材目录 |
| `hubert.threads` | `4` | 语音特征提取使用的 CPU 线程数 |
| `unet.provider` | `cpu` | 自带配置中为 `spacemit`，使用 SpacemiT EP 加速 |
| `unet.ep_threads` | `2` | SpacemiT EP 的计算线程数 |
| `render.native_pasteback` | `true` | 直接用生成结果替换人脸区域 |
| `render.feather` | `true` | 对贴回区域的边缘进行羽化 |
| `render.patch_lowpass` | `0.0` | 对生成的人脸进行低通滤波，使画面更柔和 |

使用 `--models-dir` 或 `--assets-dir` 将文件下载到其他位置时，需要同步修改配置文件中的路径。完整参数见 [组件 README](https://github.com/spacemit-com/model-zoo-avatar/blob/main/README.md)。

## 性能参考

以下数据在 K3、Bianbu 4.0 上使用 `avatar_worker` 和自带配置测得：

| 人物 | 语音时长 | 帧数 | 特征提取 | 渲染为 MP4 | 渲染速度 | 稳定帧率 |
| --- | --- | --- | --- | --- | --- | --- |
| 函姐 | 5.6 秒 | 140 | 0.77 秒 | 5.35 秒 | 28.8 fps | 30.1 fps |
| 进迭小哥 | 9.0 秒 | 225 | 1.06 秒 | 8.23 秒 | 29.0 fps | 29.9 fps |

特征提取和渲染耗时均包含模型加载，渲染耗时还包含视频编码。实际速度会受到系统负载等因素影响。

## 常见问题

### 下载失败或校验失败

- 检查网络连接和磁盘空间，然后重新执行下载命令，已下载的部分会继续使用。
- 执行 `git pull` 更新代码后重新下载。
- 本地已有内容不同的旧文件时，添加 `--force` 覆盖。

### 无法解压 `.tar.zst` 文件

安装解压工具后重新下载：

```bash
sudo apt install zstd
```

### 提示 `WAV must be 16kHz mono PCM16`

语音格式不符合要求。请按照[使用自己的语音](#使用自己的语音)进行转换。

### 提示 `Video already exists` 或 `Output directory must be empty`

程序不会覆盖已有结果。请使用新的输出位置，或在确认不再需要后删除旧文件。

### 只生成了图片，没有生成视频

系统中没有 FFmpeg。安装后使用新的输出位置重新生成：

```bash
sudo apt install ffmpeg
```

### 提示 `This build has no SpaceMIT EP`

编译时没有找到 SpacemiT EP。安装后删除 `build` 目录并重新编译：

```bash
sudo apt install spacemit-onnxruntime
rm -rf build
cmake -S . -B build
cmake --build build -j4
```

### `pip install` 提示 `externally-managed-environment`

Bianbu 不允许直接修改系统 Python 环境。请先按照 [Python](#python) 一节创建并激活虚拟环境。

### 生成速度较慢

- 使用 `avatar_worker` 代替 `avatar_file_demo`。
- 关闭其他占用较高的应用或推理服务。
- 查看性能报告中的 `encoder`。如果显示 `libx264`，说明没有使用硬件编码器。

### 可以换成自己的形象吗？

不能直接替换。每个人物都需要单独训练的模型，以及配套的底图和关键点。目前提供函姐和进迭小哥两个人物。

### 可以用于实时对话吗？

本组件不包含语音识别、大语言模型、语音合成和音视频传输。C++ 和 Python 接口支持流式提取特征和逐帧渲染，可以在此基础上自行开发。
