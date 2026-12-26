---
title: Digital Human User Guide
sidebar_position: 1
---

# Digital Human User Guide

**Digital Human (Avatar)** uses speech to drive a character's lip movements on SpacemiT K3 and generates an MP4 video with audio. Choose Han Jie or SpacemiT Xiaoge for product presentations, showroom announcements, or course videos.

For a first try, use the bundled sample audio to [generate a video](#quick-start). For your own video, record narration or synthesize speech with the [AI SDK TTS component](../../../../application_tools/ai-sdk.md). Audio input must be a 16 kHz, mono, PCM16 WAV file.

## Features

- **Speech-driven lip sync**: generates mouth frames from speech and composites them onto the character image.
- **Two built-in characters**: Han Jie (`zihan`) and SpacemiT Xiaoge (`feifan`), with models and assets ready to download.
- **Faster than real time**: rendering on K3 runs at about 29 fps, above the 25 fps output rate.
- **On-device inference**: after downloading the models and assets, speech processing and frame generation stay on-device.
- **Hardware acceleration**: SpacemiT EP accelerates frame generation, and the K3 video encoder creates MP4 output.
- **Integration options**: command-line tools, a Python package, and a C++ static library support streaming feature extraction and frame rendering.

## Platform Support

| Platform and OS | Support |
| --- | --- |
| K1 Buildroot | Not supported |
| K1 OpenHarmony | Not supported |
| K1 Bianbu LXQt/GNOME | Not supported |
| K3 Buildroot | Not supported |
| K3 OpenHarmony | Not supported |
| K3 Bianbu LXQt/GNOME | Supported |

## Technical Architecture

### Core Technology Stack

| Model | Purpose | Inference |
| --- | --- | --- |
| FeatherHuBERT | Extracts features from speech | CPU, 4 threads |
| Character-specific UNet (INT8) | Generates mouth frames from speech features and face images | SpacemiT EP, 2 A100 cores |

Models run through ONNX Runtime. Image processing uses OpenCV, and video encoding uses FFmpeg. Each character has a separately trained UNet model, 750 base frames, and facial landmarks. Keep each model paired with its matching assets.

### Workflow

1. **Feature extraction**: FeatherHuBERT converts speech into frame-level audio features.
2. **Face preprocessing**: the application reads the character base image and landmarks, crops the face, and prepares model input.
3. **Lip generation**: the character-specific UNet generates mouth frames from audio features.
4. **Output composition**: generated frames are composited onto the base image and encoded as an MP4 with audio or saved as PNG images.

## Installation

Run the following commands in a K3 Bianbu 4.0 terminal.

### 1. Install dependencies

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

### 2. Get the source

```bash
git clone https://github.com/spacemit-com/model-zoo-avatar.git
cd model-zoo-avatar
```

Run the remaining commands from the `model-zoo-avatar` directory.

### 3. Download models and character assets

Download SpacemiT Xiaoge:

```bash
./scripts/download_models.sh --persona feifan
./scripts/download_assets.sh --persona feifan --frames 0
```

Download Han Jie:

```bash
./scripts/download_models.sh --persona zihan
./scripts/download_assets.sh --persona zihan --frames 0
```

A single character requires about 77 MB. Both require about 141 MB. The downloader validates the files and reports success with `"ok": true`. Keep `--frames 0` to download all 750 frames. Without it, only the first 32 frames are downloaded and the animation loops quickly.

| Content | Location |
| --- | --- |
| Models | `~/.cache/models/avatar/` |
| Character images and landmarks | `~/.cache/assets/avatar/<character>/` |
| Sample audio | `~/.cache/assets/avatar/audio/` |

### 4. Build

```bash
cmake -S . -B build
cmake --build build -j4
```

The `build` directory contains `avatar_file_demo` and the `avatar_worker` command-line tool.

### Build through the AI SDK (optional)

Avatar is also an [AI SDK](../../../../application_tools/ai-sdk.md) submodule. From the SDK root, run:

```bash
source build/envsetup.sh
cd avatar
mm
```

## Quick Start

Use the bundled sample audio to generate a video of SpacemiT Xiaoge:

```bash
./build/avatar_file_demo --persona feifan
```

Generated files are saved in `output`:

| File | Contents |
| --- | --- |
| `output/feifan.mp4` | Digital human video with audio |
| `output/feifan-frames/` | PNG frames |

Open `output/feifan.mp4` in a video player. The `avatar_file_demo` processes frames sequentially for a quick demonstration. For faster video generation, use [`avatar_worker`](#generate-video-faster).

## Using the Application

### Change the character

Use `--persona` to select a character:

| Character | Option | Configuration |
| --- | --- | --- |
| Han Jie | `--persona zihan` | `configs/zihan.yaml` |
| SpacemiT Xiaoge | `--persona feifan` | `configs/feifan.yaml` |

### Use your own speech

Audio must be a 16 kHz, mono, PCM16 WAV file. Convert other formats with FFmpeg:

```bash
ffmpeg -i input.mp3 -ar 16000 -ac 1 -c:a pcm_s16le speech.wav
```

Then specify the input speech and output paths:

```bash
./build/avatar_file_demo --persona zihan \
  --audio speech.wav \
  --output output/my-frames \
  --video output/my-video.mp4
```

Video duration follows the audio. For audio longer than 30 seconds, character frames are used in forward and reverse order. Use only voice recordings you are authorized to use, and label AI-generated content as required.

| Option | Description |
| --- | --- |
| `--persona` | Character, either `feifan` or `zihan`. Defaults to `feifan`. |
| `--audio` | Audio file. Defaults to the selected character's sample audio. |
| `--output` | PNG frame directory, which must be empty or not exist. |
| `--video` | MP4 output path. |
| `--no-video` | Generate PNG frames only. |
| `--max-frames` | Maximum frame count for a quick preview. |

### Generate video faster

`avatar_worker` runs frame loading, inference, composition, and encoding in parallel without saving intermediate images. First extract speech features:

```bash
./build/avatar_worker extract \
  --config configs/feifan.yaml \
  --audio ~/.cache/assets/avatar/audio/feifan_test.wav \
  --output output/feifan.ftf
```

Then render the video:

```bash
./build/avatar_worker render \
  --config configs/feifan.yaml \
  --features output/feifan.ftf \
  --audio ~/.cache/assets/avatar/audio/feifan_test.wav \
  --output output/feifan-worker.mp4
```
