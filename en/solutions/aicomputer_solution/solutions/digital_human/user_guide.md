---
title: Digital Human User Guide
sidebar_position: 1
---

# Digital Human User Guide

**Digital Human (Avatar)** uses speech to drive a character's lip movements on SpacemiT K3 and generates an MP4 video with audio. Choose Han Jie or SpacemiT Xiaoge for product presentations, showroom announcements, or course videos.

For a first try, use the bundled sample audio to [generate a video](#quick-start). For your own video, record narration or synthesize speech with the [AI SDK TTS component](../../../../application_tools/ai-sdk.md). Audio input must be a 16 kHz, mono, PCM16 WAV file. For conversion instructions, see [Use your own speech](#use-your-own-speech).

## Features

- **Speech-driven lip sync**: generates mouth frames from speech and composites them onto the character image.
- **Two built-in characters**: Han Jie (`zihan`) and SpacemiT Xiaoge (`feifan`), with models and assets ready to download.
- **Faster than real time**: rendering on K3 runs at about 29 fps, above the 25 fps output rate.
- **On-device inference**: after downloading the models and assets, speech processing and frame generation stay on-device without requiring a cloud upload.
- **Hardware acceleration**: SpacemiT EP accelerates frame generation, and the K3 video encoder creates MP4 output.
- **Integration options**: command-line tools, a Python package, and a C++ static library support streaming speech feature extraction and frame-by-frame rendering.

## Platform Support

| Platform and OS | Support |
| --- | --- |
| K1 Buildroot | ❌ No |
| K1 OpenHarmony | ❌ No |
| K1 Bianbu LXQt/GNOME | ❌ No |
| K3 Buildroot | ❌ No |
| K3 OpenHarmony | ❌ No |
| K3 Bianbu LXQt/GNOME | ✅ Yes |

## Technical Architecture

### Core Technology Stack

| Model | Purpose | Inference |
| --- | --- | --- |
| FeatherHuBERT | Extracts features from speech | CPU, 4 threads |
| Character-specific UNet (INT8) | Generates mouth frames from speech features and face images | SpacemiT EP, 2 A100 cores |

Models run through ONNX Runtime. Image processing uses OpenCV, and video encoding uses FFmpeg.

Each character has a separately trained UNet model, 750 base frames, and facial landmarks. Keep each model paired with its matching assets. You cannot directly substitute photos or videos of another person.

### Processing Flow Diagram

![Digital Human processing flow](../../../static/digital_human/architecture.svg)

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

Download only the characters you need. One character requires about 77 MB, and both require about 141 MB. The downloader validates the files and reports success with `"ok": true`.

> **Note:** Keep `--frames 0` to download all 750 frames. Without it, only the first 32 frames are downloaded, so the animation repeats over a short sequence.

Files are saved in the following locations:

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

The `build` directory contains the `avatar_file_demo` example program and the `avatar_worker` command-line tool.

### Build through the AI SDK (optional)

This component is also available as the `avatar` submodule of the [AI SDK](../../../../application_tools/ai-sdk.md). If you already have the SDK source, run the following commands from the SDK root:

```bash
source build/envsetup.sh
cd avatar
mm
```

After building, run `avatar_file_demo` and `avatar_worker` without the `./build/` prefix. Download the models and assets as described above.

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

Open `output/feifan.mp4` in a video player to see the result.

> **Tip:** `avatar_file_demo` processes frames sequentially for a quick trial and to demonstrate the API. For regular video generation, use the faster [`avatar_worker`](#generate-video-faster).

## Using the Application

### Change the character

Use `--persona` to select a character:

| Character | Option | Configuration |
| --- | --- | --- |
| Han Jie | `--persona zihan` | `configs/zihan.yaml` |
| SpacemiT Xiaoge | `--persona feifan` | `configs/feifan.yaml` |

For example, generate a video of Han Jie:

```bash
./build/avatar_file_demo --persona zihan
```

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

Video duration follows the audio. For audio longer than 30 seconds, the application alternates between playing the character frames forward and backward.

> **Usage note:** Use only voice recordings you are authorized to use, and label AI-generated content as required when publishing.

Common `avatar_file_demo` options:

| Option | Description |
| --- | --- |
| `--persona` | Character, either `feifan` or `zihan`. Defaults to `feifan`. |
| `--audio` | Audio file. Defaults to the selected character's sample audio. |
| `--output` | PNG frame directory, which must be empty or not exist. |
| `--video` | MP4 output path. |
| `--no-video` | Generate PNG frames only. |
| `--max-frames` | Maximum frame count for a quick preview. |

### Generate video faster

`avatar_worker` loads frames, runs inference, composites frames, and encodes video in parallel. It generates an MP4 directly without saving intermediate images. The process has two steps.

**Step 1: Extract speech features**

```bash
./build/avatar_worker extract \
  --config configs/feifan.yaml \
  --audio ~/.cache/assets/avatar/audio/feifan_test.wav \
  --output output/feifan.ftf
```

**Step 2: Render the video**

```bash
./build/avatar_worker render \
  --config configs/feifan.yaml \
  --features output/feifan.ftf \
  --audio ~/.cache/assets/avatar/audio/feifan_test.wav \
  --output output/feifan-worker.mp4
```

If you specify `--audio` in Step 2 (`render`), it must point to the same audio file you used in Step 1 (`extract`). If you omit `--audio` in Step 2, the video will be silent.

In Step 2 (`render`), `avatar_worker` uses the K3 hardware video encoder by default. If that encoder is unavailable, the worker automatically switches to software encoding.

### Export PNG frames

Set the `render` command's `--output` to a directory to export an image sequence for post-processing, starting at `00000000.png`:

```bash
./build/avatar_worker render \
  --config configs/feifan.yaml \
  --features output/feifan.ftf \
  --output output/feifan-png
```

### Read the performance report

`avatar_worker` prints a report when rendering finishes. For example:

```text
avatar_worker render: 225 frames, 9.00 s of video -> output/feifan-worker.mp4
  total      8.23 s  (model load 0.31 s, render 7.73 s, ffmpeg finish 0.02 s)
  speed      29.0 fps, steady 29.9 fps, RTF 0.861 (model load excluded)
  per frame  decode 9.1 | landmarks 0.2 | preprocess 2.7 | UNet 34.2 | compose 5.7 | to ffmpeg 3.2 ms
  encoder    h264_stcodec (K3 hardware), ffmpeg 5.9 ms CPU per frame
  bottleneck UNet, at most 29.3 fps
```

| Field | Meaning |
| --- | --- |
| `total` | End-to-end time, including model loading, rendering, and encoder completion |
| `speed` | `speed` is the rendering rate; `steady` is the steady-state frame rate after the first frame. `RTF` is processing time divided by video duration; values below 1 indicate faster-than-real-time processing. |
| `per frame` | Average per-frame time for each processing stage |
| `encoder` | `h264_stcodec` indicates hardware encoding; `libx264` indicates software encoding. |
| `bottleneck` | The stage limiting throughput |

## Application Integration

### Python

Build and install the Python package:

```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m build --wheel --no-isolation python
pip install --no-deps python/dist/spacemit_avatar-*.whl
```

Run the example to generate `output/feifan-python.mp4`:

```bash
python python/examples/avatar_file_demo.py --persona feifan
```

To render from your own code:

```python
from pathlib import Path

import spacemit_avatar

audio = Path.home() / ".cache/assets/avatar/audio/feifan_test.wav"

with spacemit_avatar.AvatarService("configs/feifan.yaml") as engine:
    result = engine.render_file(audio, "output/python-frames")
    print(result.frames)          # Number of frames generated
    print(result.render_metrics)  # Performance metrics
```

`render_file()` outputs PNG frames. See `python/examples/avatar_file_demo.py` for MP4 assembly.

| API | Purpose |
| --- | --- |
| `AvatarService(config)` | Create a service with the specified configuration. |
| `render_file(audio, output_dir, max_frames=0)` | Generate PNG frames from speech. |
| `cancel()` | Cancel an active task. |
| `close()` | Close the service; called automatically when leaving a `with` block. |

### C++

Add the component as a subdirectory in your CMake project:

```cmake
add_subdirectory(model-zoo-avatar)
target_link_libraries(your_target PRIVATE avatar)
```

Include `avatar_service.h` to use the following interfaces:

| API | Purpose |
| --- | --- |
| `FeatherHubertExtractor` | Accept PCM audio in chunks and stream speech features. |
| `UnetLipGenerator` | Generate mouth movements from face frames and speech features. |
| `PreparedFrame` | Crop the face, prepare model input, and composite the result onto the original frame. |
| `ReadWav16k()` | Read a 16 kHz mono WAV file. |
| `ReadLandmarks()` | Read facial landmarks. |

See the [C++ example](https://github.com/spacemit-com/model-zoo-avatar/blob/main/examples/avatar_file_demo.cpp) and [API documentation](https://github.com/spacemit-com/model-zoo-avatar/blob/main/API.md).

> **Tip:** Do not call the same model instance concurrently from multiple threads. After feature extraction finishes, call `Reset()` before processing another audio segment.

## Advanced Settings

Character configuration files are in `configs`. If you want to customize a configuration, we recommend editing a copy. To use the modified file, pass its path to `avatar_worker` with `--config` or to Python’s `AvatarService`.

| Parameter | Default | Description |
| --- | --- | --- |
| `hubert.model`, `unet.model` | — | Model paths |
| `assets.person` | — | Character asset directory |
| `hubert.threads` | `4` | CPU threads for feature extraction |
| `unet.provider` | `cpu` | Bundled configurations use `spacemit` for SpacemiT EP acceleration. |
| `unet.ep_threads` | `2` | SpacemiT EP compute threads |
| `render.native_pasteback` | `true` | Replace the face region directly with the generated result. |
| `render.feather` | `true` | Soften the edges of the composited region. |
| `render.patch_lowpass` | `0.0` | Apply low-pass filtering to soften the generated face region. |

If `--models-dir` or `--assets-dir` changes the download locations, update the configuration paths accordingly. See the [component README](https://github.com/spacemit-com/model-zoo-avatar/blob/main/README.md) for all settings.

## Performance Reference

Measured on K3 with Bianbu 4.0, `avatar_worker`, and the bundled configurations:

| Character | Audio duration | Frames | Feature extraction | MP4 rendering | Render speed | Steady frame rate |
| --- | --- | --- | --- | --- | --- | --- |
| Han Jie | 5.6 s | 140 | 0.77 s | 5.35 s | 28.8 fps | 30.1 fps |
| SpacemiT Xiaoge | 9.0 s | 225 | 1.06 s | 8.23 s | 29.0 fps | 29.9 fps |

The times shown for feature extraction and MP4 rendering both include model loading. The MP4 rendering time also includes video encoding. Performance may vary depending on system load and other factors.

## FAQ

### Download or verification failed

- Check your network connection and available disk space, then rerun the download command. The downloader reuses what it has already downloaded.
- Run `git pull` to update the source, then retry the download.
- If existing local files differ from the files being downloaded, add `--force` to overwrite them.

### Cannot extract `.tar.zst`

Install the extraction tool, then retry the download:

```bash
sudo apt install zstd
```

### `WAV must be 16kHz mono PCM16`

The input audio isn’t in the required format. Convert it as shown in [Use your own speech](#use-your-own-speech).

### `Video already exists` or `Output directory must be empty`

The program does not overwrite existing results. Choose a new output location, or remove old results after confirming you no longer need them.

### Only PNG frames were generated

Install FFmpeg, then render again to a new output location:

```bash
sudo apt install ffmpeg
```

### `This build has no SpaceMIT EP`

SpacemiT EP was not found at build time. Install it, remove the old build directory, and rebuild:

```bash
sudo apt install spacemit-onnxruntime
rm -rf build
cmake -S . -B build
cmake --build build -j4
```

### `pip install` reports `externally-managed-environment`

Bianbu does not allow direct changes to system Python. Create and activate a virtual environment as shown in [Python](#python).

### Rendering is slow

- Use `avatar_worker` instead of `avatar_file_demo`.
- Close other resource-intensive applications or inference services.
- Check `encoder` in the performance report. `libx264` means hardware encoding is not in use.

### Can I use a custom character?

Not directly. Each character needs a separately trained model, matching base frames, and landmarks. The supplied characters are Han Jie and SpacemiT Xiaoge.

### Can I use it for real-time conversations?

The component does not include speech recognition, an LLM, speech synthesis, or audio/video transport. The C++ and Python interfaces support streaming feature extraction and frame-by-frame rendering as a starting point for your own application.
