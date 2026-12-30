---
sidebar_position: 1
---

# SpacemiT AI Lab

**SpacemiT AI Lab** lets you evaluate model inference results and performance on the SpacemiT K3. If you do not have a development board, you can request a cloud K3 instance through a browser.

When using a local K3 device, launch AI Lab from the application menu if it is preinstalled. Otherwise, follow the installation instructions below to configure the local application and gateway.

## Key Capabilities

- **Cloud hardware access**: Request a cloud K3 instance and run inference directly on real hardware from a browser, with live results and performance metrics.
- **Vision models**: Object detection, image segmentation, pose estimation, and image classification.
- **Large language model chat**: Intelligent Q&A and text generation with streaming output.
- **Vision-language models (VLMs)**: Upload an image and ask questions in natural language to receive streamed analysis results.
- **Speech recognition (ASR)**: Audio-to-text transcription with real-time microphone input.
- **Speech synthesis (TTS)**: Text-to-speech playback.
- **Voice activity detection (VAD)**: Speech segment detection and boundary splitting.
- **Model performance dashboard**: View per-model performance metrics measured on real K3 hardware (FPS / RTF / token/s).

## Platform Support

| Platform & OS         | Supported |
| --------------------- | --------- |
| K1 Buildroot          | ❌ No        |
| K1 OpenHarmony        | ❌ No        |
| K1 Bianbu LXQt/GNOME  | ❌ No        |
| K3 Buildroot          | ❌ No        |
| K3 OpenHarmony        | ❌ No        |
| K3 Bianbu LXQt/GNOME  | ✅ Yes       |

## Technical Architecture

### System Architecture Diagram

![System architecture](../../../static/ailab-tech.png)

### Application Stack

- **Desktop framework**: Electron 41 (RISC-V optimized build, K3 local app)
- **Frontend**: Vanilla JavaScript + HTML5 + CSS3
- **Backend**: SpacemiT AI Gateway (port 18790)
- **Model inference**: Vision and speech models use ONNX Runtime, while large language models and vision-language models use SpacemiT-accelerated llama.cpp.

### Dependent Services

- **AI Gateway**: Unified inference gateway that exposes ASR / TTS / VAD / Vision / LLM / VLM domain APIs over HTTP/WebSocket (`/v1/asr`, `/v1/tts`, `/v1/vad`, `/v1/vision`, `/v1/chat/completions`, `/v1/vlm/chat/completions`).
- **llama-server**: A standalone service for LLM and VLM inference requests, which are forwarded by AI Gateway.
- **Model data source**: Latest model metadata and performance data are fetched from the SpacemiT Model Zoo.

### Workflows

1. **Cloud experience**

   Access AI Lab from the official website, request a cloud K3 instance, select a model, and view the inference results and performance metrics.

2. **Local experience**

   Launch AI Lab on the development board, download and run a model, and view the local inference results and performance metrics.

3. **LAN sharing**

   Launch the application → Copy the sharing link → Open the link in a browser on another device.

## Installation (K3 Local App)

### System Requirements

- **Operating system**: Bianbu 4.0 releases after rc4, with the LXQt or GNOME desktop environment.
- **Hardware**: SpacemiT K3 RISC-V device
- **Memory**: 8 GB or more recommended
- **Storage**: At least 10 GB free space (for model downloads)

### Installation Steps

```bash
sudo apt update
sudo apt install spacemit-ailab spacemit-ai-gateway
```

The installer automatically configures the required systemd services and creates a desktop shortcut.

### Verify the Installation

```bash
# Check AI Gateway service status
systemctl status spacemit-ai-gateway --no-pager

# Check the service endpoint
curl -fsS --max-time 5 http://127.0.0.1:18790/healthz
```

## Quick Start

### 1) Cloud Experience (Recommended)

No hardware required. Access the cloud platform directly:

1. Open [spacemit.com](https://www.spacemit.com/), click **Cloud**, select **AI Lab**, and navigate to the SpacemiT AI Lab cloud homepage.
   ![Cloud entry](../../../static/ailab-inter.png)

2. Click **Try Now** and wait for the system to allocate a cloud K3 instance (typically under 3 seconds).
3. Once the instance is ready, the browser is automatically redirected to the Model Center, where models can be run immediately.

> **Note**: Each session has a maximum duration of **2 hours**. The instance is automatically reclaimed when the session times out or the page is closed.

### 2) K3 Local App

Search for **AI Lab** in the system application menu, then launch it.
   ![Local entry](../../../static/ailab-start.png)

### 3) Interface Overview

After launch, the Model Center home page is displayed. It includes:

- **Top navigation bar**: LAN share link and copy button, auto-start on boot toggle, language switcher.
- **Instance status bar**: Displays remaining session time during cloud use.
- **Model category tabs**: Popular, LLM, Speech, Vision, VLM.
- **Model card grid**: Shows all available AI models with download and trial status.
- **Performance dashboard**: Per-model performance metrics on real K3 hardware.

![App home](../../../static/ailab.png)

## Features

### Cloud Instance Management

#### 1) Requesting an Instance

On the cloud platform home page, check the number of available instances, then click **Try Now** to obtain a dedicated K3 instance.

![Request instance](../../../static/ailab-1.png)

#### 2) Session Time

After entering the Model Center, the top status bar shows the remaining session time (up to 2 hours). A warning appears before the session expires.

![Instance status bar](../../../static/ailab-2.png)

![Release instance](../../../static/ailab-tip.png)

#### 3) Releasing an Instance

- **Automatic release**: The instance is reclaimed automatically after 2 hours or when the Model Center page is closed.

![Release instance](../../../static/ailab-free.png)

> **Cloud usage notice**: Before uploading images or audio recordings, or entering chat messages, ensure that the data is permitted to be processed in the cloud. Save any results you wish to keep before the instance is released.

### Model Center

#### 1) Browsing by Category

Click the category tabs at the top of the page to filter models:

- **Popular**: Most frequently used models.
- **Vision**: Object detection, image segmentation, pose estimation, image classification, and more.
- **LLM**: Conversational AI, text generation.
- **VLM**: Image understanding, visual question answering.
- **Speech**: ASR transcription, TTS synthesis, VAD detection.

![Model categories](../../../static/ailab-3.png)

#### 2) Model Card Details

Each model card shows:

- Model name and task type
- Input specification (dimensions / format)
- Deployment precision (INT8, FP16, etc.)
- Download state: **Not downloaded** (shows the **Download Model** button) / **Downloading** (shows progress) / **Downloaded** (shows the **Try Now** button)

### Downloading Models

- Click **Download Model** on the model card to start the download.
- Local models are managed by the service. First check `~/.cache/models/` under the account running the service, then confirm the actual model directory using the service configuration and the model management page.

![Download progress](../../../static/ailab-10.png)

### Vision Models

1. Find a vision model in the list (e.g., YOLOv8n, YOLOv11s) and click **Try Now**.
2. Select a sample image from the left sidebar, or click **Upload Image** to use a local file.
3. For object detection models, adjust the **Confidence** (default 0.35) and **IoU threshold** (default 0.45) as needed.
4. After inference, view the annotated result (bounding boxes / keypoints / segmentation masks) and the performance metrics.

![Vision model demo](../../../static/ailab-4.png)

**Supported vision tasks:**

| Task                 | Representative models                                      |
| -------------------- | ---------------------------------------------------------- |
| Object detection     | YOLOv8n/s/m, YOLOv11n/s/m, YOLOv5-Gesture, YOLOv5n-Face  |
| Image segmentation   | YOLOv8n/s/m-seg series                                     |
| Pose estimation      | YOLOv8n/s/m-pose series                                    |
| Image classification | ResNet50                                                   |

### Large Language Model Chat

1. Find an LLM (e.g., Qwen-3-0.6B) and click **Try Now**.
2. Enter a question in the input box at the bottom. You can also attach document links. Press Enter to send your message.
3. The model streams its response back.
4. Click the copy button next to any message to copy the response.

![LLM chat interface](../../../static/ailab-5.png)

**Supported LLM models:** Qwen2.5, Qwen3, Qwen3.5 series, and more.

### Vision-Language Models (VLMs)

Vision-language models (VLMs) can understand both images and text. Upload an image and enter a question. The model generates an answer based on the image content.

1. Select a vision-language model (e.g., FastVLM-0.5B) from the model list and click **Try Now**.
2. Select an image source in the left sidebar:
   - **Sample Images**: Click one of the built-in sample images.
   - **Upload Image**: Click the upload button and select an image from your local device. You can preview up to three images at a time. Click a thumbnail to switch the active image.
3. Enter your question in the prompt box (up to 200 characters), for example: "Describe the content of this image."
4. Click **Start Visual Understanding** and wait for the model to process the image. A “Processing, please wait...” animation appears in the right panel during inference.
5. When inference is complete, the right panel displays:
   - A thumbnail of the input image
   - A streamed response rendered in Markdown with a typewriter effect
   - Performance metrics, including **Latency, Time to First Token (TTFT), and Tokens/s**

![VLM chat](../../../static/ailab-vlm.png)


![VLM chat](../../../static/ailab-vlm-result.png)

**Supported VLM Models:**

| Model | Parameters | Size | Description |
| --- | --- | --- | --- |
| FastVLM-MM-0.5B (Q4_1) | 0.5B | ~766 MB | Smallest model with the fastest response time, ideal for quick validation |
| Qwen3.5-VL-0.8B | 0.8B | ~932 MB | Well-balanced performance |
| Qwen3.5-VL-2B | 2B | ~2.6 GB | Strong visual understanding capabilities |
| Qwen3.5-VL-4B | 4B | ~3.9 GB | High-accuracy image understanding |
| Qwen3-VL-30B-A3B (Q4_1) | 30B (MoE) | ~17.6 GB | Flagship model with the strongest visual understanding capabilities |

> **Notes:**
> - Only a single image is supported per inference request.
> - Each prompt is limited to 200 characters.
> - The model is automatically unloaded when you leave the page to free up memory.

### Speech Recognition (ASR)

1. Find an ASR model (e.g., SenseVoice) and click **Try Now**.
2. Choose an input method:
   - **Sample audio**: Click a sample in the left panel to transcribe it immediately.
   - **Upload audio**: WAV format supported.
   - **Live recording**: Click **Start Recording**, speak, then click **Stop Recording**. Transcription runs automatically.
3. The result panel displays the transcribed text and processing time.

![ASR result](../../../static/ailab-6.png)

### Speech Synthesis (TTS)

1. Find a TTS model (e.g., Matcha Icefall EN-US, Matcha Icefall ZH-Baker, Matcha Icefall ZH-EN) and click **Try Now**.
2. Enter text in the input box (up to 500 characters).
3. Select Chinese or English input based on the model.
4. Click **Generate Audio**. Playback starts automatically after synthesis completes.

![TTS interface](../../../static/ailab-7.png)

### Voice Activity Detection (VAD)

1. Find the VAD model (Silero VAD) and click **Try Now**.
2. Record audio or upload an audio file.
3. Detection results are displayed visually with speech activity segments and time boundaries.

![VAD result](../../../static/ailab-8.png)

### Model Performance Dashboard

View per-model performance metrics for K3 hardware at the bottom of the home page:

- Use the category tabs to filter LLM / Speech / Vision / VLM models.
- Metric definitions:

| Metric          | Full name         | Description                                                                                                            |
| --------------- | ----------------- | ---------------------------------------------------------------------------------------------------------------------- |
| PP128 (token/s) | Prompt Processing | Speed at which the model processes input prompts, measured over the first 128 tokens. Higher is better.                |
| TG128 (token/s) | Token Generation  | Speed at which the model generates output tokens, measured over subsequent 128 tokens. Higher is better.               |
| RTF             | Real-Time Factor  | The ratio of processing time to audio duration. An RTF below 1 means that processing takes less time than the audio duration. |
| FPS             | Frames Per Second | Number of image frames processed per second by vision models. Higher is better.                                       |
| Quantization    | Quantization type | Model compression precision (e.g., Q4_0, Q8_0, INT8, FP16). Lower precision means smaller size and faster speed.      |

![Performance dashboard](../../../static/ailab-9.png)

Models can also be downloaded from this view:

- Click the **Download** icon in the model row to start downloading.
- Files downloaded through the browser can be located in its download history. For models managed by the local inference service, check the model management page. Do not rely solely on filenames to determine which cache a model belongs to.

## Advanced Features

### Auto-Start on Boot

Toggle the **Auto-Start on Boot** switch in the top bar so AI Lab starts automatically with the system, making it always accessible to other devices on the local network.

### Language Switch

Click the language button (EN / Chinese) in the top-right corner to switch the interface language.

### LAN Sharing

LAN sharing is enabled automatically when the app starts.

1. Note the access URL shown at the top of the interface.
2. Other devices on the same local network can open that URL in any browser — no installation required.

![LAN sharing](../../../static/ailab-11.png)

## FAQ

### App fails to start

```bash
systemctl status spacemit-ai-gateway --no-pager
ss -ltn 'sport = :18790'
journalctl -u spacemit-ai-gateway -n 50 --no-pager
curl -fsS --max-time 5 http://127.0.0.1:18790/healthz
```

If the logs indicate that a restart is required, first confirm that no other inference tasks are using the service. Then run `sudo systemctl restart spacemit-ai-gateway` and check the health endpoint again.

### Model download fails

- Verify the network connection is working.
- Check available disk space: `df -h`
- Remove unused model files and retry.

### Inference is slow

- Use a smaller model variant (e.g., YOLOv8n instead of YOLOv8m, FastVLM-0.5B instead of Qwen3.5-VL-4B).
- Close other resource-intensive applications.
- Run only one inference task at a time.

### VLM Results Are Inaccurate?

- Try using a larger VLM model (for example, switch from FastVLM-0.5B to Qwen3.5-VL-2B).
- Refine your prompt by asking more specific questions.
- Ensure the uploaded image is clear and has sufficient resolution.

### LAN sharing is not accessible from other devices

- Confirm both devices are on the same local network.
- Check that port 8889 is allowed through the firewall.

### How do I view logs?

```bash
# Stream AI Gateway logs
journalctl -u spacemit-ai-gateway -f
```

### How do I uninstall the app?

First, preview the list of packages to be removed and confirm that the removal will not affect any components you still need.

```bash
apt-get -s remove spacemit-ailab
```

After reviewing the list, uninstall only AI Lab.

```bash
sudo apt remove spacemit-ailab
```

Other applications may still depend on AI Gateway. Check these dependencies separately before deciding whether to remove it. When cleaning up models, first verify their origin and usage, back up any models you want to retain, and remove unnecessary files individually. Do not delete the entire shared cache directory.

## Supported Models

| Type   | Representative Models                          | Format                    |
| ------ | ---------------------------------------------- | ------------------------- |
| LLM    | Qwen2.5 / Qwen3 / Qwen3.5 series               | GGUF                      |
| Vision | YOLOv5/v8/v11 series, ResNet50                 | ONNX                      |
| VLM    | FastVLM-0.5B, Qwen3.5 series, Qwen3-30B-A3B-VL | GGUF (packaged as tar.gz) |
| ASR    | SenseVoice, Qwen3-ASR                          | tar.gz                    |
| TTS    | Matcha-TTS (Chinese / English)                 | tar.gz                    |
| VAD    | Silero VAD                                     | tar.gz                    |

## Technical Support

- **Official documentation**: <https://www.spacemit.com/community/document>
- **Developer community**: <https://www.spacemit.com/community>
- **Issue feedback**: Submit via the community forum or GitLab Issues.
