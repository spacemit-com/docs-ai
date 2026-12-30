sidebar_position: 9

# ModelZoo

> ModelZoo provides performance snapshots for representative models. See [ai-sdk](https://github.com/spacemit-com/ai-sdk) for application examples and the **[SpacemiT-EP benchmark dashboard](https://spacemit-com.github.io/spacemit-ep-benchmark/)** for current results, backend comparisons, and historical trends ([benchmark repository](https://github.com/spacemit-com/spacemit-ep-benchmark)).

- [ModelZoo](#modelzoo)
  - [Base Models](#base-models)
    - [Live Benchmark Dashboard](#live-benchmark-dashboard)
    - [Benchmark Method](#benchmark-method)
    - [resnet](#resnet)
    - [mobilenet](#mobilenet)
    - [efficientnet](#efficientnet)
    - [ViT and Swin](#vit-and-swin)
    - [yolov5](#yolov5)
    - [yolov6](#yolov6)
    - [yolov8](#yolov8)
    - [yolo11](#yolo11)
    - [yolo12](#yolo12)
    - [yolov8-seg](#yolov8-seg)
    - [yolov8-pose](#yolov8-pose)
    - [Audio Models](#audio-models)
    - [Live Results for More Tasks](#live-results-for-more-tasks)
  - [Large Language Models](#large-language-models)
    - [K3](#k3)
      - [Benchmark Method](#benchmark-method-1)
      - [Qwen](#qwen)
      - [HunYuan](#hunyuan)
      - [Llama](#llama)
      - [Gemma](#gemma)
      - [MiniCPM](#minicpm)
    - [K1](#k1)
      - [Benchmark Method](#benchmark-method-2)
  - [Multimodal Large Models](#multimodal-large-models)
    - [Benchmark Method](#benchmark-method-3)
    - [VLM](#vlm)
    - [ASR](#asr)

## Base Models

### Live Benchmark Dashboard

[spacemit-ep-benchmark](https://github.com/spacemit-com/spacemit-ep-benchmark) publishes an interactive dashboard from CI archives. The links below open live results by platform and backend. Filter by model, precision, or status, or view historical trends.

| Platform / Backend | Dashboard | Description |
| --- | --- | --- |
| All-platform overview and trends | [Dashboard home](https://spacemit-com.github.io/spacemit-ep-benchmark/) | Pass rates, P50 variation summaries, and historical trends by platform |
| K3 · Default Eager | [K3 Default live results](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default#records) | ONNX Runtime + `SpacemiTExecutionProvider` (1 / 4 / 8 cores) |
| K3 · EPC AOT (TileCompiler) | [K3 EPC AOT live results](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/epc_tile#records) | Offline compilation and standalone runtime (4 / 8 cores, no ORT dependency) |
| K1 · Default Eager | [K1 Default live results](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k1/ort_default#records) | ONNX Runtime + `SpacemiTExecutionProvider` (1 / 4 cores) |
| K3-X100 · Default Eager | [K3-X100 live results](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3-x100/ort_default#records) | Live results for the K3 X100 backend |

The tables below are a **`2.1.0` series snapshot** from the `2026-12-20` archive, commit `88c2af09dc`. Release [2.1.0-a4](https://github.com/spacemit-com/spacemit-ep/releases/tag/2.1.0-a4) further optimizes FP16 Attention, depthwise convolution, and memory reuse for dynamic shapes.

- **K1**: `ONNX Runtime 1.31.1+spacemit.a0` · [spine-runtime 0.7.6](https://github.com/spacemit-com/spine-runtime/releases/tag/0.7.6) · SpacemiT K1-X MUSE-Pi (GP 1800 MHz) · `Bianbu 2.2 (Kernel 6.6.63)`
- **K3**: `ONNX Runtime 1.31.1+spacemit.a0` · [spine-runtime 0.7.6](https://github.com/spacemit-com/spine-runtime/releases/tag/0.7.6) · SpacemiT K3 Pico ITX (GP 2200 MHz / AI 1800 MHz) · `Bianbu 4.0.1 / 4.0.2 (Kernel 6.18.3-generic)`

### Benchmark Method

Like the dashboard, these tables report steady-state single-frame **P50 latency (ms)**. `—` means the archive did not include that configuration. Install [spine-runtime 0.7.6](https://github.com/spacemit-com/spine-runtime/releases/tag/0.7.6) for the target platform before running the benchmarks.

**1. Default Eager (ONNX Runtime + `SpacemiTExecutionProvider`):**

```bash
# Enter the extracted spacemit-ort.riscv64.<version> directory
export LD_LIBRARY_PATH="$PWD/lib${SPERT_LIB_DIR:+:$SPERT_LIB_DIR}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export SPACEMIT_EP_LIB="$PWD/lib/libonnxruntime_ep_spacemit.so"

# Set ${model_path} to the ONNX model and ${num_of_cores} to the thread count (K1: 1/4, K3: 1/4/8)
./bin/onnxruntime_perf_test \
    --plugin_ep_libs "spacemit_ep|$SPACEMIT_EP_LIB" \
    --plugin_eps SpacemiTExecutionProvider \
    --plugin_ep_options "SPACEMIT_EP_IMPL_BACKEND|default SPACEMIT_EP_INTRA_THREAD_NUM|${num_of_cores} SPACEMIT_EP_INTER_THREAD_NUM|1" \
    -C "session.qdqisint8allowed|1 session.inter_op.allow_spinning|0 session.intra_op.allow_spinning|0 optimization.disable_specified_optimizers|WeightBiasQuantization" \
    -x 1 -y 1 -m times -r 50 -I "${model_path}"
```

**2. EPC AOT (offline TileCompiler compilation and standalone EPC runtime, no ONNX Runtime):**

```bash
# Compile the bundle on the host with tools/epc_aot/epc_cli for the target thread count, then run on the device:
export LD_LIBRARY_PATH="$PWD/lib${SPERT_LIB_DIR:+:$SPERT_LIB_DIR}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
./build/riscv64/epc_model_runner --model "${bundle_dir}" --warmup 2 --runs 50
```

### resnet

Live results: [K3 Default](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default&q=resnet#records) · [K3 EPC AOT](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/epc_tile&q=resnet#records) · [K1 Default](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k1/ort_default&q=resnet#records)

- K1 (Default Eager)

| Model | type | shape | 1 Core (ms) | 4 Core (ms) |
| --- | --- | --- | ---: | ---: |
| [resnet18](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/resnet/resnet18.q.onnx) | int8 | 224x224 | 38.45 | 14.38 |
| resnet18 | fp16 | 224x224 | 269.17 | 86.33 |
| [resnet50](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/resnet/resnet50.q.onnx) | int8 | 224x224 | 95.82 | 33.46 |
| [resnet50](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/resnet/resnet50.fp16.onnx) | fp16 | 224x224 | 599.71 | 189.72 |
| resnet50 | fp32 | 224x224 | 781.44 | 345.30 |

- K3 (Default Eager / EPC AOT)

| Model | type | shape | Default 1 Core (ms) | Default 4 Core (ms) | Default 8 Core (ms) | EPC AOT 4 Core (ms) | EPC AOT 8 Core (ms) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [resnet18](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/resnet/resnet18.q.onnx) | int8 | 224x224 | 7.49 | 2.65 | 1.82 | — | — |
| resnet18 | fp16 | 224x224 | 17.24 | 6.29 | 4.35 | — | — |
| [resnet50](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/resnet/resnet50.q.onnx) | int8 | 224x224 | 19.19 | 6.91 | 4.72 | 6.96 | 4.49 |
| [resnet50](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/resnet/resnet50.fp16.onnx) | fp16 | 224x224 | 32.42 | 13.15 | 10.34 | 11.21 | 8.00 |
| resnet50 | fp32 | 224x224 | 286.39 | 106.93 | 63.26 | 92.81 | 54.20 |

### mobilenet

Live results: [K3 Default](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default&q=mobilenet#records) · [K3 EPC AOT](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/epc_tile&q=mobilenet#records) · [K1 Default](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k1/ort_default&q=mobilenet#records)

- K1 (Default Eager)

| Model | type | shape | 1 Core (ms) | 4 Core (ms) |
| --- | --- | --- | ---: | ---: |
| [mobilenet_v1](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/mobilenet/mobilenet_v1.q.onnx) | int8 | 224x224 | 30.09 | 10.64 |
| mobilenet_v1 | fp16 | 224x224 | 85.71 | 27.73 |
| [mobilenet_v2](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/mobilenet/mobilenet_v2.q.onnx) | int8 | 224x224 | 33.00 | 11.46 |
| mobilenet_v2 | fp16 | 224x224 | 59.89 | 21.09 |
| [mobilenet_v3_small](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/mobilenet/mobilenet_v3_small.fp16.onnx) | fp16 | 224x224 | 20.40 | 8.68 |
| [mobilenet_v3_large](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/mobilenet/mobilenet_v3_large.fp16.onnx) | fp16 | 224x224 | 55.90 | 21.98 |

- K3 (Default Eager / EPC AOT)

| Model | type | shape | Default 1 Core (ms) | Default 4 Core (ms) | Default 8 Core (ms) | EPC AOT 4 Core (ms) | EPC AOT 8 Core (ms) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [mobilenet_v1](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/mobilenet/mobilenet_v1.q.onnx) | int8 | 224x224 | 9.78 | 3.01 | 1.86 | 2.40 | 1.58 |
| mobilenet_v1 | fp16 | 224x224 | 8.55 | 2.97 | 2.05 | 2.44 | 1.74 |
| [mobilenet_v2](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/mobilenet/mobilenet_v2.q.onnx) | int8 | 224x224 | 11.62 | 3.62 | 2.35 | 2.90 | 1.81 |
| mobilenet_v2 | fp16 | 224x224 | 9.67 | 3.47 | 2.44 | 2.51 | 1.71 |
| [mobilenet_v3_small](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/mobilenet/mobilenet_v3_small.fp16.onnx) | fp16 | 224x224 | 5.59 | 2.24 | 1.70 | — | — |
| [mobilenet_v3_large](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/mobilenet/mobilenet_v3_large.fp16.onnx) | fp16 | 224x224 | 10.97 | 4.20 | 3.12 | — | — |

### efficientnet

Live results: [K3 Default](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default&q=efficientnet#records) · [K3 EPC AOT](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/epc_tile&q=efficientnet#records) · [K1 Default](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k1/ort_default&q=efficientnet#records)

- K1 (Default Eager)

| Model | type | shape | 1 Core (ms) | 4 Core (ms) |
| --- | --- | --- | ---: | ---: |
| [efficientnet_v1_b0](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/efficientnet/efficientnet_v1_b0.q.onnx) | int8 | 224x224 | 68.19 | 25.38 |
| [efficientnet_v1_b1](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/efficientnet/efficientnet_v1_b1.q.onnx) | int8 | 224x224 | 96.97 | 35.56 |
| [efficientnet_v2_s](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/efficientnet/efficientnet_v2_s.q.onnx) | int8 | 224x224 | 145.98 | 52.78 |
| [efficientnet_v1_b0](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/efficientnet/efficientnet_v1_b0.fp16.onnx) | fp16 | 224x224 | 106.64 | 38.22 |
| [efficientnet_v1_b1](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/efficientnet/efficientnet_v1_b1.fp16.onnx) | fp16 | 224x224 | 150.59 | 55.03 |
| [efficientnet_v2_s](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/efficientnet/efficientnet_v2_s.fp16.onnx) | fp16 | 224x224 | 491.15 | 165.47 |

- K3 (Default Eager / EPC AOT)

| Model | type | shape | Default 1 Core (ms) | Default 4 Core (ms) | Default 8 Core (ms) | EPC AOT 4 Core (ms) | EPC AOT 8 Core (ms) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [efficientnet_v1_b0](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/efficientnet/efficientnet_v1_b0.q.onnx) | int8 | 224x224 | 21.54 | 8.20 | 6.38 | 6.15 | 4.10 |
| [efficientnet_v1_b1](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/efficientnet/efficientnet_v1_b1.q.onnx) | int8 | 224x224 | 32.17 | 12.60 | 9.95 | 9.24 | 5.95 |
| [efficientnet_v2_s](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/efficientnet/efficientnet_v2_s.q.onnx) | int8 | 224x224 | 35.27 | 13.28 | 9.46 | 10.28 | 7.25 |
| [efficientnet_v1_b0](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/efficientnet/efficientnet_v1_b0.fp16.onnx) | fp16 | 224x224 | 25.53 | 9.19 | 6.34 | 7.82 | 4.80 |
| [efficientnet_v1_b1](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/efficientnet/efficientnet_v1_b1.fp16.onnx) | fp16 | 224x224 | 36.18 | 13.67 | 9.53 | 11.07 | 6.89 |
| [efficientnet_v2_s](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/efficientnet/efficientnet_v2_s.fp16.onnx) | fp16 | 224x224 | 46.15 | 17.01 | 11.63 | 14.40 | 10.04 |

### ViT and Swin

Live results: [K3 Default (ViT)](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default&q=vit#records) · [K3 Default (Swin)](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default&q=swin#records) · [K1 Default (ViT)](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k1/ort_default&q=vit#records) · [K1 Default (Swin)](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k1/ort_default&q=swin#records)

- K1 (Default Eager)

| Model | type | shape | 1 Core (ms) | 4 Core (ms) |
| --- | --- | --- | ---: | ---: |
| [vit_b_16](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/vit/vit_b_16.q.onnx) | int8 | 224x224 | 556.19 | 182.71 |
| [vit_b_16](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/vit/vit_b_16.fp16.onnx) | fp16 | 224x224 | 2317.61 | 656.20 |
| swin_tiny | int8 | 224x224 | 333.61 | 127.91 |
| swin_tiny | fp16 | 224x224 | 757.94 | 227.59 |
| swin_small | int8 | 224x224 | 527.21 | 200.02 |
| swin_small | fp16 | 224x224 | 1389.44 | 413.48 |

- K3 (Default Eager)

| Model | type | shape | 1 Core (ms) | 4 Core (ms) | 8 Core (ms) |
| --- | --- | --- | ---: | ---: | ---: |
| [vit_b_16](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/vit/vit_b_16.q.onnx) | int8 | 224x224 | 83.76 | 26.37 | 17.07 |
| [vit_b_16](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/vit/vit_b_16.fp16.onnx) | fp16 | 224x224 | 131.77 | 45.15 | 28.65 |
| swin_tiny | int8 | 224x224 | 203.50 | 59.18 | 34.95 |
| swin_tiny | fp16 | 224x224 | 125.42 | 37.36 | 22.25 |
| swin_small | int8 | 224x224 | 312.21 | 91.63 | 55.25 |
| swin_small | fp16 | 224x224 | 184.48 | 56.31 | 34.47 |

### yolov5

Live results: [K3 Default](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default&q=yolov5#records) · [K3 EPC AOT](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/epc_tile&q=yolov5#records) · [K1 Default](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k1/ort_default&q=yolov5#records)

- K1 (Default Eager)

| Model | type | shape | 1 Core (ms) | 4 Core (ms) |
| --- | --- | --- | ---: | ---: |
| [yolov5n](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov5/yolov5n.q.onnx) | int8 | 640x640 | 174.31 | 55.53 |
| [yolov5s](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov5/yolov5s.q.onnx) | int8 | 640x640 | 371.64 | 118.67 |
| [yolov5m](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov5/yolov5m.q.onnx) | int8 | 640x640 | 805.82 | 252.41 |
| yolov5n | fp16 | 640x640 | 688.45 | 204.10 |
| yolov5s | fp16 | 640x640 | 1894.86 | 563.44 |
| yolov5m | fp16 | 640x640 | 4873.10 | 1407.44 |

- K3 (Default Eager / EPC AOT)

| Model | type | shape | Default 1 Core (ms) | Default 4 Core (ms) | Default 8 Core (ms) | EPC AOT 4 Core (ms) | EPC AOT 8 Core (ms) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [yolov5n](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov5/yolov5n.q.onnx) | int8 | 640x640 | 41.62 | 12.72 | 7.73 | 12.45 | 7.51 |
| [yolov5s](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov5/yolov5s.q.onnx) | int8 | 640x640 | 72.03 | 21.39 | 13.05 | 20.28 | 12.24 |
| [yolov5m](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov5/yolov5m.q.onnx) | int8 | 640x640 | 149.93 | 43.40 | 26.08 | 42.26 | 25.03 |
| yolov5n | fp16 | 640x640 | 98.55 | 28.69 | 16.82 | 25.47 | 14.03 |
| yolov5s | fp16 | 640x640 | 157.51 | 45.95 | 26.68 | 42.74 | 23.17 |
| yolov5m | fp16 | 640x640 | 306.65 | 89.78 | 51.16 | 84.58 | 48.60 |

### yolov6

Live results: [K3 Default](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default&q=yolov6#records) · [K3 EPC AOT](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/epc_tile&q=yolov6#records) · [K1 Default](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k1/ort_default&q=yolov6#records)

- K1 (Default Eager)

| Model | type | shape | 1 Core (ms) | 4 Core (ms) |
| --- | --- | --- | ---: | ---: |
| [yolov6n](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov6/yolov6n.q.onnx) | int8 | 640x640 | 139.76 | 44.02 |
| [yolov6s](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov6/yolov6s.q.onnx) | int8 | 640x640 | 387.98 | 120.49 |
| yolov6m | int8 | 640x640 | 1204.29 | 384.20 |
| yolov6n | fp16 | 640x640 | 994.36 | 292.36 |
| yolov6s | fp16 | 640x640 | 3172.51 | 993.16 |
| yolov6m | fp16 | 640x640 | 11205.00 | 3255.05 |

- K3 (Default Eager / EPC AOT)

| Model | type | shape | Default 1 Core (ms) | Default 4 Core (ms) | Default 8 Core (ms) | EPC AOT 4 Core (ms) | EPC AOT 8 Core (ms) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [yolov6n](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov6/yolov6n.q.onnx) | int8 | 640x640 | 30.07 | 9.70 | 6.05 | 9.33 | 5.64 |
| [yolov6s](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov6/yolov6s.q.onnx) | int8 | 640x640 | 63.94 | 19.12 | 11.99 | 19.72 | 11.06 |
| yolov6m | int8 | 640x640 | 179.85 | 51.72 | 29.82 | 55.28 | 31.38 |
| yolov6n | fp16 | 640x640 | 48.09 | 15.08 | 9.12 | 13.81 | 8.76 |
| yolov6s | fp16 | 640x640 | 120.98 | 36.70 | 22.09 | 32.97 | 18.68 |
| yolov6m | fp16 | 640x640 | 414.90 | 124.17 | 70.43 | 133.87 | 77.90 |

### yolov8

Live results: [K3 Default](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default&q=yolov8#records) · [K3 EPC AOT](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/epc_tile&q=yolov8#records) · [K1 Default](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k1/ort_default&q=yolov8#records)

- K1 (Default Eager)

| Model | type | shape | 1 Core (ms) | 4 Core (ms) |
| --- | --- | --- | ---: | ---: |
| [yolov8n](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov8/yolov8n.q.onnx) | int8 | 640x640 | 185.49 | 62.28 |
| [yolov8s](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov8/yolov8s.q.onnx) | int8 | 640x640 | 405.98 | 130.82 |
| [yolov8m](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov8/yolov8m.q.onnx) | int8 | 640x640 | 879.17 | 276.61 |
| yolov8n | fp16 | 640x640 | 739.09 | 221.82 |
| yolov8s | fp16 | 640x640 | 2191.20 | 656.26 |
| yolov8m | fp16 | 640x640 | 6060.92 | 1740.54 |

- K3 (Default Eager / EPC AOT)

| Model | type | shape | Default 1 Core (ms) | Default 4 Core (ms) | Default 8 Core (ms) | EPC AOT 4 Core (ms) | EPC AOT 8 Core (ms) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [yolov8n](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov8/yolov8n.q.onnx) | int8 | 640x640 | 41.79 | 13.04 | 8.11 | 12.05 | 7.42 |
| [yolov8s](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov8/yolov8s.q.onnx) | int8 | 640x640 | 75.43 | 23.00 | 14.24 | 21.73 | 12.92 |
| [yolov8m](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov8/yolov8m.q.onnx) | int8 | 640x640 | 159.80 | 46.61 | 27.92 | 44.94 | 26.24 |
| yolov8n | fp16 | 640x640 | 68.08 | 21.33 | 12.77 | 18.97 | 11.13 |
| yolov8s | fp16 | 640x640 | 134.15 | 40.34 | 24.02 | 37.93 | 21.59 |
| yolov8m | fp16 | 640x640 | 285.25 | 83.49 | 51.35 | 82.07 | 47.18 |

### yolo11

Live results: [K3 Default](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default&q=yolo11#records) · [K3 EPC AOT](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/epc_tile&q=yolo11#records) · [K1 Default](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k1/ort_default&q=yolo11#records)

- K1 (Default Eager)

| Model | type | shape | 1 Core (ms) | 4 Core (ms) |
| --- | --- | --- | ---: | ---: |
| yolo11n | int8 | 640x640 | 206.19 | 71.61 |
| yolo11n | fp16 | 640x640 | 599.37 | 187.56 |

- K3 (Default Eager / EPC AOT)

| Model | type | shape | Default 1 Core (ms) | Default 4 Core (ms) | Default 8 Core (ms) | EPC AOT 4 Core (ms) | EPC AOT 8 Core (ms) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| yolo11n | int8 | 640x640 | 49.06 | 15.11 | 9.61 | 13.99 | 8.93 |
| yolo11n | fp16 | 640x640 | 72.69 | 22.36 | 13.66 | 20.20 | 11.66 |

### yolo12

Live results: [K3 Default](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default&q=yolo12#records) · [K3 EPC AOT](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/epc_tile&q=yolo12#records) · [K1 Default](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k1/ort_default&q=yolo12#records)

- K1 (Default Eager)

| Model | type | shape | 1 Core (ms) | 4 Core (ms) |
| --- | --- | --- | ---: | ---: |
| [yolo12n](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolo12/yolo12n.q.onnx) | int8 | 640x640 | 347.54 | 108.29 |
| [yolo12s](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolo12/yolo12s.q.onnx) | int8 | 640x640 | 721.83 | 223.86 |
| [yolo12m](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolo12/yolo12m.q.onnx) | int8 | 640x640 | 1702.37 | 549.32 |
| yolo12n | fp16 | 640x640 | 731.77 | 226.18 |
| yolo12s | fp16 | 640x640 | 1930.04 | 583.41 |
| yolo12m | fp16 | 640x640 | 5226.35 | 1600.49 |

- K3 (Default Eager / EPC AOT)

| Model | type | shape | Default 1 Core (ms) | Default 4 Core (ms) | Default 8 Core (ms) | EPC AOT 4 Core (ms) | EPC AOT 8 Core (ms) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [yolo12n](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolo12/yolo12n.q.onnx) | int8 | 640x640 | 84.55 | 24.76 | 15.20 | 23.10 | 13.98 |
| [yolo12s](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolo12/yolo12s.q.onnx) | int8 | 640x640 | 154.38 | 44.53 | 25.94 | 42.04 | 24.01 |
| [yolo12m](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolo12/yolo12m.q.onnx) | int8 | 640x640 | 304.03 | 88.33 | 52.45 | 81.54 | 44.83 |
| yolo12n | fp16 | 640x640 | 105.96 | 31.36 | 19.27 | 29.34 | 17.38 |
| yolo12s | fp16 | 640x640 | 203.75 | 60.64 | 35.04 | 55.75 | 31.84 |
| yolo12m | fp16 | 640x640 | 440.23 | 130.86 | 83.79 | 132.58 | 73.05 |

### yolov8-seg

Live results: [K3 Default](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default&q=segmentation_yolov8#records) · [K1 Default](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k1/ort_default&q=segmentation_yolov8#records)

- K1 (Default Eager)

| Model | type | shape | 1 Core (ms) | 4 Core (ms) |
| --- | --- | --- | ---: | ---: |
| [yolov8n-seg](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov8_seg/yolov8n-seg.q.onnx) | int8 | 640x640 | 231.79 | 76.51 |
| [yolov8s-seg](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov8_seg/yolov8s-seg.q.onnx) | int8 | 640x640 | 526.73 | 169.26 |
| [yolov8m-seg](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov8_seg/yolov8m-seg.q.onnx) | int8 | 640x640 | 1112.93 | 347.17 |

- K3 (Default Eager)

| Model | type | shape | 1 Core (ms) | 4 Core (ms) | 8 Core (ms) |
| --- | --- | --- | ---: | ---: | ---: |
| [yolov8n-seg](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov8_seg/yolov8n-seg.q.onnx) | int8 | 640x640 | 61.50 | 18.07 | 11.53 |
| [yolov8s-seg](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov8_seg/yolov8s-seg.q.onnx) | int8 | 640x640 | 107.75 | 31.51 | 19.27 |
| [yolov8m-seg](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov8_seg/yolov8m-seg.q.onnx) | int8 | 640x640 | 211.66 | 60.20 | 35.63 |

### yolov8-pose

Live results: [K3 Default](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default&q=pose_yolov8#records) · [K1 Default](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k1/ort_default&q=pose_yolov8#records)

- K1 (Default Eager)

| Model | type | shape | 1 Core (ms) | 4 Core (ms) |
| --- | --- | --- | ---: | ---: |
| [yolov8n-pose](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov8_pose/yolov8n-pose.q.onnx) | int8 | 640x640 | 199.49 | 72.01 |
| [yolov8s-pose](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov8_pose/yolov8s-pose.q.onnx) | int8 | 640x640 | 431.82 | 144.19 |
| [yolov8m-pose](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov8_pose/yolov8m-pose.q.onnx) | int8 | 640x640 | 908.88 | 292.56 |

- K3 (Default Eager)

| Model | type | shape | 1 Core (ms) | 4 Core (ms) | 8 Core (ms) |
| --- | --- | --- | ---: | ---: | ---: |
| [yolov8n-pose](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov8_pose/yolov8n-pose.q.onnx) | int8 | 640x640 | 48.18 | 15.08 | 9.77 |
| [yolov8s-pose](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov8_pose/yolov8s-pose.q.onnx) | int8 | 640x640 | 83.81 | 25.59 | 16.21 |
| [yolov8m-pose](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov8_pose/yolov8m-pose.q.onnx) | int8 | 640x640 | 168.74 | 49.29 | 29.95 |

### Audio Models

Live results: [K3 Default](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default&q=speech#records) · [K1 Default](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k1/ort_default&q=speech#records)

The table reports **P50 latency (ms)** for one forward pass with Default Eager at the fixed input size shown in the `shape` column.

- K1 (Default Eager)

| Model | type | shape | 4 Core (ms) |
| --- | --- | --- | ---: |
| [SenseVoice Small](https://archive.spacemit.com/spacemit-ai/model_zoo/asr/sensevoice.tar.gz) | dynq | T=50 | 256.04 |
| Matcha-TTS Acoustic | dynq | L=16 | 388.35 |
| Qwen3-ASR 1.7B Encoder Frontend | dynq | [1,128,100] | 40.98 |
| Qwen3-ASR 1.7B Encoder Backend | dynq | T=128 | 723.85 |

- K3 (Default Eager)

| Model | type | shape | 1 Core (ms) | 2 Core (ms) | 4 Core (ms) | 8 Core (ms) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [SenseVoice Small](https://archive.spacemit.com/spacemit-ai/model_zoo/asr/sensevoice.tar.gz) | dynq | T=50 | — | 109.62 | 73.76 | 57.16 |
| Matcha-TTS Acoustic | dynq | L=16 | — | 293.34 | 203.38 | 124.69 |
| Qwen3-ASR 0.6B Encoder Frontend | dynq | [1,128,100] | 16.01 | — | 5.84 | 3.87 |
| Qwen3-ASR 0.6B Encoder Backend | dynq | T=128 | 117.86 | — | 45.40 | 33.35 |
| Qwen3-ASR 1.7B Encoder Frontend | dynq | [1,128,100] | — | 8.82 | 5.96 | 3.81 |
| Qwen3-ASR 1.7B Encoder Backend | dynq | T=128 | — | 182.35 | 118.87 | 88.87 |

> Historical end-to-end speech RTF (`spacemit-ort 2.0.6`): MeloTTS (`dyn_int8`) K1 4 Core RTF `0.984`, K3 4 Core RTF `0.530`; SenseVoice (`dyn_int8`) K3 4 Core RTF `0.1124`, 8 Core RTF `0.1380`. Qwen3-ASR / Fun-ASR Nano / Gemma4 ASR end-to-end RTF is reported in [ASR](#asr).

### Live Results for More Tasks

Beyond the representative models above, `spacemit-ep-benchmark` archives 130+ models and precision configurations (FP32, FP16, INT8, and dynamic quantization). Browse the latest measurements by task, including P50/average/P95 latency, throughput, memory use, and historical trends.

| Task | Representative Models | Dashboard Links |
| --- | --- | --- |
| More image classification models | RepVGG, ResNeXt-50, SE-ResNet-50, Inception V1/V3, Inception-ResNet V2, MnasNet, ShuffleNet V2, SqueezeNet, Swin | [K3 Default (Inception)](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default&q=inception#records) · [RepVGG](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default&q=repvgg#records) · [Swin](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default&q=swin#records) |
| Open-vocabulary, query-based, and point-cloud detection | YOLOv8s-WorldV2, RF-DETR Nano, CenterPoint | [K3 Default (Detection)](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default&q=detection#records) · [K1 Default](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k1/ort_default&q=detection#records) |
| Semantic and prompt-based segmentation | DeepLabV3+ (MobileNetV3-L / ResNet-50), YOLOE-v8s-Seg, MobileSAM Decoder | [K3 Default (Segmentation)](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default&q=segmentation#records) · [K1 Default](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k1/ort_default&q=segmentation#records) |
| Depth estimation and stereo disparity | Depth Anything 3 Small, LAS2-M | [K3 Default (Depth)](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default&q=depth#records) · [K1 Default](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k1/ort_default&q=depth#records) |
| Object tracking and feature matching | AVTrack DeiT Depth6, MixFormer V2, LightGlue | [LightGlue](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default&q=lightglue#records) · [AVTrack](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default&q=avtrack#records) · [MixFormer](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default&q=mixformer#records) |
| Face recognition, action recognition, emotion recognition, and NLP | ArcFace MobileFaceNet, ST-GCN, Emotion LSTM, Laya | [ArcFace](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default&q=arcface#records) · [ST-GCN](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default&q=stgcn#records) · [LSTM](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default&q=lstm#records) · [Laya](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default&q=laya#records) |
| Full archive and model list | 79 models and 158 configuration IDs, including Zipformer, Piper, MeloTTS, vision encoders, and ALIKED | [Latest cases](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default#records) · [Model reference](https://github.com/spacemit-com/spacemit-ep-benchmark/blob/main/cases/README.md) |

## Large Language Models

### K3

> - llama.cpp version: [0.2.6](https://github.com/spacemit-com/llama.cpp/releases/download/v0.2.6/spacemit-llama.cpp.riscv64.0.2.6.tar.gz) · [SpineRuntime](https://github.com/spacemit-com/spine-runtime)
> - OS: bianbu-4.0.8
> - Date: 2026-12-07

#### Benchmark Method

PP128 measures prefill throughput for 128 input tokens, and TG128 measures generation throughput for 128 tokens with an empty context. Short tests are timed 3 times after warmup, and the table reports the average.

For long tests, PP10240 measures prefill throughput for 10,240 input tokens. TG128 (10K context) only measures the time to generate 128 tokens after 10,240 tokens are already present. Long tests are timed once after warmup.

`-lm none` loads model weights into memory through regular file reads, disabling file memory mapping (`mmap`) and memory locking (`mlock`). Replace the paths in the examples with the actual installation directories and GGUF file path.

```bash
export LLAMA_CPP_DIR=/path/to/spacemit-llama.cpp.riscv64.0.2.6
export SPINE_RUNTIME_DIR=/path/to/spine-runtime
export MODEL_PATH=/path/to/model.gguf
export LD_LIBRARY_PATH="$LLAMA_CPP_DIR/lib:$SPINE_RUNTIME_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export GGML_SPACEMIT_BACKEND=1
export GGML_SPACEMIT_WORKERS=8
export SPACEMIT_PERFER_CORE_ID=8,9,10,11,12,13,14,15

# Short-context PP128 and TG128
"$LLAMA_CPP_DIR/bin/llama-bench" -m "$MODEL_PATH" --device SPACEMIT0 \
  -t 8 -b 2048 -ub 128 -fa on -ctk f16 -ctv f16 -lm none \
  -p 128 -n 128 -r 3 -o json

# Long-context PP10240
"$LLAMA_CPP_DIR/bin/llama-bench" -m "$MODEL_PATH" --device SPACEMIT0 \
  -t 8 -b 2048 -ub 2048 -fa on -ctk f16 -ctv f16 -lm none \
  -p 10240 -n 0 -r 1 -o json

# Long-context TG128 (10,240 tokens already present)
"$LLAMA_CPP_DIR/bin/llama-bench" -m "$MODEL_PATH" --device SPACEMIT0 \
  -t 8 -b 2048 -ub 2048 -fa on -ctk f16 -ctv f16 -lm none \
  -p 0 -n 128 -d 10240 -r 1 -o json
```

#### Qwen

| Model | Quantization | PP128 (token/s) | TG128 (token/s) | PP10240 (token/s) | TG128 (10K context, token/s) |
| --- | --- | ---: | ---: | ---: | ---: |
| [Qwen3-0.6B](https://www.modelscope.cn/models/unsloth/Qwen3-0.6B-GGUF/file/view/master/Qwen3-0.6B-Q4_0.gguf?status=2) | Q4_0 | 1138.51 | 49.00 | ----- | ----- |
| [Qwen3-1.7B](https://www.modelscope.cn/models/unsloth/Qwen3-1.7B-GGUF/file/view/master/Qwen3-1.7B-Q4_0.gguf?status=2) | Q4_0 | 516.95 | 20.41 | ----- | ----- |
| [Qwen3-30B-A3B-Instruct-2507](https://www.modelscope.cn/models/unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF/file/view/master/Qwen3-30B-A3B-Instruct-2507-Q4_0.gguf?status=2) | Q4_0 | 114.35 | 11.53 | 41.66 | 4.89 |
| [Qwen3.5-0.8B](https://www.modelscope.cn/models/unsloth/Qwen3.5-0.8B-GGUF/file/view/master/Qwen3.5-0.8B-Q4_0.gguf?status=2) | Q4_0 | 563.09 | 34.07 | ----- | ----- |
| [Qwen3.5-2B](https://www.modelscope.cn/models/unsloth/Qwen3.5-2B-GGUF/file/view/master/Qwen3.5-2B-Q4_0.gguf?status=2) | Q4_0 | 349.17 | 18.02 | 356.28 | 15.56 |
| [Qwen3.5-35B-A3B](https://huggingface.co/unsloth/Qwen3.5-35B-A3B-GGUF/blob/main/Qwen3.5-35B-A3B-UD-Q4_K_XL.gguf) | UD-Q4_K_XL | 63.08 | 8.21 | 68.44 | 7.29 |
| [Qwen3.6-35B-A3B](https://modelscope.cn/models/bartowski/Qwen_Qwen3.6-35B-A3B-GGUF/resolve/master/Qwen_Qwen3.6-35B-A3B-Q4_0.gguf?view=false) | Q4_0 | 96.93 | 10.35 | 116.24 | 8.84 |

#### HunYuan

| Model | Quantization | PP128 (token/s) | TG128 (token/s) |
| --- | --- | ---: | ---: |
| [HY-MT1.5-1.8B-XH](https://modelscope.cn/models/shoujiekeji/HY-MT1.5-1.8B-GGUF/resolve/d642e5aee877db6215d9e931791f5dc6cc8a5305/HY-MT1.5-1.8B-XH-Q4_K_M.gguf) | Q4_K_M | 369.76 | 18.43 |

#### Llama

| Model | Quantization | PP128 (token/s) | TG128 (token/s) |
| --- | --- | ---: | ---: |
| [Llama 2 7B](https://www.modelscope.cn/models/TheBloke/Llama-2-7B-GGUF/resolve/master/llama-2-7b.Q4_0.gguf) | Q4_0 | 154.16 | 5.92 |

#### Gemma

| Model | Quantization | PP128 (token/s) | TG128 (token/s) | PP10240 (token/s) | TG128 (10K context, token/s) |
| --- | --- | ---: | ---: | ---: | ---: |
| [Gemma-4-E2B-it](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/90f9618340396838ee7ff5b0ba2da27da62953d3/gemma-4-E2B-it-Q4_0.gguf) | Q4_0 | 242.47 | 15.48 | 247.24 | 13.56 |

#### MiniCPM

| Model | Quantization | PP128 (token/s) | TG128 (token/s) | PP10240 (token/s) | TG128 (10K context, token/s) |
| --- | --- | ---: | ---: | ---: | ---: |
| [MiniCPM5-2B](https://huggingface.co/bartowski/MiniCPM5-2B-GGUF/resolve/31fee0334c4ed9f1e079afe586ba30cb83e0f883/MiniCPM5-2B-Q4_0.gguf) | Q4_0 | 357.78 | 15.65 | ----- | ----- |
| [MiniCPM5-15B-A2.5B](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-15B-A2.5B-GGUF/resolve/master/MiniCPM5-15B-A2.5B-Q4_K_M.gguf) | Q4_K_M | 117.38 | 13.28 | 56.05 | 4.94 |

### K1

> - llama.cpp version: [0.2.6](https://github.com/spacemit-com/llama.cpp/releases/download/v0.2.6/spacemit-llama.cpp.riscv64.0.2.6.tar.gz) · [SpineRuntime](https://github.com/spacemit-com/spine-runtime)
> - OS: bianbu-2.2
> - Date: 2026-12-07

#### Benchmark Method

PP128 and TG128 are each timed 3 times after warmup, and the table reports the average. Replace the paths in the examples with the actual installation directories and GGUF file path.

```bash
export LLAMA_CPP_DIR=/path/to/spacemit-llama.cpp.riscv64.0.2.6
export SPINE_RUNTIME_DIR=/path/to/spine-runtime
export MODEL_PATH=/path/to/model.gguf
export LD_LIBRARY_PATH="$LLAMA_CPP_DIR/lib:$SPINE_RUNTIME_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export GGML_SPACEMIT_BACKEND=1
GGML_SPACEMIT_WORKERS=4 SPACEMIT_PERFER_CORE_ID=0,1,2,3 \
  "$LLAMA_CPP_DIR/bin/llama-bench" -m "$MODEL_PATH" --device SPACEMIT0 \
  -t 4 -b 2048 -ub 128 -fa on -ctk f16 -ctv f16 -lm none \
  -p 128 -n 128 -r 3 -o json
```

| Model | Quantization | PP128 (token/s) | TG128 (token/s) |
| --- | --- | ---: | ---: |
| [Qwen3-0.6B](https://www.modelscope.cn/models/unsloth/Qwen3-0.6B-GGUF/file/view/master/Qwen3-0.6B-Q4_0.gguf?status=2) | Q4_0 | 58.27 | 11.28 |
| [Qwen3-1.7B](https://www.modelscope.cn/models/unsloth/Qwen3-1.7B-GGUF/file/view/master/Qwen3-1.7B-Q4_0.gguf?status=2) | Q4_0 | 17.41 | 5.12 |
| [Qwen3.5-0.8B](https://www.modelscope.cn/models/unsloth/Qwen3.5-0.8B-GGUF/file/view/master/Qwen3.5-0.8B-Q4_0.gguf?status=2) | Q4_0 | 23.42 | 6.80 |
| [Qwen3.5-2B](https://www.modelscope.cn/models/unsloth/Qwen3.5-2B-GGUF/file/view/master/Qwen3.5-2B-Q4_0.gguf?status=2) | Q4_0 | 9.87 | 3.12 |
| [HY-MT1.5-1.8B-XH](https://modelscope.cn/models/shoujiekeji/HY-MT1.5-1.8B-GGUF/resolve/d642e5aee877db6215d9e931791f5dc6cc8a5305/HY-MT1.5-1.8B-XH-Q4_K_M.gguf) | Q4_K_M | 13.44 | 3.98 |
| [MiniCPM5-2B](https://huggingface.co/bartowski/MiniCPM5-2B-GGUF/resolve/31fee0334c4ed9f1e079afe586ba30cb83e0f883/MiniCPM5-2B-Q4_0.gguf) | Q4_0 | 10.95 | 3.83 |

## Multimodal Large Models

- K3
> - llama.cpp version: [0.2.6](https://github.com/spacemit-com/llama.cpp/releases/download/v0.2.6/spacemit-llama.cpp.riscv64.0.2.6.tar.gz) · [SpineRuntime](https://github.com/spacemit-com/spine-runtime)
> - Inference engine version: [SpacemiT ONNX Runtime 2.0.8](https://github.com/spacemit-com/onnxruntime/releases/download/2.0.8/spacemit-ort.riscv64.2.0.8.tar.gz)
> - OS: bianbu-4.0.1
> - Date: 2026-12-09

- K1
> - llama.cpp version: [0.2.6](https://github.com/spacemit-com/llama.cpp/releases/download/v0.2.6/spacemit-llama.cpp.riscv64.0.2.6.tar.gz) · [SpineRuntime](https://github.com/spacemit-com/spine-runtime)
> - Inference engine version: [SpacemiT ONNX Runtime 2.0.8](https://github.com/spacemit-com/onnxruntime/releases/download/2.0.8/spacemit-ort.riscv64.2.0.8.tar.gz)
> - OS: bianbu-2.2
> - Date: 2026-12-09

### Benchmark Method

The following example uses K3: set the actual installation directories, model directory, and GGUF file path. For K1, change `LLM_THREADS` to 4 and the core list to `0,1,2,3`.

```bash
export LLAMA_CPP_DIR=/path/to/spacemit-llama.cpp.riscv64.0.2.6
export ORT_DIR=/path/to/spacemit-ort.riscv64.2.0.8
export SPINE_RUNTIME_DIR=/path/to/spine-runtime
export LD_LIBRARY_PATH="$LLAMA_CPP_DIR/lib:$ORT_DIR/lib:$SPINE_RUNTIME_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

export GGML_SPACEMIT_BACKEND=1
export SPACEMIT_PERFER_CORE_ID=8,9,10,11,12,13,14,15
MODEL_DIR=/path/to/model
MODEL_GGUF="$MODEL_DIR/model.gguf"
LLM_THREADS=8
export GGML_SPACEMIT_WORKERS="$LLM_THREADS"

# Enable the following line only when testing Qwen3-VL-30B-A3B
# export SPACEMIT_EP_DENSE_ACCURACY_LEVEL=1

"$LLAMA_CPP_DIR/bin/llama-server" -m "$MODEL_GGUF" \
  --media-backend smt --smt-config-dir "$MODEL_DIR" --device SPACEMIT0 -ngl 99 \
  -t "$LLM_THREADS" -tb "$LLM_THREADS" -np 1 -c 4096 -b 2048 -ub 512 \
  -ctk f16 -ctv f16 -fa on -lm none --reasoning off --jinja \
  --warmup --cache-ram 0 --no-cache-prompt --host 127.0.0.1 --port 8080
```

### VLM

The duration in the table runs from when the preprocessed tensor enters the vision encoder until the image embedding is returned. Vision encoding uses SpacemiT EP, and each entry is the average of 3 runs after warmup. Qwen3-VL-30B-A3B is tested with the vision encoder loaded separately.

- K3 (LLM 8 cores)

| Model | Image Size | VisionEncoder 4 Core (ms) | VisionEncoder 8 Core (ms) |
| --- | --- | ---: | ---: |
| [fastvlm-0.5B](https://archive.spacemit.com/spacemit-ai/model_zoo/vlm/fastvlm-mm-0.5b-q4_1.tar.gz) | 512 × 512 | 238.64 | 146.04 |
| [Qwen3-VL-30B-A3B](https://archive.spacemit.com/spacemit-ai/model_zoo/vlm/qwen30ba3b-mm-q4_1.tar.gz) | 768 × 768 | 3665.92 | 2553.65 |
| [Qwen3.5-0.8B](https://archive.spacemit.com/spacemit-ai/model_zoo/vlm/Qwen3.5-0.8B.tar.gz) | 384 × 384 | 217.81 | 160.28 |
| [Qwen3.5-2B](https://archive.spacemit.com/spacemit-ai/model_zoo/vlm/Qwen3.5-2B.tar.gz) | 384 × 384 | 602.63 | 593.70 |
| [Qwen3.5-4B](https://archive.spacemit.com/spacemit-ai/model_zoo/vlm/Qwen3.5-4B.tar.gz) | 384 × 384 | 603.96 | 581.64 |

- K1 (LLM 4 cores)

| Model | Image Size | VisionEncoder 4 Core (ms) |
| --- | --- | ---: |
| [fastvlm-0.5B](https://archive.spacemit.com/spacemit-ai/model_zoo/vlm/fastvlm-mm-0.5b-q4_1.tar.gz) | 512 × 512 | 2623.96 |
| [Qwen3.5-0.8B](https://archive.spacemit.com/spacemit-ai/model_zoo/vlm/Qwen3.5-0.8B.tar.gz) | 384 × 384 | 2045.49 |
| [Qwen3.5-2B](https://archive.spacemit.com/spacemit-ai/model_zoo/vlm/Qwen3.5-2B.tar.gz) | 384 × 384 | 6582.24 |

### ASR

Audio encoding for Qwen3-ASR and Fun-ASR Nano uses SpacemiT EP. Gemma4 ASR uses the default CPU EP.

- K3

| Model | Quantization | Thread Configuration | RTF |
| --- | --- | --- | ---: |
| [Qwen3-ASR 0.6B](https://archive.spacemit.com/spacemit-ai/model_zoo/asr/qwen3-asr-0.6B-dynq-q40.tar.gz) | Q4_0 + INT8 dynamic-quantized ONNX | LLM 8 / AudioEncoder 4 | 0.152 |
| [Qwen3-ASR 1.7B](https://archive.spacemit.com/spacemit-ai/model_zoo/asr/qwen3-asr-1.7B-dynq-q40.tar.gz) | Q4_0 + INT8 dynamic-quantized ONNX | LLM 8 / AudioEncoder 4 | 0.317 |
| [Fun-ASR Nano](https://archive.spacemit.com/spacemit-ai/model_zoo/asr/fun-asr-nano-2512-qq-q4km.tar.gz) | Q4_K_M + INT8 dynamic-quantized ONNX | LLM 4 / AudioEncoder 4 | 0.183 |
| [Gemma4 ASR E2B](https://archive.spacemit.com/spacemit-ai/model_zoo/asr/gemma4-asr-E2B-q40.tar.gz) | Q4_0 + INT8 dynamic-quantized ONNX | LLM 8 / ORT CPU (default) | 1.224 (transcription) / 1.194 (translation) |

- K1

| Model | Quantization | Thread Configuration | RTF |
| --- | --- | --- | ---: |
| [Qwen3-ASR 0.6B](https://archive.spacemit.com/spacemit-ai/model_zoo/asr/qwen3-asr-0.6B-dynq-q40.tar.gz) | Q4_0 + INT8 dynamic-quantized ONNX | LLM 4 / AudioEncoder 4 | 1.050 |
| [Qwen3-ASR 1.7B](https://archive.spacemit.com/spacemit-ai/model_zoo/asr/qwen3-asr-1.7B-dynq-q40.tar.gz) | Q4_0 + INT8 dynamic-quantized ONNX | LLM 4 / AudioEncoder 4 | 2.175 |
| [Fun-ASR Nano](https://archive.spacemit.com/spacemit-ai/model_zoo/asr/fun-asr-nano-2512-qq-q4km.tar.gz) | Q4_K_M + INT8 dynamic-quantized ONNX | LLM 4 / AudioEncoder 4 | 1.053 |

- Qwen3-ASR transcription uses two Chinese audio clips of 1.620 s and 14.158 s.
- Fun-ASR Nano transcription uses Chinese (14.158 s), English (7.176 s), and Japanese (7.224 s) audio.
- Gemma4 ASR transcription uses 14.158 s Chinese audio. Translation uses Japanese (7.224 s), Korean (4.644 s), and Cantonese (5.184 s) audio.
