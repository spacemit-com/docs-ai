sidebar_position: 9

# ModelZoo
>
> ModelZoo 展示核心代表模型的版本性能快照，模型应用示例请参考 [ai-sdk](https://github.com/spacemit-com/ai-sdk)。基础模型的实时最新全量数据、多后端对比与历史趋势请直接访问 **[SpacemiT-EP 在线跑分看板](https://spacemit-com.github.io/spacemit-ep-benchmark/)**（基准仓库：[spacemit-ep-benchmark](https://github.com/spacemit-com/spacemit-ep-benchmark)）。

- [ModelZoo](#modelzoo)
  - [基础模型](#基础模型)
    - [实时跑分看板直达](#实时跑分看板直达)
    - [测试方式](#测试方式)
    - [resnet](#resnet)
    - [mobilenet](#mobilenet)
    - [efficientnet](#efficientnet)
    - [vit 与 swin](#vit-与-swin)
    - [yolov5](#yolov5)
    - [yolov6](#yolov6)
    - [yolov8](#yolov8)
    - [yolo11](#yolo11)
    - [yolo12](#yolo12)
    - [yolov8-seg](#yolov8-seg)
    - [yolov8-pose](#yolov8-pose)
    - [音频模型](#音频模型)
    - [更多任务模型实时查询](#更多任务模型实时查询)
  - [大模型](#大模型)
    - [K3](#k3)
      - [测试方式](#测试方式-1)
      - [Qwen](#qwen)
      - [HunYuan](#hunyuan)
      - [Llama](#llama)
      - [Gemma](#gemma)
      - [MiniCPM](#minicpm)
    - [K1](#k1)
      - [测试方式](#测试方式-2)
  - [多模态大模型](#多模态大模型)
    - [测试方式](#测试方式-3)
    - [VLM](#vlm)
    - [ASR](#asr)

## 基础模型

### 实时跑分看板直达

[spacemit-ep-benchmark](https://github.com/spacemit-com/spacemit-ep-benchmark) 随 CI 归档自动发布在线交互看板，点击下方入口可直接进入对应平台与后端的最新实时数据表（支持按模型、精度、状态筛选及查看历史曲线）：

| 平台 / 后端 | 实时看板入口 | 说明 |
| --- | --- | --- |
| 全部平台总览与趋势 | [打开看板首页](https://spacemit-com.github.io/spacemit-ep-benchmark/) | 查看各平台通过率、P50 波动摘要与历史趋势曲线 |
| K3 · Default Eager | [K3 Default 实时数据](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default#records) | ONNX Runtime + `SpacemiTExecutionProvider`（1 / 4 / 8 核） |
| K3 · EPC AOT（TileCompiler） | [K3 EPC AOT 实时数据](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/epc_tile#records) | 离线编译独立运行时（4 / 8 核，零 ORT 依赖） |
| K1 · Default Eager | [K1 Default 实时数据](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k1/ort_default#records) | ONNX Runtime + `SpacemiTExecutionProvider`（1 / 4 核） |
| K3-X100 · Default Eager | [K3-X100 实时数据](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3-x100/ort_default#records) | K3 X100 后端实时数据 |

下方表格为 **`2.1.0` 系列版本快照**（取自 `2026-12-20` 归档 commit `88c2af09dc`；最新发布版 [2.1.0-a4](https://github.com/spacemit-com/spacemit-ep/releases/tag/2.1.0-a4) 在此基线上进一步优化了 FP16 Attention、深度卷积与动态形状内存复用）：

- **K1**：`ONNX Runtime 1.31.1+spacemit.a0` · [spine-runtime 0.7.6](https://github.com/spacemit-com/spine-runtime/releases/tag/0.7.6) · SpacemiT K1-X MUSE-Pi（GP 1800 MHz）· `Bianbu 2.2 (Kernel 6.6.63)`
- **K3**：`ONNX Runtime 1.31.1+spacemit.a0` · [spine-runtime 0.7.6](https://github.com/spacemit-com/spine-runtime/releases/tag/0.7.6) · SpacemiT K3 Pico ITX（GP 2200 MHz / AI 1800 MHz）· `Bianbu 4.0.1 / 4.0.2 (Kernel 6.18.3-generic)`

### 测试方式

下表统一报告稳态单帧推理 **P50 延迟（ms）**（与在线看板口径一致）；`—` 表示当前归档未包含该配置。运行前请先安装对应平台的 [spine-runtime 0.7.6](https://github.com/spacemit-com/spine-runtime/releases/tag/0.7.6)。

**1. Default Eager（ONNX Runtime + `SpacemiTExecutionProvider`）：**

```bash
# 进入解压后的 spacemit-ort.riscv64.<version> 目录
export LD_LIBRARY_PATH="$PWD/lib${SPERT_LIB_DIR:+:$SPERT_LIB_DIR}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export SPACEMIT_EP_LIB="$PWD/lib/libonnxruntime_ep_spacemit.so"

# 将 ${model_path} 替换为 ONNX 模型路径，${num_of_cores} 设为线程数（K1: 1/4，K3: 1/4/8）
./bin/onnxruntime_perf_test \
    --plugin_ep_libs "spacemit_ep|$SPACEMIT_EP_LIB" \
    --plugin_eps SpacemiTExecutionProvider \
    --plugin_ep_options "SPACEMIT_EP_IMPL_BACKEND|default SPACEMIT_EP_INTRA_THREAD_NUM|${num_of_cores} SPACEMIT_EP_INTER_THREAD_NUM|1" \
    -C "session.qdqisint8allowed|1 session.inter_op.allow_spinning|0 session.intra_op.allow_spinning|0 optimization.disable_specified_optimizers|WeightBiasQuantization" \
    -x 1 -y 1 -m times -r 50 -I "${model_path}"
```

**2. EPC AOT（TileCompiler 离线编译 + 独立 EPC 运行时，无需 ONNX Runtime）：**

```bash
# 先在主机使用 tools/epc_aot/epc_cli 编译出目标线程数的 bundle，再在设备端运行：
export LD_LIBRARY_PATH="$PWD/lib${SPERT_LIB_DIR:+:$SPERT_LIB_DIR}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
./build/riscv64/epc_model_runner --model "${bundle_dir}" --warmup 2 --runs 50
```

### resnet

实时最新数据：[K3 Default](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default&q=resnet#records) · [K3 EPC AOT](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/epc_tile&q=resnet#records) · [K1 Default](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k1/ort_default&q=resnet#records)

- K1（Default Eager）

| 模型名 | type | shape | 1 Core (ms) | 4 Core (ms) |
| --- | --- | --- | ---: | ---: |
| [resnet18](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/resnet/resnet18.q.onnx) | int8 | 224x224 | 38.45 | 14.38 |
| resnet18 | fp16 | 224x224 | 269.17 | 86.33 |
| [resnet50](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/resnet/resnet50.q.onnx) | int8 | 224x224 | 95.82 | 33.46 |
| [resnet50](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/resnet/resnet50.fp16.onnx) | fp16 | 224x224 | 599.71 | 189.72 |
| resnet50 | fp32 | 224x224 | 781.44 | 345.30 |

- K3（Default Eager / EPC AOT）

| 模型名 | type | shape | Default 1 Core (ms) | Default 4 Core (ms) | Default 8 Core (ms) | EPC AOT 4 Core (ms) | EPC AOT 8 Core (ms) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [resnet18](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/resnet/resnet18.q.onnx) | int8 | 224x224 | 7.49 | 2.65 | 1.82 | — | — |
| resnet18 | fp16 | 224x224 | 17.24 | 6.29 | 4.35 | — | — |
| [resnet50](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/resnet/resnet50.q.onnx) | int8 | 224x224 | 19.19 | 6.91 | 4.72 | 6.96 | 4.49 |
| [resnet50](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/resnet/resnet50.fp16.onnx) | fp16 | 224x224 | 32.42 | 13.15 | 10.34 | 11.21 | 8.00 |
| resnet50 | fp32 | 224x224 | 286.39 | 106.93 | 63.26 | 92.81 | 54.20 |

### mobilenet

实时最新数据：[K3 Default](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default&q=mobilenet#records) · [K3 EPC AOT](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/epc_tile&q=mobilenet#records) · [K1 Default](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k1/ort_default&q=mobilenet#records)

- K1（Default Eager）

| 模型名 | type | shape | 1 Core (ms) | 4 Core (ms) |
| --- | --- | --- | ---: | ---: |
| [mobilenet_v1](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/mobilenet/mobilenet_v1.q.onnx) | int8 | 224x224 | 30.09 | 10.64 |
| mobilenet_v1 | fp16 | 224x224 | 85.71 | 27.73 |
| [mobilenet_v2](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/mobilenet/mobilenet_v2.q.onnx) | int8 | 224x224 | 33.00 | 11.46 |
| mobilenet_v2 | fp16 | 224x224 | 59.89 | 21.09 |
| [mobilenet_v3_small](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/mobilenet/mobilenet_v3_small.fp16.onnx) | fp16 | 224x224 | 20.40 | 8.68 |
| [mobilenet_v3_large](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/mobilenet/mobilenet_v3_large.fp16.onnx) | fp16 | 224x224 | 55.90 | 21.98 |

- K3（Default Eager / EPC AOT）

| 模型名 | type | shape | Default 1 Core (ms) | Default 4 Core (ms) | Default 8 Core (ms) | EPC AOT 4 Core (ms) | EPC AOT 8 Core (ms) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [mobilenet_v1](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/mobilenet/mobilenet_v1.q.onnx) | int8 | 224x224 | 9.78 | 3.01 | 1.86 | 2.40 | 1.58 |
| mobilenet_v1 | fp16 | 224x224 | 8.55 | 2.97 | 2.05 | 2.44 | 1.74 |
| [mobilenet_v2](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/mobilenet/mobilenet_v2.q.onnx) | int8 | 224x224 | 11.62 | 3.62 | 2.35 | 2.90 | 1.81 |
| mobilenet_v2 | fp16 | 224x224 | 9.67 | 3.47 | 2.44 | 2.51 | 1.71 |
| [mobilenet_v3_small](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/mobilenet/mobilenet_v3_small.fp16.onnx) | fp16 | 224x224 | 5.59 | 2.24 | 1.70 | — | — |
| [mobilenet_v3_large](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/mobilenet/mobilenet_v3_large.fp16.onnx) | fp16 | 224x224 | 10.97 | 4.20 | 3.12 | — | — |

### efficientnet

实时最新数据：[K3 Default](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default&q=efficientnet#records) · [K3 EPC AOT](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/epc_tile&q=efficientnet#records) · [K1 Default](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k1/ort_default&q=efficientnet#records)

- K1（Default Eager）

| 模型名 | type | shape | 1 Core (ms) | 4 Core (ms) |
| --- | --- | --- | ---: | ---: |
| [efficientnet_v1_b0](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/efficientnet/efficientnet_v1_b0.q.onnx) | int8 | 224x224 | 68.19 | 25.38 |
| [efficientnet_v1_b1](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/efficientnet/efficientnet_v1_b1.q.onnx) | int8 | 224x224 | 96.97 | 35.56 |
| [efficientnet_v2_s](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/efficientnet/efficientnet_v2_s.q.onnx) | int8 | 224x224 | 145.98 | 52.78 |
| [efficientnet_v1_b0](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/efficientnet/efficientnet_v1_b0.fp16.onnx) | fp16 | 224x224 | 106.64 | 38.22 |
| [efficientnet_v1_b1](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/efficientnet/efficientnet_v1_b1.fp16.onnx) | fp16 | 224x224 | 150.59 | 55.03 |
| [efficientnet_v2_s](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/efficientnet/efficientnet_v2_s.fp16.onnx) | fp16 | 224x224 | 491.15 | 165.47 |

- K3（Default Eager / EPC AOT）

| 模型名 | type | shape | Default 1 Core (ms) | Default 4 Core (ms) | Default 8 Core (ms) | EPC AOT 4 Core (ms) | EPC AOT 8 Core (ms) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [efficientnet_v1_b0](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/efficientnet/efficientnet_v1_b0.q.onnx) | int8 | 224x224 | 21.54 | 8.20 | 6.38 | 6.15 | 4.10 |
| [efficientnet_v1_b1](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/efficientnet/efficientnet_v1_b1.q.onnx) | int8 | 224x224 | 32.17 | 12.60 | 9.95 | 9.24 | 5.95 |
| [efficientnet_v2_s](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/efficientnet/efficientnet_v2_s.q.onnx) | int8 | 224x224 | 35.27 | 13.28 | 9.46 | 10.28 | 7.25 |
| [efficientnet_v1_b0](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/efficientnet/efficientnet_v1_b0.fp16.onnx) | fp16 | 224x224 | 25.53 | 9.19 | 6.34 | 7.82 | 4.80 |
| [efficientnet_v1_b1](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/efficientnet/efficientnet_v1_b1.fp16.onnx) | fp16 | 224x224 | 36.18 | 13.67 | 9.53 | 11.07 | 6.89 |
| [efficientnet_v2_s](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/efficientnet/efficientnet_v2_s.fp16.onnx) | fp16 | 224x224 | 46.15 | 17.01 | 11.63 | 14.40 | 10.04 |

### vit 与 swin

实时最新数据：[K3 Default（ViT）](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default&q=vit#records) · [K3 Default（Swin）](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default&q=swin#records) · [K1 Default（ViT）](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k1/ort_default&q=vit#records) · [K1 Default（Swin）](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k1/ort_default&q=swin#records)

- K1（Default Eager）

| 模型名 | type | shape | 1 Core (ms) | 4 Core (ms) |
| --- | --- | --- | ---: | ---: |
| [vit_b_16](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/vit/vit_b_16.q.onnx) | int8 | 224x224 | 556.19 | 182.71 |
| [vit_b_16](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/vit/vit_b_16.fp16.onnx) | fp16 | 224x224 | 2317.61 | 656.20 |
| swin_tiny | int8 | 224x224 | 333.61 | 127.91 |
| swin_tiny | fp16 | 224x224 | 757.94 | 227.59 |
| swin_small | int8 | 224x224 | 527.21 | 200.02 |
| swin_small | fp16 | 224x224 | 1389.44 | 413.48 |

- K3（Default Eager）

| 模型名 | type | shape | 1 Core (ms) | 4 Core (ms) | 8 Core (ms) |
| --- | --- | --- | ---: | ---: | ---: |
| [vit_b_16](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/vit/vit_b_16.q.onnx) | int8 | 224x224 | 83.76 | 26.37 | 17.07 |
| [vit_b_16](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/vit/vit_b_16.fp16.onnx) | fp16 | 224x224 | 131.77 | 45.15 | 28.65 |
| swin_tiny | int8 | 224x224 | 203.50 | 59.18 | 34.95 |
| swin_tiny | fp16 | 224x224 | 125.42 | 37.36 | 22.25 |
| swin_small | int8 | 224x224 | 312.21 | 91.63 | 55.25 |
| swin_small | fp16 | 224x224 | 184.48 | 56.31 | 34.47 |

### yolov5

实时最新数据：[K3 Default](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default&q=yolov5#records) · [K3 EPC AOT](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/epc_tile&q=yolov5#records) · [K1 Default](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k1/ort_default&q=yolov5#records)

- K1（Default Eager）

| 模型名 | type | shape | 1 Core (ms) | 4 Core (ms) |
| --- | --- | --- | ---: | ---: |
| [yolov5n](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov5/yolov5n.q.onnx) | int8 | 640x640 | 174.31 | 55.53 |
| [yolov5s](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov5/yolov5s.q.onnx) | int8 | 640x640 | 371.64 | 118.67 |
| [yolov5m](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov5/yolov5m.q.onnx) | int8 | 640x640 | 805.82 | 252.41 |
| yolov5n | fp16 | 640x640 | 688.45 | 204.10 |
| yolov5s | fp16 | 640x640 | 1894.86 | 563.44 |
| yolov5m | fp16 | 640x640 | 4873.10 | 1407.44 |

- K3（Default Eager / EPC AOT）

| 模型名 | type | shape | Default 1 Core (ms) | Default 4 Core (ms) | Default 8 Core (ms) | EPC AOT 4 Core (ms) | EPC AOT 8 Core (ms) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [yolov5n](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov5/yolov5n.q.onnx) | int8 | 640x640 | 41.62 | 12.72 | 7.73 | 12.45 | 7.51 |
| [yolov5s](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov5/yolov5s.q.onnx) | int8 | 640x640 | 72.03 | 21.39 | 13.05 | 20.28 | 12.24 |
| [yolov5m](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov5/yolov5m.q.onnx) | int8 | 640x640 | 149.93 | 43.40 | 26.08 | 42.26 | 25.03 |
| yolov5n | fp16 | 640x640 | 98.55 | 28.69 | 16.82 | 25.47 | 14.03 |
| yolov5s | fp16 | 640x640 | 157.51 | 45.95 | 26.68 | 42.74 | 23.17 |
| yolov5m | fp16 | 640x640 | 306.65 | 89.78 | 51.16 | 84.58 | 48.60 |

### yolov6

实时最新数据：[K3 Default](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default&q=yolov6#records) · [K3 EPC AOT](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/epc_tile&q=yolov6#records) · [K1 Default](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k1/ort_default&q=yolov6#records)

- K1（Default Eager）

| 模型名 | type | shape | 1 Core (ms) | 4 Core (ms) |
| --- | --- | --- | ---: | ---: |
| [yolov6n](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov6/yolov6n.q.onnx) | int8 | 640x640 | 139.76 | 44.02 |
| [yolov6s](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov6/yolov6s.q.onnx) | int8 | 640x640 | 387.98 | 120.49 |
| yolov6m | int8 | 640x640 | 1204.29 | 384.20 |
| yolov6n | fp16 | 640x640 | 994.36 | 292.36 |
| yolov6s | fp16 | 640x640 | 3172.51 | 993.16 |
| yolov6m | fp16 | 640x640 | 11205.00 | 3255.05 |

- K3（Default Eager / EPC AOT）

| 模型名 | type | shape | Default 1 Core (ms) | Default 4 Core (ms) | Default 8 Core (ms) | EPC AOT 4 Core (ms) | EPC AOT 8 Core (ms) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [yolov6n](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov6/yolov6n.q.onnx) | int8 | 640x640 | 30.07 | 9.70 | 6.05 | 9.33 | 5.64 |
| [yolov6s](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov6/yolov6s.q.onnx) | int8 | 640x640 | 63.94 | 19.12 | 11.99 | 19.72 | 11.06 |
| yolov6m | int8 | 640x640 | 179.85 | 51.72 | 29.82 | 55.28 | 31.38 |
| yolov6n | fp16 | 640x640 | 48.09 | 15.08 | 9.12 | 13.81 | 8.76 |
| yolov6s | fp16 | 640x640 | 120.98 | 36.70 | 22.09 | 32.97 | 18.68 |
| yolov6m | fp16 | 640x640 | 414.90 | 124.17 | 70.43 | 133.87 | 77.90 |

### yolov8

实时最新数据：[K3 Default](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default&q=yolov8#records) · [K3 EPC AOT](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/epc_tile&q=yolov8#records) · [K1 Default](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k1/ort_default&q=yolov8#records)

- K1（Default Eager）

| 模型名 | type | shape | 1 Core (ms) | 4 Core (ms) |
| --- | --- | --- | ---: | ---: |
| [yolov8n](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov8/yolov8n.q.onnx) | int8 | 640x640 | 185.49 | 62.28 |
| [yolov8s](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov8/yolov8s.q.onnx) | int8 | 640x640 | 405.98 | 130.82 |
| [yolov8m](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov8/yolov8m.q.onnx) | int8 | 640x640 | 879.17 | 276.61 |
| yolov8n | fp16 | 640x640 | 739.09 | 221.82 |
| yolov8s | fp16 | 640x640 | 2191.20 | 656.26 |
| yolov8m | fp16 | 640x640 | 6060.92 | 1740.54 |

- K3（Default Eager / EPC AOT）

| 模型名 | type | shape | Default 1 Core (ms) | Default 4 Core (ms) | Default 8 Core (ms) | EPC AOT 4 Core (ms) | EPC AOT 8 Core (ms) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [yolov8n](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov8/yolov8n.q.onnx) | int8 | 640x640 | 41.79 | 13.04 | 8.11 | 12.05 | 7.42 |
| [yolov8s](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov8/yolov8s.q.onnx) | int8 | 640x640 | 75.43 | 23.00 | 14.24 | 21.73 | 12.92 |
| [yolov8m](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov8/yolov8m.q.onnx) | int8 | 640x640 | 159.80 | 46.61 | 27.92 | 44.94 | 26.24 |
| yolov8n | fp16 | 640x640 | 68.08 | 21.33 | 12.77 | 18.97 | 11.13 |
| yolov8s | fp16 | 640x640 | 134.15 | 40.34 | 24.02 | 37.93 | 21.59 |
| yolov8m | fp16 | 640x640 | 285.25 | 83.49 | 51.35 | 82.07 | 47.18 |

### yolo11

实时最新数据：[K3 Default](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default&q=yolo11#records) · [K3 EPC AOT](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/epc_tile&q=yolo11#records) · [K1 Default](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k1/ort_default&q=yolo11#records)

- K1（Default Eager）

| 模型名 | type | shape | 1 Core (ms) | 4 Core (ms) |
| --- | --- | --- | ---: | ---: |
| yolo11n | int8 | 640x640 | 206.19 | 71.61 |
| yolo11n | fp16 | 640x640 | 599.37 | 187.56 |

- K3（Default Eager / EPC AOT）

| 模型名 | type | shape | Default 1 Core (ms) | Default 4 Core (ms) | Default 8 Core (ms) | EPC AOT 4 Core (ms) | EPC AOT 8 Core (ms) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| yolo11n | int8 | 640x640 | 49.06 | 15.11 | 9.61 | 13.99 | 8.93 |
| yolo11n | fp16 | 640x640 | 72.69 | 22.36 | 13.66 | 20.20 | 11.66 |

### yolo12

实时最新数据：[K3 Default](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default&q=yolo12#records) · [K3 EPC AOT](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/epc_tile&q=yolo12#records) · [K1 Default](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k1/ort_default&q=yolo12#records)

- K1（Default Eager）

| 模型名 | type | shape | 1 Core (ms) | 4 Core (ms) |
| --- | --- | --- | ---: | ---: |
| [yolo12n](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolo12/yolo12n.q.onnx) | int8 | 640x640 | 347.54 | 108.29 |
| [yolo12s](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolo12/yolo12s.q.onnx) | int8 | 640x640 | 721.83 | 223.86 |
| [yolo12m](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolo12/yolo12m.q.onnx) | int8 | 640x640 | 1702.37 | 549.32 |
| yolo12n | fp16 | 640x640 | 731.77 | 226.18 |
| yolo12s | fp16 | 640x640 | 1930.04 | 583.41 |
| yolo12m | fp16 | 640x640 | 5226.35 | 1600.49 |

- K3（Default Eager / EPC AOT）

| 模型名 | type | shape | Default 1 Core (ms) | Default 4 Core (ms) | Default 8 Core (ms) | EPC AOT 4 Core (ms) | EPC AOT 8 Core (ms) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [yolo12n](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolo12/yolo12n.q.onnx) | int8 | 640x640 | 84.55 | 24.76 | 15.20 | 23.10 | 13.98 |
| [yolo12s](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolo12/yolo12s.q.onnx) | int8 | 640x640 | 154.38 | 44.53 | 25.94 | 42.04 | 24.01 |
| [yolo12m](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolo12/yolo12m.q.onnx) | int8 | 640x640 | 304.03 | 88.33 | 52.45 | 81.54 | 44.83 |
| yolo12n | fp16 | 640x640 | 105.96 | 31.36 | 19.27 | 29.34 | 17.38 |
| yolo12s | fp16 | 640x640 | 203.75 | 60.64 | 35.04 | 55.75 | 31.84 |
| yolo12m | fp16 | 640x640 | 440.23 | 130.86 | 83.79 | 132.58 | 73.05 |

### yolov8-seg

实时最新数据：[K3 Default](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default&q=segmentation_yolov8#records) · [K1 Default](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k1/ort_default&q=segmentation_yolov8#records)

- K1（Default Eager）

| 模型名 | type | shape | 1 Core (ms) | 4 Core (ms) |
| --- | --- | --- | ---: | ---: |
| [yolov8n-seg](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov8_seg/yolov8n-seg.q.onnx) | int8 | 640x640 | 231.79 | 76.51 |
| [yolov8s-seg](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov8_seg/yolov8s-seg.q.onnx) | int8 | 640x640 | 526.73 | 169.26 |
| [yolov8m-seg](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov8_seg/yolov8m-seg.q.onnx) | int8 | 640x640 | 1112.93 | 347.17 |

- K3（Default Eager）

| 模型名 | type | shape | 1 Core (ms) | 4 Core (ms) | 8 Core (ms) |
| --- | --- | --- | ---: | ---: | ---: |
| [yolov8n-seg](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov8_seg/yolov8n-seg.q.onnx) | int8 | 640x640 | 61.50 | 18.07 | 11.53 |
| [yolov8s-seg](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov8_seg/yolov8s-seg.q.onnx) | int8 | 640x640 | 107.75 | 31.51 | 19.27 |
| [yolov8m-seg](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov8_seg/yolov8m-seg.q.onnx) | int8 | 640x640 | 211.66 | 60.20 | 35.63 |

### yolov8-pose

实时最新数据：[K3 Default](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default&q=pose_yolov8#records) · [K1 Default](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k1/ort_default&q=pose_yolov8#records)

- K1（Default Eager）

| 模型名 | type | shape | 1 Core (ms) | 4 Core (ms) |
| --- | --- | --- | ---: | ---: |
| [yolov8n-pose](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov8_pose/yolov8n-pose.q.onnx) | int8 | 640x640 | 199.49 | 72.01 |
| [yolov8s-pose](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov8_pose/yolov8s-pose.q.onnx) | int8 | 640x640 | 431.82 | 144.19 |
| [yolov8m-pose](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov8_pose/yolov8m-pose.q.onnx) | int8 | 640x640 | 908.88 | 292.56 |

- K3（Default Eager）

| 模型名 | type | shape | 1 Core (ms) | 4 Core (ms) | 8 Core (ms) |
| --- | --- | --- | ---: | ---: | ---: |
| [yolov8n-pose](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov8_pose/yolov8n-pose.q.onnx) | int8 | 640x640 | 48.18 | 15.08 | 9.77 |
| [yolov8s-pose](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov8_pose/yolov8s-pose.q.onnx) | int8 | 640x640 | 83.81 | 25.59 | 16.21 |
| [yolov8m-pose](https://archive.spacemit.com/spacemit-ai/model_zoo/vision/yolov8_pose/yolov8m-pose.q.onnx) | int8 | 640x640 | 168.74 | 49.29 | 29.95 |

### 音频模型

实时最新数据：[K3 Default](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default&q=speech#records) · [K1 Default](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k1/ort_default&q=speech#records)

下表为 `Default Eager` 下的单次模型前向 **P50 延迟（ms）**（使用固定样本输入尺寸，见 `shape` 列）：

- K1（Default Eager）

| 模型名 | type | shape | 4 Core (ms) |
| --- | --- | --- | ---: |
| [SenseVoice Small](https://archive.spacemit.com/spacemit-ai/model_zoo/asr/sensevoice.tar.gz) | dynq | T=50 | 256.04 |
| Matcha-TTS Acoustic | dynq | L=16 | 388.35 |
| Qwen3-ASR 1.7B Encoder Frontend | dynq | [1,128,100] | 40.98 |
| Qwen3-ASR 1.7B Encoder Backend | dynq | T=128 | 723.85 |

- K3（Default Eager）

| 模型名 | type | shape | 1 Core (ms) | 2 Core (ms) | 4 Core (ms) | 8 Core (ms) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [SenseVoice Small](https://archive.spacemit.com/spacemit-ai/model_zoo/asr/sensevoice.tar.gz) | dynq | T=50 | — | 109.62 | 73.76 | 57.16 |
| Matcha-TTS Acoustic | dynq | L=16 | — | 293.34 | 203.38 | 124.69 |
| Qwen3-ASR 0.6B Encoder Frontend | dynq | [1,128,100] | 16.01 | — | 5.84 | 3.87 |
| Qwen3-ASR 0.6B Encoder Backend | dynq | T=128 | 117.86 | — | 45.40 | 33.35 |
| Qwen3-ASR 1.7B Encoder Frontend | dynq | [1,128,100] | — | 8.82 | 5.96 | 3.81 |
| Qwen3-ASR 1.7B Encoder Backend | dynq | T=128 | — | 182.35 | 118.87 | 88.87 |

> 端到端语音 RTF 参考（`spacemit-ort 2.0.6` 历史测试口径）：MeloTTS (`dyn_int8`) K1 4 Core RTF `0.984`、K3 4 Core RTF `0.530`；SenseVoice (`dyn_int8`) K3 4 Core RTF `0.1124`、8 Core RTF `0.1380`。Qwen3-ASR / Fun-ASR Nano / Gemma4 ASR 端到端 RTF 见下方 [ASR](#asr) 章节。

### 更多任务模型实时查询

除上述核心代表模型外，`spacemit-ep-benchmark` 持续归档 130+ 个模型与多精度配置（含 FP32 / FP16 / INT8 / 动态量化），可按任务直接进入在线看板查看最新实测结果（含 P50 / Avg / P95、吞吐、内存占用与历史趋势）：

| 任务类别 | 覆盖代表模型 | 实时看板直达 |
| --- | --- | --- |
| 更多图像分类 | RepVGG、ResNeXt-50、SE-ResNet-50、Inception V1/V3、Inception-ResNet V2、MnasNet、ShuffleNet V2、SqueezeNet、Swin | [K3 Default（Inception）](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default&q=inception#records) · [RepVGG](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default&q=repvgg#records) · [Swin](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default&q=swin#records) |
| 开放词表 / 查询式 / 点云检测 | YOLOv8s-WorldV2、RF-DETR Nano、CenterPoint | [K3 Default（Detection）](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default&q=detection#records) · [K1 Default](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k1/ort_default&q=detection#records) |
| 语义分割与提示式分割 | DeepLabV3+（MobileNetV3-L / ResNet-50）、YOLOE-v8s-Seg、MobileSAM Decoder | [K3 Default（Segmentation）](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default&q=segmentation#records) · [K1 Default](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k1/ort_default&q=segmentation#records) |
| 深度估计与双目视差 | Depth Anything 3 Small、LAS2-M | [K3 Default（Depth）](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default&q=depth#records) · [K1 Default](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k1/ort_default&q=depth#records) |
| 目标跟踪与特征匹配 | AVTrack DeiT Depth6、MixFormer V2、LightGlue | [LightGlue](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default&q=lightglue#records) · [AVTrack](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default&q=avtrack#records) · [MixFormer](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default&q=mixformer#records) |
| 人脸、动作、情绪与 NLP | ArcFace MobileFaceNet、ST-GCN、Emotion LSTM、Laya | [ArcFace](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default&q=arcface#records) · [ST-GCN](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default&q=stgcn#records) · [LSTM](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default&q=lstm#records) · [Laya](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default&q=laya#records) |
| 全部归档与模型清单 | 共 79 个模型 / 158 个配置 ID（含 Zipformer / Piper / MeloTTS / 视觉编码器 / ALIKED 等持续新增用例） | [全部最新用例](https://spacemit-com.github.io/spacemit-ep-benchmark/?group=k3/ort_default#records) · [模型速查表](https://github.com/spacemit-com/spacemit-ep-benchmark/blob/main/cases/README.md) |

## 大模型

### K3

> - llama.cpp版本：[0.2.6](https://github.com/spacemit-com/llama.cpp/releases/download/v0.2.6/spacemit-llama.cpp.riscv64.0.2.6.tar.gz) · [SpineRuntime](https://github.com/spacemit-com/spine-runtime)
> - OS：bianbu-4.0.8
> - date：2026-12-07

#### 测试方式

PP128 测量 128 个输入 token 的预填充吞吐，TG128 测量空上下文下生成 128 个 token 的吞吐。短测预热后各计时 3 次，表中取均值。

长测的 PP10240 测量 10,240 个输入 token 的预填充吞吐。TG128（10K 上下文）只计已有 10,240 个 token 后生成 128 个 token 的时间。长测预热后各计时 1 次。

`-lm none` 通过普通文件读取将模型权重加载到内存，关闭文件内存映射（`mmap`）和内存锁定（`mlock`）。将示例中的路径换成实际安装目录和 GGUF 文件路径。

```bash
export LLAMA_CPP_DIR=/path/to/spacemit-llama.cpp.riscv64.0.2.6
export SPINE_RUNTIME_DIR=/path/to/spine-runtime
export MODEL_PATH=/path/to/model.gguf
export LD_LIBRARY_PATH="$LLAMA_CPP_DIR/lib:$SPINE_RUNTIME_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export GGML_SPACEMIT_BACKEND=1
export GGML_SPACEMIT_WORKERS=8
export SPACEMIT_PERFER_CORE_ID=8,9,10,11,12,13,14,15

# 短上下文 PP128 和 TG128
"$LLAMA_CPP_DIR/bin/llama-bench" -m "$MODEL_PATH" --device SPACEMIT0 \
  -t 8 -b 2048 -ub 128 -fa on -ctk f16 -ctv f16 -lm none \
  -p 128 -n 128 -r 3 -o json

# 长上下文 PP10240
"$LLAMA_CPP_DIR/bin/llama-bench" -m "$MODEL_PATH" --device SPACEMIT0 \
  -t 8 -b 2048 -ub 2048 -fa on -ctk f16 -ctv f16 -lm none \
  -p 10240 -n 0 -r 1 -o json

# 长上下文 TG128（已有 10,240 个 token）
"$LLAMA_CPP_DIR/bin/llama-bench" -m "$MODEL_PATH" --device SPACEMIT0 \
  -t 8 -b 2048 -ub 2048 -fa on -ctk f16 -ctv f16 -lm none \
  -p 0 -n 128 -d 10240 -r 1 -o json
```

#### Qwen

| 模型名 | 量化类型 | PP128 (token/s) | TG128 (token/s) | PP10240 (token/s) | TG128（10K 上下文，token/s） |
| --- | --- | ---: | ---: | ---: | ---: |
| [Qwen3-0.6B](https://www.modelscope.cn/models/unsloth/Qwen3-0.6B-GGUF/file/view/master/Qwen3-0.6B-Q4_0.gguf?status=2) | Q4_0 | 1138.51 | 49.00 | ----- | ----- |
| [Qwen3-1.7B](https://www.modelscope.cn/models/unsloth/Qwen3-1.7B-GGUF/file/view/master/Qwen3-1.7B-Q4_0.gguf?status=2) | Q4_0 | 516.95 | 20.41 | ----- | ----- |
| [Qwen3-30B-A3B-Instruct-2507](https://www.modelscope.cn/models/unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF/file/view/master/Qwen3-30B-A3B-Instruct-2507-Q4_0.gguf?status=2) | Q4_0 | 114.35 | 11.53 | 41.66 | 4.89 |
| [Qwen3.5-0.8B](https://www.modelscope.cn/models/unsloth/Qwen3.5-0.8B-GGUF/file/view/master/Qwen3.5-0.8B-Q4_0.gguf?status=2) | Q4_0 | 563.09 | 34.07 | ----- | ----- |
| [Qwen3.5-2B](https://www.modelscope.cn/models/unsloth/Qwen3.5-2B-GGUF/file/view/master/Qwen3.5-2B-Q4_0.gguf?status=2) | Q4_0 | 349.17 | 18.02 | 356.28 | 15.56 |
| [Qwen3.5-35B-A3B](https://huggingface.co/unsloth/Qwen3.5-35B-A3B-GGUF/blob/main/Qwen3.5-35B-A3B-UD-Q4_K_XL.gguf) | UD-Q4_K_XL | 63.08 | 8.21 | 68.44 | 7.29 |
| [Qwen3.6-35B-A3B](https://modelscope.cn/models/bartowski/Qwen_Qwen3.6-35B-A3B-GGUF/resolve/master/Qwen_Qwen3.6-35B-A3B-Q4_0.gguf?view=false) | Q4_0 | 96.93 | 10.35 | 116.24 | 8.84 |

#### HunYuan

| 模型名 | 量化类型 | PP128 (token/s) | TG128 (token/s) |
| --- | --- | ---: | ---: |
| [HY-MT1.5-1.8B-XH](https://modelscope.cn/models/shoujiekeji/HY-MT1.5-1.8B-GGUF/resolve/d642e5aee877db6215d9e931791f5dc6cc8a5305/HY-MT1.5-1.8B-XH-Q4_K_M.gguf) | Q4_K_M | 369.76 | 18.43 |

#### Llama

| 模型名 | 量化类型 | PP128 (token/s) | TG128 (token/s) |
| --- | --- | ---: | ---: |
| [Llama 2 7B](https://www.modelscope.cn/models/TheBloke/Llama-2-7B-GGUF/resolve/master/llama-2-7b.Q4_0.gguf) | Q4_0 | 154.16 | 5.92 |

#### Gemma

| 模型名 | 量化类型 | PP128 (token/s) | TG128 (token/s) | PP10240 (token/s) | TG128（10K 上下文，token/s） |
| --- | --- | ---: | ---: | ---: | ---: |
| [Gemma-4-E2B-it](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/90f9618340396838ee7ff5b0ba2da27da62953d3/gemma-4-E2B-it-Q4_0.gguf) | Q4_0 | 242.47 | 15.48 | 247.24 | 13.56 |

#### MiniCPM

| 模型名 | 量化类型 | PP128 (token/s) | TG128 (token/s) | PP10240 (token/s) | TG128（10K 上下文，token/s） |
| --- | --- | ---: | ---: | ---: | ---: |
| [MiniCPM5-2B](https://huggingface.co/bartowski/MiniCPM5-2B-GGUF/resolve/31fee0334c4ed9f1e079afe586ba30cb83e0f883/MiniCPM5-2B-Q4_0.gguf) | Q4_0 | 357.78 | 15.65 | ----- | ----- |
| [MiniCPM5-15B-A2.5B](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-15B-A2.5B-GGUF/resolve/master/MiniCPM5-15B-A2.5B-Q4_K_M.gguf) | Q4_K_M | 117.38 | 13.28 | 56.05 | 4.94 |

### K1

> - llama.cpp版本：[0.2.6](https://github.com/spacemit-com/llama.cpp/releases/download/v0.2.6/spacemit-llama.cpp.riscv64.0.2.6.tar.gz) · [SpineRuntime](https://github.com/spacemit-com/spine-runtime)
> - OS：bianbu-2.2
> - date：2026-12-07

#### 测试方式

PP128 和 TG128 预热后各计时 3 次，表中取均值。将示例中的路径换成实际安装目录和 GGUF 文件路径。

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

| 模型名 | 量化类型 | PP128 (token/s) | TG128 (token/s) |
| --- | --- | ---: | ---: |
| [Qwen3-0.6B](https://www.modelscope.cn/models/unsloth/Qwen3-0.6B-GGUF/file/view/master/Qwen3-0.6B-Q4_0.gguf?status=2) | Q4_0 | 58.27 | 11.28 |
| [Qwen3-1.7B](https://www.modelscope.cn/models/unsloth/Qwen3-1.7B-GGUF/file/view/master/Qwen3-1.7B-Q4_0.gguf?status=2) | Q4_0 | 17.41 | 5.12 |
| [Qwen3.5-0.8B](https://www.modelscope.cn/models/unsloth/Qwen3.5-0.8B-GGUF/file/view/master/Qwen3.5-0.8B-Q4_0.gguf?status=2) | Q4_0 | 23.42 | 6.80 |
| [Qwen3.5-2B](https://www.modelscope.cn/models/unsloth/Qwen3.5-2B-GGUF/file/view/master/Qwen3.5-2B-Q4_0.gguf?status=2) | Q4_0 | 9.87 | 3.12 |
| [HY-MT1.5-1.8B-XH](https://modelscope.cn/models/shoujiekeji/HY-MT1.5-1.8B-GGUF/resolve/d642e5aee877db6215d9e931791f5dc6cc8a5305/HY-MT1.5-1.8B-XH-Q4_K_M.gguf) | Q4_K_M | 13.44 | 3.98 |
| [MiniCPM5-2B](https://huggingface.co/bartowski/MiniCPM5-2B-GGUF/resolve/31fee0334c4ed9f1e079afe586ba30cb83e0f883/MiniCPM5-2B-Q4_0.gguf) | Q4_0 | 10.95 | 3.83 |

## 多模态大模型

- K3
> - llama.cpp版本：[0.2.6](https://github.com/spacemit-com/llama.cpp/releases/download/v0.2.6/spacemit-llama.cpp.riscv64.0.2.6.tar.gz) · [SpineRuntime](https://github.com/spacemit-com/spine-runtime)
> - 推理引擎版本：[SpacemiT EP 2.1.0-a4](https://github.com/spacemit-com/spacemit-ep/releases/download/2.1.0-a4/spacemit-ort.riscv64.2.1.0-a4.tar.gz)（ONNX Runtime 1.31.1）
> - OS：bianbu-4.0.1
> - date：2026-12-23

- K1
> - llama.cpp版本：[0.2.6](https://github.com/spacemit-com/llama.cpp/releases/download/v0.2.6/spacemit-llama.cpp.riscv64.0.2.6.tar.gz) · [SpineRuntime](https://github.com/spacemit-com/spine-runtime)
> - 推理引擎版本：[SpacemiT EP 2.1.0-a4](https://github.com/spacemit-com/spacemit-ep/releases/download/2.1.0-a4/spacemit-ort.riscv64.2.1.0-a4.tar.gz)（ONNX Runtime 1.31.1）
> - OS：bianbu-2.2
> - date：2026-12-23

### 测试方式

以 K3 为例，设置实际安装目录、模型目录和 GGUF 文件路径。K1 将 `LLM_THREADS` 改为 4，核心列表改为 `0,1,2,3`。

```bash
export LLAMA_CPP_DIR=/path/to/spacemit-llama.cpp.riscv64.0.2.6
export ORT_DIR=/path/to/spacemit-ort.riscv64.2.1.0-a4
export SPINE_RUNTIME_DIR=/path/to/spine-runtime
export LD_LIBRARY_PATH="$LLAMA_CPP_DIR/lib:$ORT_DIR/lib:$SPINE_RUNTIME_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

export GGML_SPACEMIT_BACKEND=1
export SPACEMIT_PERFER_CORE_ID=8,9,10,11,12,13,14,15
MODEL_DIR=/path/to/model
MODEL_GGUF="$MODEL_DIR/model.gguf"
LLM_THREADS=8
export GGML_SPACEMIT_WORKERS="$LLM_THREADS"

# 仅测试 Qwen3-VL-30B-A3B 时启用下一行
# export SPACEMIT_EP_DENSE_ACCURACY_LEVEL=1

"$LLAMA_CPP_DIR/bin/llama-server" -m "$MODEL_GGUF" \
  --media-backend smt --smt-config-dir "$MODEL_DIR" --device SPACEMIT0 -ngl 99 \
  -t "$LLM_THREADS" -tb "$LLM_THREADS" -np 1 -c 4096 -b 2048 -ub 512 \
  -ctk f16 -ctv f16 -fa on -lm none --reasoning off --jinja \
  --warmup --cache-ram 0 --no-cache-prompt --host 127.0.0.1 --port 8080
```

### VLM

表中耗时从预处理后的张量进入视觉编码器开始，到返回图像嵌入为止。视觉编码使用 SpacemiT EP，每项预热后取 3 次均值。Qwen3-VL-30B-A3B 单独加载视觉编码器测试。

- K3（LLM 8 核）

| 模型名 | 图像规格 | VisionEncoder 4 Core (ms) | VisionEncoder 8 Core (ms) |
| --- | --- | ---: | ---: |
| [fastvlm-0.5B](https://archive.spacemit.com/spacemit-ai/model_zoo/vlm/fastvlm-mm-0.5b-q4_1.tar.gz) | 512 × 512 | 229.73 | 133.41 |
| [Qwen3-VL-30B-A3B](https://archive.spacemit.com/spacemit-ai/model_zoo/vlm/qwen30ba3b-mm-q4_1.tar.gz) | 768 × 768 | 3515.18 | 2287.28 |
| [Qwen3.5-0.8B](https://archive.spacemit.com/spacemit-ai/model_zoo/vlm/Qwen3.5-0.8B.tar.gz) | 384 × 384 | 157.11 | 113.36 |
| [Qwen3.5-2B](https://archive.spacemit.com/spacemit-ai/model_zoo/vlm/Qwen3.5-2B.tar.gz) | 384 × 384 | 468.28 | 304.95 |
| [Qwen3.5-4B](https://archive.spacemit.com/spacemit-ai/model_zoo/vlm/Qwen3.5-4B.tar.gz) | 384 × 384 | 486.74 | 315.16 |

- K1（LLM 4 核）

| 模型名 | 图像规格 | VisionEncoder 4 Core (ms) |
| --- | --- | ---: |
| [fastvlm-0.5B](https://archive.spacemit.com/spacemit-ai/model_zoo/vlm/fastvlm-mm-0.5b-q4_1.tar.gz) | 512 × 512 | 2480.73 |
| [Qwen3.5-0.8B](https://archive.spacemit.com/spacemit-ai/model_zoo/vlm/Qwen3.5-0.8B.tar.gz) | 384 × 384 | 2073.69 |
| [Qwen3.5-2B](https://archive.spacemit.com/spacemit-ai/model_zoo/vlm/Qwen3.5-2B.tar.gz) | 384 × 384 | 7004.02 |

### ASR

Qwen3-ASR 和 Fun-ASR Nano 的音频编码使用 SpacemiT EP。

- K3

| 模型名 | 量化方式 | 线程配置 | RTF |
| --- | --- | --- | ---: |
| [Qwen3-ASR 0.6B](https://archive.spacemit.com/spacemit-ai/model_zoo/asr/qwen3-asr-0.6B-dynq-q40.tar.gz) | Q4_0 + INT8 动态量化 ONNX | LLM 8 / AudioEncoder 4 | 0.145 |
| [Qwen3-ASR 1.7B](https://archive.spacemit.com/spacemit-ai/model_zoo/asr/qwen3-asr-1.7B-dynq-q40.tar.gz) | Q4_0 + INT8 动态量化 ONNX | LLM 8 / AudioEncoder 4 | 0.311 |
| [Fun-ASR Nano](https://archive.spacemit.com/spacemit-ai/model_zoo/asr/fun-asr-nano-2512-qq-q4km.tar.gz) | Q4_K_M + INT8 动态量化 ONNX | LLM 4 / AudioEncoder 4 | 0.169 |
| [Gemma4 ASR E2B](https://archive.spacemit.com/spacemit-ai/model_zoo/asr/gemma4-asr-E2B-q40.tar.gz) | Q4_0 + INT8 动态量化 ONNX | LLM 8 / AudioEncoder 8 | 0.359（转写）/ 0.303（翻译） |

- K1

| 模型名 | 量化方式 | 线程配置 | RTF |
| --- | --- | --- | ---: |
| [Qwen3-ASR 0.6B](https://archive.spacemit.com/spacemit-ai/model_zoo/asr/qwen3-asr-0.6B-dynq-q40.tar.gz) | Q4_0 + INT8 动态量化 ONNX | LLM 4 / AudioEncoder 4 | 0.912 |
| [Qwen3-ASR 1.7B](https://archive.spacemit.com/spacemit-ai/model_zoo/asr/qwen3-asr-1.7B-dynq-q40.tar.gz) | Q4_0 + INT8 动态量化 ONNX | LLM 4 / AudioEncoder 4 | 1.992 |
| [Fun-ASR Nano](https://archive.spacemit.com/spacemit-ai/model_zoo/asr/fun-asr-nano-2512-qq-q4km.tar.gz) | Q4_K_M + INT8 动态量化 ONNX | LLM 4 / AudioEncoder 4 | 0.995 |

- Qwen3-ASR 转写使用两段中文音频，分别为 1.620 秒和 14.158 秒。
- Fun-ASR Nano 转写使用中文（14.158 秒）、英语（7.176 秒）和日语（7.224 秒）音频。
- Gemma4 ASR 转写使用 14.158 秒的中文音频。翻译使用日语（7.224 秒）、韩语（4.644 秒）和粤语（5.184 秒）音频。
