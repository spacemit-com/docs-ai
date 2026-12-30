sidebar_position: 8

# Quick Start Guide

> This guide uses **YOLOv8n** to demonstrate model export, quantization, Default Eager benchmarking, C++ and Python integration, and standalone EPC AOT deployment.

---

## 1. Model Export and Quantization

### Export the ONNX Model

Export a YOLOv8n ONNX model with a fixed `640×640` input using `ultralytics`. Skip this step if you already have the ONNX model:

```python
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
model.export(format="onnx", imgsz=(640, 640), opset=17)
```

### Quantize or Convert Model Precision

Follow the [XSlim guide](./xslim.md) to install `xslim` and prepare the calibration configuration. Then generate the model at the desired precision:

```bash
# Static INT8 quantization (recommended for visual detection models)
python3 -m xslim -c ./yolov8n.json -i yolov8n.onnx -o yolov8n.q.onnx

# FP16 model
python3 -m xslim -i yolov8n.onnx -o yolov8n.fp16.onnx --fp16

# Dynamic quantization (for models such as Transformers and speech models)
python3 -m xslim -i yolov8n.onnx -o yolov8n.dynq.onnx --dynq
```

---

## 2. Set Up the Runtime Environment

1. **Install the SpeRT runtime:** Install [spine-runtime 0.7.6](https://github.com/spacemit-com/spine-runtime/releases/tag/0.7.6) for the host and target device (K1 or K3). Make sure the dynamic loader can find `libspert.so.1`.
2. **Download and extract the SpacemiT-EP release package:** Get the target package from [spacemit-ep Releases](https://github.com/spacemit-com/spacemit-ep/releases/tag/2.1.0-a4). Use `spacemit-ort.riscv64.2.1.0-a4.tar.gz` for RISC-V Linux or `spacemit-ort.riscv64.ohos.2.1.0-a4.tar.gz` for OpenHarmony.

```bash
tar -xzf spacemit-ort.riscv64.2.1.0-a4.tar.gz
cd spacemit-ort.riscv64.2.1.0-a4

# Set the library and EP plugin paths (set SPERT_LIB_DIR if SpeRT is not on the system search path)
export LD_LIBRARY_PATH="$PWD/lib${SPERT_LIB_DIR:+:$SPERT_LIB_DIR}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export SPACEMIT_EP_LIB="$PWD/lib/libonnxruntime_ep_spacemit.so"
```

---

## 3. Model Benchmarking (Default Eager)

### Benchmark with `onnxruntime_perf_test`

First verify that the plugin loads and the device is registered:

```bash
./bin/onnxruntime_perf_test \
    --plugin_ep_libs "spacemit_ep|$SPACEMIT_EP_LIB" \
    --list_ep_devices
```

Once the output lists `SpacemiTExecutionProvider`, run a single-frame benchmark (four EP threads in this example):

```bash
./bin/onnxruntime_perf_test \
    --plugin_ep_libs "spacemit_ep|$SPACEMIT_EP_LIB" \
    --plugin_eps SpacemiTExecutionProvider \
    --plugin_ep_options "SPACEMIT_EP_IMPL_BACKEND|default SPACEMIT_EP_INTRA_THREAD_NUM|4 SPACEMIT_EP_INTER_THREAD_NUM|1" \
    -C "session.qdqisint8allowed|1 session.inter_op.allow_spinning|0 session.intra_op.allow_spinning|0 optimization.disable_specified_optimizers|WeightBiasQuantization" \
    -x 1 -y 1 -m times -r 50 -I yolov8n.q.onnx
```

For a quick test, use the bundled `onnxruntime_ep_demo` instead:

```bash
./bin/onnxruntime_ep_demo --model yolov8n.q.onnx \
    --options 'SPACEMIT_EP_IMPL_BACKEND|default SPACEMIT_EP_INTRA_THREAD_NUM|4' \
    -x 1 --runs 50
```

**YOLOv8n (`640×640`) measured P50 latency** (see [ModelZoo](./modelzoo.md)):

| Precision | K1 Default 4 Core | K3 Default 4 Core | K3 Default 8 Core | K3 EPC AOT 4 Core | K3 EPC AOT 8 Core |
| --- | ---: | ---: | ---: | ---: | ---: |
| INT8 | 62.28 ms | 13.04 ms | 8.11 ms | 12.05 ms | 7.42 ms |
| FP16 | 221.82 ms | 21.33 ms | 12.77 ms | 18.97 ms | 11.13 ms |

---

## 4. Inference Application Integration (Default Eager)

### C++ Integration

Replace standard ONNX Runtime session creation, as in the [YOLOv8 ONNX Runtime C++ example](https://github.com/ultralytics/ultralytics/blob/main/examples/YOLOv8-ONNXRuntime-CPP/inference.cpp):

```cpp
Ort::Session session(env, model_path, session_options);
```

Register and attach `SpacemiTExecutionProvider` using `include/spacemit_ep/onnxruntime_ep_spacemit_env.h`:

```cpp
#include <onnxruntime_cxx_api.h>
#include "onnxruntime_ep_spacemit_env.h"

Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "yolov8");
spacemit::RegisterSpacemiTEpLibrary(env);  // Register once per Ort::Env

Ort::SessionOptions session_options;
std::unordered_map<std::string, std::string> provider_options{
    {"SPACEMIT_EP_IMPL_BACKEND", "default"},
    {"SPACEMIT_EP_INTRA_THREAD_NUM", "4"},
};

spacemit::AppendSpacemiTEpToSessionOptions(env, session_options, provider_options)
    .SetIntraOpNumThreads(1)
    .SetInterOpNumThreads(1);

Ort::Session session(env, model_path, session_options);
```

### Python Integration

Install matching versions of `onnxruntime` and `onnxruntime-ep-spacemit` from SpacemiT PyPI (see [Python pip installation](./onnxruntime.md#python-pip-installation-linux-riscv64)):

```python
import numpy as np
import onnxruntime as ort
import onnxruntime_ep_spacemit

ort.register_execution_provider_library("spacemit_ep", onnxruntime_ep_spacemit.get_library_path())
device = next(d for d in ort.get_ep_devices() if d.ep_name == onnxruntime_ep_spacemit.get_ep_name())

options = ort.SessionOptions()
options.intra_op_num_threads = 1
options.inter_op_num_threads = 1
options.add_session_config_entry("session.qdqisint8allowed", "1")
options.add_session_config_entry("optimization.disable_specified_optimizers", "WeightBiasQuantization")
options.add_session_config_entry("session.inter_op.allow_spinning", "0")
options.add_session_config_entry("session.intra_op.allow_spinning", "0")
options.add_provider_for_devices(
    [device],
    {"SPACEMIT_EP_IMPL_BACKEND": "default", "SPACEMIT_EP_INTRA_THREAD_NUM": "4"},
)

session = ort.InferenceSession("yolov8n.q.onnx", sess_options=options)
input_data = np.zeros((1, 3, 640, 640), dtype=np.float32)
outputs = session.run(None, {session.get_inputs()[0].name: input_data})
```

---

## 5. Advanced: EPC AOT Compilation and Standalone Deployment

For a YOLOv8n model with fixed input and output shapes, compile an EPC bundle offline on an x86_64 host. On K3, it runs **without ONNX Runtime**, with lower inference latency and memory use:

**Step 1: Compile on the x86_64 host (target: K3 Linux, four cores):**

```bash
export HOST_PACKAGE="/path/to/spacemit-ort.x86_64.2.1.0-a4"
"$HOST_PACKAGE/tools/epc_aot/epc_cli" \
    --model yolov8n.q.onnx --output yolov8n-k3-t4 \
    --target spacemit-k3 --threads 4 \
    --options "SPACEMIT_EPC_DEVICE_CXX|$RISCV_ROOT_PATH/bin/riscv64-unknown-linux-gnu-g++ SPACEMIT_EPC_DEVICE_CCPKG_DIR|$HOST_PACKAGE/ccpkg"
```

**Step 2: Run standalone Python inference on K3 (requires only `spacemit-epc` and SpeRT):**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -i https://git.spacemit.com/api/v4/projects/33/packages/pypi/simple/ "spacemit-epc==2.1.0a4"
```

```python
import numpy as np
import spacemit_epc

with spacemit_epc.InferenceSession("yolov8n-k3-t4") as session:
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: np.zeros((1, 3, 640, 640), dtype=np.float32)})
```

Alternatively, run the bundled end-to-end detection script `samples/epc_yolo_test.py`, which takes an image and writes an output image with bounding boxes, or use the standalone C++ example `samples/epc_model_runner.cc`. See the [SpacemiT-ONNXRuntime guide](./onnxruntime.md) for details.
