sidebar_position: 8

# 快速入门指南

> 本指南以 **YOLOv8n** 为例，演示从模型导出、量化、Default Eager 性能测试、C++/Python 应用集成，到 EPC AOT 独立部署的完整流程。

---

## 1. 模型转换与量化

### 导出 ONNX 模型

从 `ultralytics` 导出静态输入尺寸（`640×640`）的 YOLOv8n ONNX 模型（已有 ONNX 模型可跳过）：

```python
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
model.export(format="onnx", imgsz=(640, 640), opset=17)
```

### 模型量化 / 转换精度

参考 [XSlim 量化工具说明](./xslim.md) 安装 `xslim` 并准备校准配置，按需求生成对应精度模型：

```bash
# 静态 INT8 量化（推荐用于视觉检测模型）
python3 -m xslim -c ./yolov8n.json -i yolov8n.onnx -o yolov8n.q.onnx

# FP16 模型
python3 -m xslim -i yolov8n.onnx -o yolov8n.fp16.onnx --fp16

# 动态量化（适用于 Transformer / 语音等动态模型）
python3 -m xslim -i yolov8n.onnx -o yolov8n.dynq.onnx --dynq
```

---

## 2. 准备运行环境

1. **安装 SpeRT 运行时**：在主机和目标设备（K1 / K3）上安装对应平台的 [spine-runtime 0.7.6](https://github.com/spacemit-com/spine-runtime/releases/tag/0.7.6)，确保动态加载器能找到 `libspert.so.1`。
2. **下载并解压 SpacemiT-EP 发布包**：从 [spacemit-ep Releases](https://github.com/spacemit-com/spacemit-ep/releases/tag/2.1.0-a4) 获取目标平台发布包（Linux RISC-V 设备使用 `spacemit-ort.riscv64.2.1.0-a4.tar.gz`，OpenHarmony 设备使用 `spacemit-ort.riscv64.ohos.2.1.0-a4.tar.gz`）。

```bash
tar -xzf spacemit-ort.riscv64.2.1.0-a4.tar.gz
cd spacemit-ort.riscv64.2.1.0-a4

# 配置动态库与 EP 插件路径（若 SpeRT 未装入系统路径，额外设置 SPERT_LIB_DIR）
export LD_LIBRARY_PATH="$PWD/lib${SPERT_LIB_DIR:+:$SPERT_LIB_DIR}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export SPACEMIT_EP_LIB="$PWD/lib/libonnxruntime_ep_spacemit.so"
```

---

## 3. 模型性能测试（Default Eager）

### 使用 `onnxruntime_perf_test` 测试性能

先检查插件加载与设备注册是否正常：

```bash
./bin/onnxruntime_perf_test \
    --plugin_ep_libs "spacemit_ep|$SPACEMIT_EP_LIB" \
    --list_ep_devices
```

确认输出包含 `SpacemiTExecutionProvider` 后，执行单帧性能测试（以 4 线程为例）：

```bash
./bin/onnxruntime_perf_test \
    --plugin_ep_libs "spacemit_ep|$SPACEMIT_EP_LIB" \
    --plugin_eps SpacemiTExecutionProvider \
    --plugin_ep_options "SPACEMIT_EP_IMPL_BACKEND|default SPACEMIT_EP_INTRA_THREAD_NUM|4 SPACEMIT_EP_INTER_THREAD_NUM|1" \
    -C "session.qdqisint8allowed|1 session.inter_op.allow_spinning|0 session.intra_op.allow_spinning|0 optimization.disable_specified_optimizers|WeightBiasQuantization" \
    -x 1 -y 1 -m times -r 50 -I yolov8n.q.onnx
```

也可以使用包内自带的 `onnxruntime_ep_demo` 快速试跑：

```bash
./bin/onnxruntime_ep_demo --model yolov8n.q.onnx \
    --options 'SPACEMIT_EP_IMPL_BACKEND|default SPACEMIT_EP_INTRA_THREAD_NUM|4' \
    -x 1 --runs 50
```

**YOLOv8n（`640×640`）实测 P50 延迟参考**（详见 [ModelZoo](./modelzoo.md)）：

| 精度 | K1 Default 4 Core | K3 Default 4 Core | K3 Default 8 Core | K3 EPC AOT 4 Core | K3 EPC AOT 8 Core |
| --- | ---: | ---: | ---: | ---: | ---: |
| INT8 | 62.28 ms | 13.04 ms | 8.11 ms | 12.05 ms | 7.42 ms |
| FP16 | 221.82 ms | 21.33 ms | 12.77 ms | 18.97 ms | 11.13 ms |

---

## 4. 推理应用集成（Default Eager）

### C++ 接入

例如将标准 ONNX Runtime C++ 推理代码（如 [YOLOv8 ONNXRuntime C++ 示例](https://github.com/ultralytics/ultralytics/blob/main/examples/YOLOv8-ONNXRuntime-CPP/inference.cpp)）中的 Session 创建逻辑：

```cpp
Ort::Session session(env, model_path, session_options);
```

修改为使用 `include/spacemit_ep/onnxruntime_ep_spacemit_env.h` 注册并挂载 `SpacemiTExecutionProvider`：

```cpp
#include <onnxruntime_cxx_api.h>
#include "onnxruntime_ep_spacemit_env.h"

Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "yolov8");
spacemit::RegisterSpacemiTEpLibrary(env);  // 每个 Ort::Env 注册一次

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

### Python 接入

通过 SpacemiT PyPI 安装匹配版本的 `onnxruntime` 与 `onnxruntime-ep-spacemit`（详见 [Python pip 安装](./onnxruntime.md#python-pip-安装linux-riscv64)）：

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

## 5. 进阶：EPC AOT 离线编译与独立部署

对于输入输出静态的 YOLOv8n 模型，可以在 x86_64 主机上离线编译为 EPC bundle，部署到 K3 后**无需安装 ONNX Runtime**，同时获得更低的推理延迟和更小的内存占用：

**步骤 1：在 x86_64 主机编译（目标 K3 Linux，4 核）：**

```bash
export HOST_PACKAGE="/path/to/spacemit-ort.x86_64.2.1.0-a4"
"$HOST_PACKAGE/tools/epc_aot/epc_cli" \
    --model yolov8n.q.onnx --output yolov8n-k3-t4 \
    --target spacemit-k3 --threads 4 \
    --options "SPACEMIT_EPC_DEVICE_CXX|$RISCV_ROOT_PATH/bin/riscv64-unknown-linux-gnu-g++ SPACEMIT_EPC_DEVICE_CCPKG_DIR|$HOST_PACKAGE/ccpkg"
```

**步骤 2：在 K3 上使用 Python 独立推理（仅需 `spacemit-epc` 与 SpeRT）：**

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

也可以直接运行发布包内的端到端图像检测脚本 `samples/epc_yolo_test.py`（输入图片并输出带检测框的结果图），或使用 C++ 独立运行示例 `samples/epc_model_runner.cc`。更多细节见 [SpacemiT-ONNXRuntime 文档](./onnxruntime.md)。
