sidebar_position: 1

# SpacemiT-ONNXRuntime（SpacemiT-EP）

> **SpacemiT-ExecutionProvider（SpacemiT-EP）** 面向 SpacemiT K1、K3 RISC-V AI 芯片提供模型推理加速，支持 Linux 与 OpenHarmony 系统。当前通过 [ONNX Runtime](https://github.com/microsoft/onnxruntime)（`>= 1.31.1`）标准插件 EP 接口（`SpacemiTExecutionProvider`）直接加速 ONNX 模型，同时支持将静态模型离线编译为 **EPC bundle** 并在设备端零 ONNX Runtime 依赖独立部署。开源仓库位于 [spacemit-com/spacemit-ep](https://github.com/spacemit-com/spacemit-ep)。

## 架构与部署方式

![SpacemiT-EP 架构](../images/spacemit-ep-architecture.svg)

前端适配层将模型图导入共享图表示（SpineGraph / PIR），执行后端与底层运行时独立于前端框架接口，支持两条部署路径：

| 部署模式 | 部署产物 | 设备端运行方式 | 适用场景 |
| --- | --- | --- | --- |
| **Default Eager** | ONNX 模型 | 通过 ONNX Runtime 标准插件接口加载 `SpacemiTExecutionProvider`，由 Default 后端执行已接管的子图，未接管节点可由 ORT 自动回退至 CPU。 | 支持静态模型与符合算子约束的动态形状模型，开发调试与存量 ORT 应用零改造迁移。 |
| **EPC AOT** | 为目标设备编译的 EPC bundle（`model.json`、`model.so`、`weights.safetensors`） | 使用独立 EPC 运行时（`libspacemit_epc_runtime.so`）与 `libspacemit_core.so`，通过 C/C++ 或 Python 接入，设备端**无需安装 ONNX Runtime**。 | 静态 I/O 模型生产部署，通过 TileCompiler 图融合与离线权重预打包获得更低时延与更低内存占用。 |

**精度与模型支持概览：**

- **精度**：支持 FP32、FP16、符合算子约束的静态 INT8 QDQ 及动态量化（`DynamicQuantizeLinear` / `DynamicQuantizeMatMul` / `DynamicQuantizeLSTM`）。详见 [EP 算子支持表](./onnxruntime_ep_ops.md)。
- **形状**：Default Eager 支持静态模型及符合算子条件的动态形状；EPC AOT 要求输入输出形状在编译期确定且整图可由 TileCompiler 编译。

## 平台支持情况

| 平台 & 系统 | 支持状态 | 说明 |
| --- | --- | --- |
| K1 Buildroot | ✅ 支持 | 使用 `riscv64` Linux 发布包（需 glibc 2.38+、GLIBCXX_3.4.30+） |
| K1 Bianbu LXQT/GNOME | ✅ 支持 | 使用 `riscv64` Linux 发布包或 SpacemiT PyPI wheel |
| K1 OpenHarmony | ✅ 支持 | 使用 `riscv64.ohos` 发布包（musl） |
| K3 Buildroot | ✅ 支持 | 使用 `riscv64` Linux 发布包（需 glibc 2.38+、GLIBCXX_3.4.30+） |
| K3 Bianbu LXQT/GNOME | ✅ 支持 | 使用 `riscv64` Linux 发布包或 SpacemiT PyPI wheel |
| K3 OpenHarmony | ✅ 支持 | 使用 `riscv64.ohos` 发布包（musl） |
| x86_64 Linux 主机 | ✅ 支持 | 使用 `x86_64` 发布包进行 EPC 离线交叉编译、精度对齐与调试 |

---

- [SpacemiT-ONNXRuntime（SpacemiT-EP）](#spacemit-onnxruntimespacemit-ep)
  - [架构与部署方式](#架构与部署方式)
  - [平台支持情况](#平台支持情况)
  - [安装与资源获取](#安装与资源获取)
    - [前置依赖：SpeRT 运行时](#前置依赖spert-运行时)
    - [发布包下载与目录结构](#发布包下载与目录结构)
    - [Python pip 安装（Linux riscv64）](#python-pip-安装linux-riscv64)
  - [Default Eager 接入指南](#default-eager-接入指南)
    - [快速命令行验证](#快速命令行验证)
    - [C++ 接入](#c-接入)
    - [Python 接入](#python-接入)
    - [CMake 与 pkg-config 集成](#cmake-与-pkg-config-集成)
  - [EPC AOT 离线编译与独立部署](#epc-aot-离线编译与独立部署)
    - [在 x86\_64 主机交叉编译 EPC bundle](#在-x86_64-主机交叉编译-epc-bundle)
    - [C++ 独立部署](#c-独立部署)
    - [Python 独立推理](#python-独立推理)
  - [配置参数参考](#配置参数参考)
    - [执行后端选择](#执行后端选择)
    - [常用 Provider Options](#常用-provider-options)
    - [TileCompiler 工具链与 EPC 配置](#tilecompiler-工具链与-epc-配置)
    - [调试、Profile 与运行期环境变量](#调试profile-与运行期环境变量)
  - [测试与验证工具](#测试与验证工具)
    - [onnxruntime\_perf\_test](#onnxruntime_perf_test)
    - [onnx\_test\_runner](#onnx_test_runner)
  - [从 2.0.x 升级与旧配置迁移](#从-20x-升级与旧配置迁移)
  - [延伸文档](#延伸文档)

---

## 安装与资源获取

### 前置依赖：SpeRT 运行时

从 2.1.0 起，SDK、ccpkg 和 Python wheel 均**不再内置** SpeRT（`libspert.so.1`）。请先在主机和目标设备上安装匹配平台与操作系统的 [spine-runtime 0.7.6](https://github.com/spacemit-com/spine-runtime/releases/tag/0.7.6)，确保动态加载器能找到 `libspert.so.1`。执行 EPC 离线编译时，主机编译器和目标交叉编译器还需能够找到对应平台的 `spert.hpp` 与 `-lspert`。

### 发布包下载与目录结构

可在 [spacemit-ep Releases](https://github.com/spacemit-com/spacemit-ep/releases) 获取最新预编译发布包（当前版本：`2.1.0-a4`，要求 ONNX Runtime `>= 1.31.1`）：

| 平台 | 发布包（带 ONNX Runtime SDK） |
| --- | --- |
| Linux x86_64（主机编译 / 调试） | [spacemit-ort.x86_64.2.1.0-a4.tar.gz](https://github.com/spacemit-com/spacemit-ep/releases/download/2.1.0-a4/spacemit-ort.x86_64.2.1.0-a4.tar.gz) |
| Linux riscv64（K1 / K3） | [spacemit-ort.riscv64.2.1.0-a4.tar.gz](https://github.com/spacemit-com/spacemit-ep/releases/download/2.1.0-a4/spacemit-ort.riscv64.2.1.0-a4.tar.gz) |
| OpenHarmony riscv64（K1 / K3） | [spacemit-ort.riscv64.ohos.2.1.0-a4.tar.gz](https://github.com/spacemit-com/spacemit-ep/releases/download/2.1.0-a4/spacemit-ort.riscv64.ohos.2.1.0-a4.tar.gz) |

> 发布包同时提供两种形态：`spacemit-ort.<platform>.<version>`（默认，叠加 ONNX Runtime SDK 与 SpacemiT-EP，同时支持 Default Eager 与 EPC AOT）和 `spacemit-ep.<platform>.<version>`（仅含 SpacemiT-EP 与独立 EPC 运行时，可配合外部 ORT `>= 1.31.1` 使用）。

解压后的核心目录结构如下：

```text
.
├── VERSION_NUMBER
├── manifest.json
├── cc_env.sh     # 导出 SPACEMIT_EPC_DEVICE_CCPKG_DIR
├── bin/          # onnxruntime_ep_demo、onnx_test_runner；带 ORT 包另含 onnxruntime_perf_test
├── include/      # include/spacemit_ep/（EP/EPC/core 公共头）；带 ORT 包另含 include/onnxruntime/
├── lib/          # 共享库（libonnxruntime_ep_spacemit.so 等）、lib/cmake/、lib/pkgconfig/
├── ccpkg/        # EPC 设备侧编译/运行 kit（include、lib/{riscv64,riscv64_ohos,x86_64}）
├── tools/        # tools/epc_aot/epc_cli、tools/onnx_test_runner/、tools/epc_imagenet_test/
├── python/       # onnxruntime_ep_spacemit 与 spacemit_epc wheel
├── samples/      # C++ / Python 示例、CMakeLists.txt 与示例说明
└── scripts/      # 示例构建脚本及目标平台 toolchain 文件
```

### Python pip 安装（Linux riscv64）

支持 CPython 3.12 / 3.13 / 3.14。请先安装对应平台的 SpeRT，再按需通过 SpacemiT PyPI 源安装（`-i` 仅为本次命令指定源）：

```bash
python3 -m venv .venv
source .venv/bin/activate
SPACEMIT_PYPI=https://git.spacemit.com/api/v4/projects/33/packages/pypi/simple/

# 方式一：ONNX Runtime + SpacemiT EP（Default Eager）
python -m pip install -i "$SPACEMIT_PYPI" \
  "onnxruntime==1.31.1+spacemit.a0" \
  "onnxruntime-ep-spacemit==2.1.0a4"

# 方式二：EPC 独立推理（无需 ONNX Runtime）
python -m pip install -i "$SPACEMIT_PYPI" "spacemit-epc==2.1.0a4"
```

也可以直接安装发布包内 `python/` 目录下的本地 wheel 文件。

---

## Default Eager 接入指南

### 快速命令行验证

在目标设备上解压对应平台的发布包，从包根目录执行：

```bash
export LD_LIBRARY_PATH="$PWD/lib${SPERT_LIB_DIR:+:$SPERT_LIB_DIR}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export SPACEMIT_EP_LIB="$PWD/lib/libonnxruntime_ep_spacemit.so"

./bin/onnxruntime_ep_demo --model "$MODEL_PATH" \
    --options 'SPACEMIT_EP_IMPL_BACKEND|default SPACEMIT_EP_INTRA_THREAD_NUM|4' \
    -x 1 --runs 50
```

- `--options` 使用空格分隔的 `KEY|VALUE` 传递 EP 选项；`-x` 设置 ORT intra-op 线程数（默认 1）；`--runs` 设置预热后的计时次数。
- `--concurrency N`（`-c N`）在同一 Session 内提交并发请求；`--input_shapes "1,3,224,224;1,3,32,32"` 按输入顺序指定动态维度；`--image` 支持单 `float32` NCHW 图像输入与归一化。
- 安装 Python 包后也可运行同参数风格的 `python3 samples/onnxruntime_ep_demo.py`。

### C++ 接入

公共辅助头文件位于 `include/spacemit_ep/onnxruntime_ep_spacemit_env.h`：

```cpp
#include <onnxruntime_cxx_api.h>
#include "onnxruntime_ep_spacemit_env.h"

Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "demo");
spacemit::RegisterSpacemiTEpLibrary(env);  // 每个 Ort::Env 注册一次

Ort::SessionOptions options;
std::unordered_map<std::string, std::string> provider_options{
    {"SPACEMIT_EP_IMPL_BACKEND", "default"},
    {"SPACEMIT_EP_INTRA_THREAD_NUM", "4"},
};

spacemit::AppendSpacemiTEpToSessionOptions(env, options, provider_options)
    .SetIntraOpNumThreads(1)
    .SetInterOpNumThreads(1);

Ort::Session session(env, "model.onnx", options);
// 后续推理接口与社区版 ONNX Runtime 一致
```

- `RegisterSpacemiTEpLibrary` 默认读取环境变量 `SPACEMIT_EP_LIB`（缺省查找 `libonnxruntime_ep_spacemit.so`），也可通过第二个参数显式传入共享库路径。
- `AppendSpacemiTEpToSessionOptions` 仅调用公开 ORT Plugin EP API，并在调用方未显式设置时自动补齐 4 项推荐的 Session 配置：
  - `session.qdqisint8allowed=1`
  - `optimization.disable_specified_optimizers=WeightBiasQuantization`（保留源模型浮点偏置，避免 ORT 预量化引入精度损失或越界）
  - `session.inter_op.allow_spinning=0`
  - `session.intra_op.allow_spinning=0`
- EP 配置只传入 `provider_options`，不要将 ORT Session 配置混入其中。头文件同时提供 `SpaceMITPROVIDER_VERSION` 与 `SpaceMITPROVIDER_BUILD_DATE` 宏。

### Python 接入

Python 发行包名为 `onnxruntime-ep-spacemit`，导入名为 `onnxruntime_ep_spacemit`：

```python
import numpy as np
import onnxruntime as ort
import onnxruntime_ep_spacemit

# 1. 显式注册 SpacemiT EP 插件库
ort.register_execution_provider_library("spacemit_ep", onnxruntime_ep_spacemit.get_library_path())
device = next(d for d in ort.get_ep_devices() if d.ep_name == onnxruntime_ep_spacemit.get_ep_name())

# 2. 配置 ORT SessionOptions 与 EP Provider Options
options = ort.SessionOptions()
options.intra_op_num_threads = 1
options.inter_op_num_threads = 1
options.add_session_config_entry("session.qdqisint8allowed", "1")
options.add_session_config_entry("optimization.disable_specified_optimizers", "WeightBiasQuantization")
options.add_session_config_entry("session.inter_op.allow_spinning", "0")
options.add_session_config_entry("session.intra_op.allow_spinning", "0")
options.add_provider_for_devices(
    [device],
    {
        "SPACEMIT_EP_IMPL_BACKEND": "default",
        "SPACEMIT_EP_INTRA_THREAD_NUM": "4",
    },
)

# 3. 创建会话并推理（不要再用 providers= 覆盖已添加的设备）
session = ort.InferenceSession("model.onnx", sess_options=options)
input_data = np.ones((1, 3, 224, 224), dtype=np.float32)
outputs = session.run(None, {session.get_inputs()[0].name: input_data})
```

> 导入 `onnxruntime_ep_spacemit` 仅提供库路径与 EP 名称查询，不会隐式修改 ONNX Runtime 全局状态；调用 `add_provider_for_devices` 后不要再向 `InferenceSession` 传入 `providers=` 参数。

### CMake 与 pkg-config 集成

发布包在 `lib/cmake/spacemit_ep/` 与 `lib/pkgconfig/` 下分别提供标准 CMake Config 和可重定位 `.pc` 文件。构建前请将 SpeRT 安装前缀加入 `CMAKE_PREFIX_PATH`（或传入 `-Dspine-runtime_DIR=<prefix>/lib/cmake/spine-runtime`）：

```cmake
find_package(spacemit_ep REQUIRED CONFIG)

# 按需链接对应目标：
#   spacemit_ep::onnxruntime_ep_spacemit  （Default Eager / Plugin EP）
#   spacemit_ep::spacemit_epc_runtime     （EPC AOT 独立运行时）
#   spacemit_ep::spacemit_core            （底层 core 与 SpeRT 运行时）
target_link_libraries(my_app PRIVATE spacemit_ep::onnxruntime_ep_spacemit)
```

也可直接执行包内脚本编译自带示例：

```bash
# 宿主机交叉编译（Linux 设 RISCV_ROOT_PATH；OpenHarmony 设 RISCV_OHOS_ROOT_PATH）
export RISCV_ROOT_PATH="$TOOLCHAIN_ROOT"
bash scripts/build_samples_riscv64.sh

# x86_64 本机编译
bash scripts/build_samples_local.sh
```

---

## EPC AOT 离线编译与独立部署

EPC AOT 模式通过 TileCompiler 在主机端离线编译静态 ONNX 模型并完成权重预打包，输出包含 `model.json`、`model.so` 与 `weights.safetensors` 的独立 bundle 目录。设备端运行只需 `libspacemit_epc_runtime.so`、`libspacemit_core.so` 与外部 `libspert.so.1`，**无需安装或链接 ONNX Runtime**。

### 在 x86_64 主机交叉编译 EPC bundle

编译前请确保主机编译器和目标交叉编译器能找到各自平台的 `spert.hpp` 与 `-lspert`（主机可将 SpeRT 的 `include/`、`lib/` 加入 `CPLUS_INCLUDE_PATH` 与 `LIBRARY_PATH`；交叉编译可安装到工具链 sysroot 或通过包装脚本传入 `-I`/`-L`）。

**为 K3 Linux（glibc）编译：**

```bash
export HOST_PACKAGE="/path/to/spacemit-ort.x86_64.2.1.0-a4"
"$HOST_PACKAGE/tools/epc_aot/epc_cli" \
    --model "$MODEL_PATH" --output bundle-k3-t4 \
    --target spacemit-k3 --threads 4 \
    --options "SPACEMIT_EPC_DEVICE_CXX|$RISCV_ROOT_PATH/bin/riscv64-unknown-linux-gnu-g++ SPACEMIT_EPC_DEVICE_CCPKG_DIR|$HOST_PACKAGE/ccpkg"
```

**为 K3 OpenHarmony（`riscv64_ohos` musl）编译：**

```bash
"$HOST_PACKAGE/tools/epc_aot/epc_cli" \
    --model "$MODEL_PATH" --output bundle-k3-ohos \
    --target spacemit-k3 --threads 4 \
    --options "SPACEMIT_EPC_DEVICE_CXX|$RISCV_OHOS_ROOT_PATH/bin/riscv64-unknown-linux-musl-clang++ SPACEMIT_EPC_DEVICE_CCPKG_DIR|$HOST_PACKAGE/ccpkg"
```

> 线程网格在编译期通过 `--threads` 固化到 bundle 中，部署运行时会自动匹配该网格大小。升级主版本或 schema 变更后，请使用匹配版本的发布包重新编译 EPC bundle。

### C++ 独立部署

EPC C/C++ 接口定义在 `include/spacemit_ep/spacemit_epc.h`，包内 `samples/epc_model_runner.cc` 提供了零 ORT 依赖的完整参考实现。编译示例后在目标板上运行：

```bash
export LD_LIBRARY_PATH="$PWD/lib${SPERT_LIB_DIR:+:$SPERT_LIB_DIR}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# 查看 bundle 元信息与 I/O 签名
./build/riscv64/epc_model_runner --model bundle-k3-t4 --info

# 性能测试（支持 --input NAME=input.bin、--output-dir out_dir、--concurrency 2）
./build/riscv64/epc_model_runner --model bundle-k3-t4 --warmup 2 --runs 50
```

### Python 独立推理

安装 `spacemit-epc` wheel（内置 EPC 运行时与 core 库，仅依赖 NumPy 和外部 `libspert.so.1`，无需安装 ONNX Runtime）：

```python
import numpy as np
import spacemit_epc

with spacemit_epc.InferenceSession("bundle-k3-t4") as session:
    input_desc = session.get_inputs()[0]
    outputs = session.run(None, {input_desc.name: np.load("input_0.npy")})
    print("Compiled grid_size:", session.grid_size)
```

> 输入名称、形状与数据类型须与 bundle 签名严格一致；单个 Session 不支持并发重入，建议使用 `with` 上下文管理器确保确定性释放。含 YOLO DFL 解码的完整检测示例见包内 `samples/epc_yolo_test.py`。

---

## 配置参数参考

### 执行后端选择

通过 Provider Options 的 `SPACEMIT_EP_IMPL_BACKEND` 指定执行后端（仅读取 Provider Options）：

| 值 | 说明 |
| --- | --- |
| `default` | 缺省值。共享前端生成 PIR，经目标专化后由 Default 执行器直接执行（Default Eager）。 |
| `tile_compiler` | 共享前端生成 PIR，再进行融合分组、分块和代码生成。`epc_cli` 默认使用此后端。 |
| `mlir` | 可选 MLIR 后端（需在构建时启用 `SPACEMIT_EP_BUILD_WITH_SPINE_MLIR=ON`）。 |

### 常用 Provider Options

C++ 与 Python 均通过字符串键值对传入；标明“支持同名环境变量”的选项在未显式传 Provider Option 时读取环境变量（过滤列表会合并两种来源）：

| 参数 | 缺省值 | 同名环境变量 | 说明 |
| --- | --- | --- | --- |
| `SPACEMIT_EP_INTRA_THREAD_NUM` | 设备广告的 SpeRT 核数 | — | 每个执行器的 EP worker 线程数，与 ORT `intra_op_num_threads` 独立。传非正值按设备核数自动确定，上限为该后端 SpeRT 核数（K1 为 4，K3 为 8）。 |
| `SPACEMIT_EP_INTER_THREAD_NUM` | `1` | 支持 | 每个分区的执行器副本数（限制在 `1～4`），用于多线程并发调用同一 Session。 |
| `SPACEMIT_EP_INTRA_THREAD_AFFINITY` | 空 | 支持 | EP worker 绑核列表，分号分隔的 CPU 编号，例如 K3 上 `8;9;10;11`。 |
| `SPACEMIT_EP_USE_GLOBAL_INTRA_THREAD` | `0` | — | 设为 `1` 时，同进程内多个执行器副本共享一个 EP 线程池（适合多模型串行复用）。 |
| `SPERT_BACKEND` | 自动检测 | 支持 | 显式选择 SpeRT 硬件后端，取值 `spacemit-k1`、`spacemit-k3` 或 `spacemit-k3-x100`。 |
| `SPACEMIT_EP_DENSE_ACCURACY_LEVEL` | `1` | 支持 | 稠密计算与 Attention 精度级别。为 `1` 时，FP32 `Attention` / `SwinAttention` 转 FP16 执行以加速，Default FP16 `DeformConv` 以 FP32 插值后写回 FP16 做矩阵乘；设为 `0` 时保持严格 FP32 Attention，并将 FP16 `DeformConv` 的输入与权重提升至 FP32 计算后再转回 FP16。 |
| `SPACEMIT_EP_DISABLE_FLOAT16_EPILOGUE` | `0` | 支持 | 设为 `1` 时，禁用 FP16 近似后处理（Default 与 TileCompiler 目标专化选择常规 epilogue 及匹配分块）。 |
| `SPACEMIT_EP_DISABLE_QUICK_GELU` | `0` | 支持 | 缺省 `0` 时，浮点 `Gelu`（`approximate="none"`）默认走 QuickGelu 加速；设为 `1` 时回退精确 `GeluErf`。不影响 `approximate="tanh"` 与量化 `Gelu`。 |
| `SPACEMIT_EP_DISABLE_OP_TYPE_FILTER` | 空 | 支持 | 按 ONNX 算子类型排除 EP 接管（分号分隔，如 `Conv;MatMul`），排除节点交由 ORT 分配至 CPU。 |
| `SPACEMIT_EP_DISABLE_OP_NAME_FILTER` | 空 | 支持 | 按 ONNX 节点名称排除 EP 接管（分号分隔，如 `Conv_0;Conv_1`）。 |
| `SPACEMIT_SHAPE_BUCKET_SIZE` | `5` | 支持 | 正整数，限制 Default 后端每个子图执行器按 LRU 缓存的动态输入形状计划数量（`1` 仅保留当前形状）。 |
| `SPACEMIT_EP_DISABLE_TLS_RELEASE` | 视平台 | 支持 | 设为 `1` 时禁用 EP 线程本地存储的运行期释放。 |

### TileCompiler 工具链与 EPC 配置

以下选项同时支持 Provider Options 与同名环境变量：

| 参数 | 缺省值 | 说明 |
| --- | --- | --- |
| `SPACEMIT_EP_TILE_COMPILER_COMPILE_THREADS` | `0` | 主机编译并行线程数；`0` 自动取 `max(1, hardware_concurrency / 4)`。 |
| `SPACEMIT_EPC_DEVICE_CXX` | 自动 | 目标设备 C++ 编译器路径（TileCompiler 与 MLIR 共用）。 |
| `SPACEMIT_EPC_DEVICE_MARCH` | 自动 | 目标设备 ISA 参数（`-march`，riscv64 默认 `rv64gcv_zfh_zvfh_zba_zicbop_zihintpause`）。 |
| `SPACEMIT_EPC_DEVICE_CCPKG_DIR` | 自动查找 | 设备侧开发包 `ccpkg/` 目录路径（可 `source cc_env.sh` 设置）。 |

### 调试、Profile 与运行期环境变量

| 参数 / 环境变量 | 缺省值 | 说明 |
| --- | --- | --- |
| `SPACEMIT_EP_DUMP_SUBGRAPHS` | `0` | 设为 `1` 导出 EP 编译子图 ONNX（支持同名环境变量），用于检查子图切分与算子覆盖情况。 |
| `SPACEMIT_EP_DUMP_TENSORS` | 空 | 指定导出目录，落盘每层 / 每个 tile group 输出张量（支持同名环境变量）。 |
| `SPACEMIT_EP_DEBUG_PROFILE` | 空 | 设置 Profile 文件前缀，输出 `<prefix>_<timestamp>.json`，可用 [Perfetto](https://ui.perfetto.dev/) 查看算子耗时（支持同名环境变量）。 |
| `SPACEMIT_EP_EPC_KEEP_SOURCE` | `0` | EPC 编译时设为 `1`，在 bundle 目录保留生成的 Forward/Init C++ 源码用于调试。 |
| `SPERT_STACK_BYTES`（仅环境变量） | 64 KiB | SpeRT 每个 tile 的协程栈大小（范围 4～512 KiB；大型 EPC 模型如 LightGlue 建议设 `131072`）。 |
| `SPERT_ARBITER`（仅环境变量） | `strict` | K1/K3 跨进程 AI 核预算仲裁模式：`strict`（要求共享内存仲裁可用）、`try`（允许降级）、`off`（关闭仲裁）。 |

---

## 测试与验证工具

### onnxruntime_perf_test

`bin/onnxruntime_perf_test` 通过 ORT 标准插件参数加载 `SpacemiTExecutionProvider`。先枚举设备确认插件加载正常：

```bash
export LD_LIBRARY_PATH="$PWD/lib${SPERT_LIB_DIR:+:$SPERT_LIB_DIR}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export SPACEMIT_EP_LIB="$PWD/lib/libonnxruntime_ep_spacemit.so"

./bin/onnxruntime_perf_test \
    --plugin_ep_libs "spacemit_ep|$SPACEMIT_EP_LIB" \
    --list_ep_devices
```

确认输出包含 `SpacemiTExecutionProvider` 后运行性能测试：

```bash
./bin/onnxruntime_perf_test \
    --plugin_ep_libs "spacemit_ep|$SPACEMIT_EP_LIB" \
    --plugin_eps SpacemiTExecutionProvider \
    --plugin_ep_options "SPACEMIT_EP_IMPL_BACKEND|default SPACEMIT_EP_INTRA_THREAD_NUM|4 SPACEMIT_EP_INTER_THREAD_NUM|1" \
    -C "session.qdqisint8allowed|1 session.inter_op.allow_spinning|0 session.intra_op.allow_spinning|0 optimization.disable_specified_optimizers|WeightBiasQuantization" \
    -x 1 -y 1 -m times -r 50 -I "$MODEL_PATH"
```

常用参数说明：

| 参数 | 含义 |
| --- | --- |
| `--plugin_ep_libs` | `注册名\|共享库路径`，注册名建议为 `spacemit_ep` |
| `--plugin_eps` | EP 准确名称：`SpacemiTExecutionProvider` |
| `--plugin_ep_options` | 空格分隔的 `KEY\|VALUE` EP 配置 |
| `-C` | ORT Session 配置（`onnxruntime_perf_test` 不经过 C++ 辅助头，需显式传入） |
| `-x` / `-y` | ORT 自身 intra-op / inter-op 线程数，建议设为 `1` 并通过 EP 选项控制算子并行度 |
| `-m times -r 50` | 固定运行 50 次；也可用 `-m duration -t 10` |
| `-I` | 自动生成输入进行纯性能测试（不做精度比对） |
| `-f "batch:1"` | 为动态维度指定输入大小 |
| `-p profile_prefix` | 导出 ORT profile，查看节点分区与耗时 |

### onnx_test_runner

`bin/onnx_test_runner` 用于校验模型在 CPU 与 SpacemiT EP 之间的数值一致性。数据目录下放置单个 `.onnx` 模型及若干 `test_case_*`（或 `test_data_set_*`）子目录，内含按 I/O 顺序命名的 `input_N.npy` 与可选参考 `output_N.npy`（同时兼容 `.pb` 用例）：

```text
resnet50_case/
├── resnet50.q.onnx
├── test_case_0/
│   ├── input_0.npy
│   └── output_0.npy
└── test_case_1/
    ├── input_0.npy
    └── output_0.npy
```

执行校验命令：

```bash
# CPU 基线
./bin/onnx_test_runner -e cpu "$MODEL_DATA_DIR"

# SpacemiT EP Default 后端验证
./bin/onnx_test_runner \
    -l "$SPACEMIT_EP_LIB" -e SpacemiTExecutionProvider \
    -i "SPACEMIT_EP_IMPL_BACKEND|default SPACEMIT_EP_INTRA_THREAD_NUM|4 SPACEMIT_EP_INTER_THREAD_NUM|1" \
    -C "session.qdqisint8allowed|1 session.inter_op.allow_spinning|0 session.intra_op.allow_spinning|0 optimization.disable_specified_optimizers|WeightBiasQuantization" \
    -a 1e-4 -t 1e-4 --cosine 0.999 "$MODEL_DATA_DIR"
```

- 浮点默认容差为 `atol=rtol=0.001`（可通过 `-a` / `-t` 调整）；传入 `--cosine [阈值]` 后，每个浮点输出满足「逐元素在容差内」或「余弦相似度 ≥ 阈值」其一即通过。
- 传入 `-C "session.disable_cpu_ep_fallback|1"` 可禁止未接管节点回退 CPU，用于严格检查全图 EP 覆盖率。

---

## 从 2.0.x 升级与旧配置迁移

| 变更项 | 2.0.x 旧用法 | 2.1.x 新用法 |
| --- | --- | --- |
| ONNX Runtime 集成 | 定制编译版 ORT（`-e spacemit`） | 标准 Plugin EP API，要求 ONNX Runtime `>= 1.31.1` |
| EP 名称 | `SpaceMITExecutionProvider` | `SpacemiTExecutionProvider` |
| SpeRT 运行时 | 随包附带 | 需单独安装 [spine-runtime 0.7.6](https://github.com/spacemit-com/spine-runtime/releases/tag/0.7.6)（`libspert.so.1`） |
| C++ 接入 | `spacemit_ort_env.h` / `SessionOptionsSpaceMITEnvInit` | `include/spacemit_ep/onnxruntime_ep_spacemit_env.h` / `spacemit::RegisterSpacemiTEpLibrary` + `spacemit::AppendSpacemiTEpToSessionOptions` |
| Python 接入 | `import spacemit_ort` + `providers=["SpaceMITExecutionProvider"]` | `import onnxruntime_ep_spacemit` + `ort.register_execution_provider_library` + `options.add_provider_for_devices` |
| 旧后端与插件 | `default_legacy` / `default_v2`、`SPACEMIT_EP_PLUGIN_LIB` | 已移除，使用 `default`（或省略）；非空 `SPACEMIT_EP_PLUGIN_LIB` 会报错，自定义算子改用 ORT Custom Op API（参考包内 `samples/onnxruntime_custom_op_demo.cc`） |
| 浮点 `Gelu` | 视后端不同 | `approximate="none"` 默认启用 QuickGelu；需严格精确 `GeluErf` 请设 `SPACEMIT_EP_DISABLE_QUICK_GELU=1` |

---

## 延伸文档

- **[EP 算子支持表](./onnxruntime_ep_ops.md)**：查看 Default 与 TileCompiler 后端支持的 121 个 ONNX 算子、精度与形状约束。
- **[快速入门指南](./quick_start.md)**：以 YOLOv8 为例完整演示模型导出、量化、Default Eager 性能测试、应用集成与 EPC AOT 独立部署。
- **[ModelZoo 模型性能数据](./modelzoo.md)**：查看 K1 / K3 在 Default Eager 与 EPC AOT 下的实测性能，也可访问 [在线跑分看板](https://spacemit-com.github.io/spacemit-ep-benchmark/) 浏览完整模型矩阵与历史趋势。
- **[ONNXRuntime EP FAQ](./onnxruntime_ep_faq.md)**：常见问题与性能、精度排查指南。
- **开源仓库与反馈**：欢迎在 [spacemit-com/spacemit-ep](https://github.com/spacemit-com/spacemit-ep) 提交 Issue / PR，或在 [进迭时空开发者社区](https://forum.spacemit.com/) 交流讨论。
