sidebar_position: 1

# SpacemiT-ONNXRuntime (SpacemiT-EP)

> **SpacemiT Execution Provider (SpacemiT-EP)** accelerates inference on SpacemiT K1 and K3 RISC-V AI chips running Linux or OpenHarmony. Version `2.1.0-a4` can run ONNX models directly through the standard [ONNX Runtime](https://github.com/microsoft/onnxruntime) (ORT `>= 1.31.1`) Plugin EP API (`SpacemiTExecutionProvider`) or compile static models offline into **EPC bundles** that run without ONNX Runtime on the device. Source: [spacemit-com/spacemit-ep](https://github.com/spacemit-com/spacemit-ep).

## Architecture and Deployment

![SpacemiT-EP architecture](../images/spacemit-ep-architecture.svg)

The front-end adapter imports the model into a shared graph representation (SpineGraph / PIR). The execution backends and underlying runtime are independent of the front-end framework API, enabling two deployment paths:

| Mode | Artifact | Execution on the device | When to use it |
| --- | --- | --- | --- |
| **Default Eager** | ONNX model | Load `SpacemiTExecutionProvider` through the standard ORT plugin API. The Default backend runs the subgraphs it claims. ORT can automatically fall back to the CPU for other nodes. | Development, debugging, and migration without rewriting existing ORT applications. Supports static models and dynamic shapes within operator constraints. |
| **EPC AOT** | Target-specific EPC bundle (`model.json`, `model.so`, `weights.safetensors`) | Use the standalone EPC runtime (`libspacemit_epc_runtime.so`) and `libspacemit_core.so` from C/C++ or Python. **No ONNX Runtime installation is required on the device.** | Production deployment with fixed I/O shapes. TileCompiler graph fusion and offline weight prepacking reduce latency and memory use. |

**Precision and model support:**

- **Precision:** FP32, FP16, static INT8 QDQ subject to operator constraints, and dynamic quantization (`DynamicQuantizeLinear` / `DynamicQuantizeMatMul` / `DynamicQuantizeLSTM`). See the [EP operator support matrix](./onnxruntime_ep_ops.md).
- **Shapes:** Default Eager supports static models and dynamic shapes where operators permit them. EPC AOT requires known input and output shapes at compile time and a graph that TileCompiler can compile in full.

## Platform Support

| Platform and OS | Support | Requirements and uses |
| --- | --- | --- |
| K1 Buildroot | ✅ Yes | `riscv64` Linux package (requires glibc 2.38+ and GLIBCXX_3.4.30+) |
| K1 Bianbu LXQT/GNOME | ✅ Yes | `riscv64` Linux package or SpacemiT PyPI wheels |
| K1 OpenHarmony | ✅ Yes | `riscv64.ohos` package (musl) |
| K3 Buildroot | ✅ Yes | `riscv64` Linux package (requires glibc 2.38+ and GLIBCXX_3.4.30+) |
| K3 Bianbu LXQT/GNOME | ✅ Yes | `riscv64` Linux package or SpacemiT PyPI wheels |
| K3 OpenHarmony | ✅ Yes | `riscv64.ohos` package (musl) |
| x86_64 Linux host | ✅ Yes | `x86_64` package for offline EPC cross-compilation, accuracy comparisons, and debugging |

---

- [SpacemiT-ONNXRuntime (SpacemiT-EP)](#spacemit-onnxruntime-spacemit-ep)
  - [Architecture and Deployment](#architecture-and-deployment)
  - [Platform Support](#platform-support)
  - [Installation and Resources](#installation-and-resources)
    - [Prerequisite: SpeRT Runtime](#prerequisite-spert-runtime)
    - [Release Downloads and Package Layout](#release-downloads-and-package-layout)
    - [Python pip Installation (Linux riscv64)](#python-pip-installation-linux-riscv64)
  - [Default Eager Integration](#default-eager-integration)
    - [Command-Line Smoke Test](#command-line-smoke-test)
    - [C++ Integration](#c-integration)
    - [Python Integration](#python-integration)
    - [CMake and pkg-config](#cmake-and-pkg-config)
  - [EPC AOT Compilation and Standalone Deployment](#epc-aot-compilation-and-standalone-deployment)
    - [Cross-Compile on an x86\_64 Host](#cross-compile-on-an-x86_64-host)
    - [Standalone C++](#standalone-c)
    - [Standalone Python](#standalone-python)
  - [Provider Option Reference](#provider-option-reference)
    - [Selecting an Execution Backend](#selecting-an-execution-backend)
    - [Common Provider Options](#common-provider-options)
    - [TileCompiler and EPC Toolchain](#tilecompiler-and-epc-toolchain)
    - [Debugging, Profiling, and Runtime Environment Variables](#debugging-profiling-and-runtime-environment-variables)
  - [Validation Tools](#validation-tools)
    - [onnxruntime\_perf\_test](#onnxruntime_perf_test)
    - [onnx\_test\_runner](#onnx_test_runner)
  - [Migrating from 2.0.x](#migrating-from-20x)
  - [Related Documentation](#related-documentation)

---

## Installation and Resources

### Prerequisite: SpeRT Runtime

Starting with 2.1.0, the SDK, `ccpkg`, and Python wheels **no longer bundle SpeRT** (`libspert.so.1`). Install [spine-runtime 0.7.6](https://github.com/spacemit-com/spine-runtime/releases/tag/0.7.6) on both the host and the target, matching each platform and OS. Ensure the dynamic loader can find `libspert.so.1`. For offline EPC compilation, the host compiler and target cross-compiler must also find `spert.hpp` and link with `-lspert` for their respective platforms.

### Release Downloads and Package Layout

Download prebuilt packages from [spacemit-ep Releases](https://github.com/spacemit-com/spacemit-ep/releases). The current release, [`2.1.0-a4`](https://github.com/spacemit-com/spacemit-ep/releases/tag/2.1.0-a4), requires ONNX Runtime `>= 1.31.1` for ORT integration:

| Platform | Package with ONNX Runtime SDK |
| --- | --- |
| Linux x86_64 (host compilation and debugging) | [spacemit-ort.x86_64.2.1.0-a4.tar.gz](https://github.com/spacemit-com/spacemit-ep/releases/download/2.1.0-a4/spacemit-ort.x86_64.2.1.0-a4.tar.gz) |
| Linux riscv64 (K1 / K3) | [spacemit-ort.riscv64.2.1.0-a4.tar.gz](https://github.com/spacemit-com/spacemit-ep/releases/download/2.1.0-a4/spacemit-ort.riscv64.2.1.0-a4.tar.gz) |
| OpenHarmony riscv64 (K1 / K3) | [spacemit-ort.riscv64.ohos.2.1.0-a4.tar.gz](https://github.com/spacemit-com/spacemit-ep/releases/download/2.1.0-a4/spacemit-ort.riscv64.ohos.2.1.0-a4.tar.gz) |

> The default `spacemit-ort.<platform>.<version>` package combines the ONNX Runtime SDK and SpacemiT-EP for both Default Eager and EPC AOT. The `spacemit-ep.<platform>.<version>` package contains only SpacemiT-EP and the standalone EPC runtime and works with external ORT `>= 1.31.1`.

The extracted package has the following layout:

```text
.
├── VERSION_NUMBER
├── manifest.json
├── cc_env.sh     # Exports SPACEMIT_EPC_DEVICE_CCPKG_DIR
├── bin/          # onnxruntime_ep_demo, onnx_test_runner; ORT packages also include onnxruntime_perf_test
├── include/      # Public EP/EPC/core headers in include/spacemit_ep/; ORT packages also include include/onnxruntime/
├── lib/          # Shared libraries such as libonnxruntime_ep_spacemit.so, lib/cmake/, lib/pkgconfig/
├── ccpkg/        # EPC device build and runtime kit: include, lib/{riscv64,riscv64_ohos,x86_64}
├── tools/        # tools/epc_aot/epc_cli, tools/onnx_test_runner/, tools/epc_imagenet_test/
├── python/       # onnxruntime_ep_spacemit and spacemit_epc wheels
├── samples/      # C++ and Python examples, CMakeLists.txt, and sample instructions
└── scripts/      # Sample build scripts and toolchain files for target platforms
```

### Python pip Installation (Linux riscv64)

Use CPython 3.12, 3.13, or 3.14. Install SpeRT for your platform first, then choose the appropriate packages from SpacemiT PyPI. `-i` selects the index only for the current command:

```bash
python3 -m venv .venv
source .venv/bin/activate
SPACEMIT_PYPI=https://git.spacemit.com/api/v4/projects/33/packages/pypi/simple/

# Option 1: ONNX Runtime + SpacemiT EP (Default Eager)
python -m pip install -i "$SPACEMIT_PYPI" \
  "onnxruntime==1.31.1+spacemit.a0" \
  "onnxruntime-ep-spacemit==2.1.0a4"

# Option 2: Standalone EPC inference (no ONNX Runtime required)
python -m pip install -i "$SPACEMIT_PYPI" "spacemit-epc==2.1.0a4"
```

Alternatively, install the local wheels from the `python/` directory in the release package.

---

## Default Eager Integration

### Command-Line Smoke Test

Run from the extracted package root on the target device:

```bash
export LD_LIBRARY_PATH="$PWD/lib${SPERT_LIB_DIR:+:$SPERT_LIB_DIR}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export SPACEMIT_EP_LIB="$PWD/lib/libonnxruntime_ep_spacemit.so"

./bin/onnxruntime_ep_demo --model "$MODEL_PATH" \
    --options 'SPACEMIT_EP_IMPL_BACKEND|default SPACEMIT_EP_INTRA_THREAD_NUM|4' \
    -x 1 --runs 50
```

- `--options` takes space-separated `KEY|VALUE` EP options. `-x` sets the ORT intra-op thread count (default: 1). `--runs` sets the number of timed runs after warmup.
- `--concurrency N` (`-c N`) submits concurrent requests to the same session. Use `--input_shapes "1,3,224,224;1,3,32,32"` to specify dynamic dimensions in model input order. `--image` supports a single `float32` NCHW image input and normalization.
- After installing the Python packages, run `python3 samples/onnxruntime_ep_demo.py` with similar arguments.

### C++ Integration

Use the public helper header `include/spacemit_ep/onnxruntime_ep_spacemit_env.h`:

```cpp
#include <onnxruntime_cxx_api.h>
#include "onnxruntime_ep_spacemit_env.h"

Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "demo");
spacemit::RegisterSpacemiTEpLibrary(env);  // Register once per Ort::Env

Ort::SessionOptions options;
std::unordered_map<std::string, std::string> provider_options{
    {"SPACEMIT_EP_IMPL_BACKEND", "default"},
    {"SPACEMIT_EP_INTRA_THREAD_NUM", "4"},
};

spacemit::AppendSpacemiTEpToSessionOptions(env, options, provider_options)
    .SetIntraOpNumThreads(1)
    .SetInterOpNumThreads(1);

Ort::Session session(env, "model.onnx", options);
// Use the standard upstream ONNX Runtime API for inference from here on.
```

- `RegisterSpacemiTEpLibrary` reads `SPACEMIT_EP_LIB` or searches for `libonnxruntime_ep_spacemit.so` if the variable is unset. You can pass the library path explicitly as the second argument.
- `AppendSpacemiTEpToSessionOptions` uses only the public ORT Plugin EP API. It supplies these four recommended session settings unless the caller has already set them:
  - `session.qdqisint8allowed=1`
  - `optimization.disable_specified_optimizers=WeightBiasQuantization` (preserves the original floating-point bias to prevent accuracy loss or out-of-range values from ORT prequantization)
  - `session.inter_op.allow_spinning=0`
  - `session.intra_op.allow_spinning=0`
- Pass only EP settings in `provider_options`, not ORT session settings. The header also defines `SpaceMITPROVIDER_VERSION` and `SpaceMITPROVIDER_BUILD_DATE`.

### Python Integration

Install the `onnxruntime-ep-spacemit` distribution and import it as `onnxruntime_ep_spacemit`:

```python
import numpy as np
import onnxruntime as ort
import onnxruntime_ep_spacemit

# 1. Explicitly register the SpacemiT EP plugin library.
ort.register_execution_provider_library("spacemit_ep", onnxruntime_ep_spacemit.get_library_path())
device = next(d for d in ort.get_ep_devices() if d.ep_name == onnxruntime_ep_spacemit.get_ep_name())

# 2. Configure ORT SessionOptions and EP provider options.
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

# 3. Create the session and run inference. Do not override the device with providers=.
session = ort.InferenceSession("model.onnx", sess_options=options)
input_data = np.ones((1, 3, 224, 224), dtype=np.float32)
outputs = session.run(None, {session.get_inputs()[0].name: input_data})
```

> Importing `onnxruntime_ep_spacemit` only provides access to the library path and EP name. It does not register the EP or change global ONNX Runtime state. After calling `add_provider_for_devices`, do not pass `providers=` to `InferenceSession`.

### CMake and pkg-config

The package provides standard CMake configuration files under `lib/cmake/spacemit_ep/` and relocatable `.pc` files under `lib/pkgconfig/`. Before building, add the SpeRT installation prefix to `CMAKE_PREFIX_PATH` or pass `-Dspine-runtime_DIR=<prefix>/lib/cmake/spine-runtime`.

```cmake
find_package(spacemit_ep REQUIRED CONFIG)

# Link the targets your application needs:
#   spacemit_ep::onnxruntime_ep_spacemit  (Default Eager / Plugin EP)
#   spacemit_ep::spacemit_epc_runtime     (standalone EPC AOT runtime)
#   spacemit_ep::spacemit_core            (underlying core and SpeRT runtime)
target_link_libraries(my_app PRIVATE spacemit_ep::onnxruntime_ep_spacemit)
```

You can also build the bundled samples with the supplied scripts:

```bash
# Cross-compile on the host: set RISCV_ROOT_PATH for Linux or RISCV_OHOS_ROOT_PATH for OpenHarmony.
export RISCV_ROOT_PATH="$TOOLCHAIN_ROOT"
bash scripts/build_samples_riscv64.sh

# Build natively on x86_64.
bash scripts/build_samples_local.sh
```

---

## EPC AOT Compilation and Standalone Deployment

In EPC AOT mode, TileCompiler compiles a static ONNX model offline on the host and prepacks its weights. The standalone bundle directory contains `model.json`, `model.so`, and `weights.safetensors`. The device needs only `libspacemit_epc_runtime.so`, `libspacemit_core.so`, and external `libspert.so.1`. **You do not need to install or link against ONNX Runtime.**

### Cross-Compile on an x86_64 Host

Ensure the host compiler and target cross-compiler can find `spert.hpp` and link with `-lspert` for their respective platforms. On the host, add the SpeRT `include/` and `lib/` directories to `CPLUS_INCLUDE_PATH` and `LIBRARY_PATH`, respectively. For the target, install SpeRT into the toolchain sysroot or use a wrapper script to supply `-I` and `-L`.

**Build for K3 Linux (glibc):**

```bash
export HOST_PACKAGE="/path/to/spacemit-ort.x86_64.2.1.0-a4"
"$HOST_PACKAGE/tools/epc_aot/epc_cli" \
    --model "$MODEL_PATH" --output bundle-k3-t4 \
    --target spacemit-k3 --threads 4 \
    --options "SPACEMIT_EPC_DEVICE_CXX|$RISCV_ROOT_PATH/bin/riscv64-unknown-linux-gnu-g++ SPACEMIT_EPC_DEVICE_CCPKG_DIR|$HOST_PACKAGE/ccpkg"
```

**Build for K3 OpenHarmony (`riscv64_ohos`, musl):**

```bash
"$HOST_PACKAGE/tools/epc_aot/epc_cli" \
    --model "$MODEL_PATH" --output bundle-k3-ohos \
    --target spacemit-k3 --threads 4 \
    --options "SPACEMIT_EPC_DEVICE_CXX|$RISCV_OHOS_ROOT_PATH/bin/riscv64-unknown-linux-musl-clang++ SPACEMIT_EPC_DEVICE_CCPKG_DIR|$HOST_PACKAGE/ccpkg"
```

> `--threads` fixes the thread grid in the bundle at compile time. The runtime matches it automatically. Rebuild bundles with a matching release after a major version or schema change.

### Standalone C++

The EPC C/C++ API is defined in `include/spacemit_ep/spacemit_epc.h`. The bundled `samples/epc_model_runner.cc` provides a complete implementation with no ORT dependency. After building the example, run it on the target board:

```bash
export LD_LIBRARY_PATH="$PWD/lib${SPERT_LIB_DIR:+:$SPERT_LIB_DIR}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# Inspect bundle metadata and I/O signatures.
./build/riscv64/epc_model_runner --model bundle-k3-t4 --info

# Benchmark (also supports --input NAME=input.bin, --output-dir out_dir, and --concurrency 2).
./build/riscv64/epc_model_runner --model bundle-k3-t4 --warmup 2 --runs 50
```

### Standalone Python

Install the `spacemit-epc` wheel. It bundles the EPC runtime and core libraries and requires only NumPy and external `libspert.so.1`, not ONNX Runtime.

```python
import numpy as np
import spacemit_epc

with spacemit_epc.InferenceSession("bundle-k3-t4") as session:
    input_desc = session.get_inputs()[0]
    outputs = session.run(None, {input_desc.name: np.load("input_0.npy")})
    print("Compiled grid_size:", session.grid_size)
```

> Input names, shapes, and data types must match the bundle signature exactly. A single session does not support concurrent calls. Use the `with` context manager for deterministic cleanup. For a complete detection example with YOLO DFL decoding, see `samples/epc_yolo_test.py`.

---

## Provider Option Reference

### Selecting an Execution Backend

Set `SPACEMIT_EP_IMPL_BACKEND` in the provider options. The EP reads this setting only from provider options:

| Value | Behavior |
| --- | --- |
| `default` | The default setting. The shared front end generates PIR, which the Default executor runs directly after target specialization (Default Eager). |
| `tile_compiler` | The shared front end generates PIR, followed by fusion grouping, tiling, and code generation. This is the default for `epc_cli`. |
| `mlir` | Optional MLIR backend. Enable `SPACEMIT_EP_BUILD_WITH_SPINE_MLIR=ON` at build time. |

### Common Provider Options

In C++ and Python, pass options as string key/value pairs. Options marked **Yes** read the same-named environment variable when no explicit option is passed. Operator filters merge both sources.

| Option | Default | Same-named environment variable | Behavior |
| --- | --- | --- | --- |
| `SPACEMIT_EP_INTRA_THREAD_NUM` | SpeRT core count reported by the device | — | EP worker threads per executor, independent of ORT `intra_op_num_threads`. Nonpositive values select the device core count automatically. The limit is the backend's SpeRT core count (4 on K1, 8 on K3). |
| `SPACEMIT_EP_INTER_THREAD_NUM` | `1` | Yes | Executor replicas per partition, limited to 1–4, for concurrent calls to the same session from multiple threads. |
| `SPACEMIT_EP_INTRA_THREAD_AFFINITY` | Empty | Yes | Semicolon-separated CPU IDs to pin EP workers to, e.g. `8;9;10;11` on K3. |
| `SPACEMIT_EP_USE_GLOBAL_INTRA_THREAD` | `0` | — | Set to `1` to share one EP thread pool across executor replicas in the same process. Useful for running multiple models sequentially. |
| `SPERT_BACKEND` | Auto-detect | Yes | Select the SpeRT hardware backend explicitly: `spacemit-k1`, `spacemit-k3`, or `spacemit-k3-x100`. |
| `SPACEMIT_EP_DENSE_ACCURACY_LEVEL` | `1` | Yes | Controls dense computation and attention precision. At `1`, FP32 `Attention` and `SwinAttention` run in FP16 for speed. For FP16 `DeformConv`, the Default backend interpolates in FP32 and writes results back in FP16 for matrix multiplication. At `0`, attention stays strictly FP32, and FP16 `DeformConv` promotes inputs and weights to FP32 for computation before converting results back to FP16. |
| `SPACEMIT_EP_DISABLE_FLOAT16_EPILOGUE` | `0` | Yes | Set to `1` to disable approximate FP16 postprocessing. During target specialization, Default and TileCompiler select the standard epilogue and matching tiling. |
| `SPACEMIT_EP_DISABLE_QUICK_GELU` | `0` | Yes | At `0`, floating-point `Gelu` with `approximate="none"` uses QuickGelu for speed. Set to `1` for exact `GeluErf`. Neither `approximate="tanh"` nor quantized `Gelu` is affected. |
| `SPACEMIT_EP_DISABLE_OP_TYPE_FILTER` | Empty | Yes | Exclude semicolon-separated ONNX operator types from EP execution, e.g. `Conv;MatMul`. ORT assigns excluded nodes to the CPU. |
| `SPACEMIT_EP_DISABLE_OP_NAME_FILTER` | Empty | Yes | Exclude nodes from EP execution by ONNX node name, separated by semicolons, e.g. `Conv_0;Conv_1`. |
| `SPACEMIT_SHAPE_BUCKET_SIZE` | `5` | Yes | Positive limit on LRU-cached dynamic input shape plans per Default subgraph executor. `1` keeps only the current shape. |
| `SPACEMIT_EP_DISABLE_TLS_RELEASE` | Platform-dependent | Yes | Set to `1` to disable EP thread-local storage release at runtime. |

### TileCompiler and EPC Toolchain

All four options also support same-named environment variables.

| Option | Default | Behavior |
| --- | --- | --- |
| `SPACEMIT_EP_TILE_COMPILER_COMPILE_THREADS` | `0` | Host compiler parallelism; `0` means `max(1, hardware_concurrency / 4)`. |
| `SPACEMIT_EPC_DEVICE_CXX` | Auto | Target C++ compiler used by TileCompiler and MLIR. |
| `SPACEMIT_EPC_DEVICE_MARCH` | Auto | Target `-march`; riscv64 defaults to `rv64gcv_zfh_zvfh_zba_zicbop_zihintpause`. |
| `SPACEMIT_EPC_DEVICE_CCPKG_DIR` | Auto | Target `ccpkg/` directory; can be set with `source cc_env.sh`. |

### Debugging, Profiling, and Runtime Environment Variables

| Option or environment variable | Default | Behavior |
| --- | --- | --- |
| `SPACEMIT_EP_DUMP_SUBGRAPHS` | `0` | Set to `1` to export EP-compiled subgraphs as ONNX models for inspecting partitioning and operator coverage. Also accepts the same-named environment variable. |
| `SPACEMIT_EP_DUMP_TENSORS` | Empty | Specify a directory to save output tensors for each layer or tile group. Also accepts the same-named environment variable. |
| `SPACEMIT_EP_DEBUG_PROFILE` | Empty | Set a profile prefix to write `<prefix>_<timestamp>.json`. Inspect operator timings in [Perfetto](https://ui.perfetto.dev/). Also accepts the same-named environment variable. |
| `SPACEMIT_EP_EPC_KEEP_SOURCE` | `0` | Set to `1` during EPC compilation to keep the generated Forward/Init C++ source files in the bundle directory for debugging. |
| `SPERT_STACK_BYTES` (environment only) | 64 KiB | SpeRT coroutine stack size per tile (4–512 KiB). For large EPC models such as LightGlue, the recommended value is `131072`. |
| `SPERT_ARBITER` (environment only) | `strict` | Controls how K1/K3 processes share the AI core budget: `strict` requires shared-memory arbitration, `try` allows fallback, and `off` disables arbitration. |

---

## Validation Tools

### onnxruntime_perf_test

`bin/onnxruntime_perf_test` loads `SpacemiTExecutionProvider` using standard ORT plugin arguments. List the devices first to verify that the plugin loaded:

```bash
export LD_LIBRARY_PATH="$PWD/lib${SPERT_LIB_DIR:+:$SPERT_LIB_DIR}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export SPACEMIT_EP_LIB="$PWD/lib/libonnxruntime_ep_spacemit.so"

./bin/onnxruntime_perf_test \
    --plugin_ep_libs "spacemit_ep|$SPACEMIT_EP_LIB" \
    --list_ep_devices
```

Once the output lists `SpacemiTExecutionProvider`, run the benchmark:

```bash
./bin/onnxruntime_perf_test \
    --plugin_ep_libs "spacemit_ep|$SPACEMIT_EP_LIB" \
    --plugin_eps SpacemiTExecutionProvider \
    --plugin_ep_options "SPACEMIT_EP_IMPL_BACKEND|default SPACEMIT_EP_INTRA_THREAD_NUM|4 SPACEMIT_EP_INTER_THREAD_NUM|1" \
    -C "session.qdqisint8allowed|1 session.inter_op.allow_spinning|0 session.intra_op.allow_spinning|0 optimization.disable_specified_optimizers|WeightBiasQuantization" \
    -x 1 -y 1 -m times -r 50 -I "$MODEL_PATH"
```

Common arguments:

| Argument | Meaning |
| --- | --- |
| `--plugin_ep_libs` | `registration_name\|shared_library_path`. The recommended registration name is `spacemit_ep`. |
| `--plugin_eps` | Exact EP name: `SpacemiTExecutionProvider`. |
| `--plugin_ep_options` | Space-separated `KEY\|VALUE` pairs for the EP. |
| `-C` | Pass ORT session settings explicitly because `onnxruntime_perf_test` does not use the C++ helper header. |
| `-x` / `-y` | ORT intra-op and inter-op thread counts, respectively. Set both to `1` and control operator parallelism through EP options. |
| `-m times -r 50` | Run exactly 50 times. Alternatively, use `-m duration -t 10` for a 10-second test. |
| `-I` | Generate inputs for performance testing without checking accuracy. |
| `-f "batch:1"` | Specify the input size for a dynamic dimension. |
| `-p profile_prefix` | Export an ORT profile to inspect node partitioning and timing. |

### onnx_test_runner

Use `bin/onnx_test_runner` to check numerical agreement between CPU and SpacemiT EP results. Place one `.onnx` model and `test_case_*` or `test_data_set_*` subdirectories in the data directory. Each test case contains `input_N.npy` files and optional reference `output_N.npy` files numbered in I/O order. The runner also supports `.pb` fixtures.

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

Run the following validation commands:

```bash
# Establish the CPU baseline.
./bin/onnx_test_runner -e cpu "$MODEL_DATA_DIR"

# Validate the SpacemiT EP Default backend.
./bin/onnx_test_runner \
    -l "$SPACEMIT_EP_LIB" -e SpacemiTExecutionProvider \
    -i "SPACEMIT_EP_IMPL_BACKEND|default SPACEMIT_EP_INTRA_THREAD_NUM|4 SPACEMIT_EP_INTER_THREAD_NUM|1" \
    -C "session.qdqisint8allowed|1 session.inter_op.allow_spinning|0 session.intra_op.allow_spinning|0 optimization.disable_specified_optimizers|WeightBiasQuantization" \
    -a 1e-4 -t 1e-4 --cosine 0.999 "$MODEL_DATA_DIR"
```

- Floating-point tolerances default to `atol=rtol=0.001`. Adjust them with `-a` and `-t`, respectively. With `--cosine [threshold]`, each floating-point output passes if all elements are within tolerance or its cosine similarity is at least the threshold.
- Use `-C "session.disable_cpu_ep_fallback|1"` to prevent CPU fallback for unclaimed nodes and strictly verify full-graph EP coverage.

---

## Migrating from 2.0.x

| Area | 2.0.x | 2.1.x |
| --- | --- | --- |
| ORT integration | Custom ORT (`-e spacemit`) | Standard Plugin EP API (ORT `>= 1.31.1`) |
| Provider name | `SpaceMITExecutionProvider` | `SpacemiTExecutionProvider` |
| SpeRT | Bundled | Install [spine-runtime 0.7.6](https://github.com/spacemit-com/spine-runtime/releases/tag/0.7.6) (`libspert.so.1`) separately |
| C++ | `spacemit_ort_env.h` / `SessionOptionsSpaceMITEnvInit` | `include/spacemit_ep/onnxruntime_ep_spacemit_env.h` / `spacemit::RegisterSpacemiTEpLibrary` and `spacemit::AppendSpacemiTEpToSessionOptions` |
| Python | `import spacemit_ort` and `providers=["SpaceMITExecutionProvider"]` | `import onnxruntime_ep_spacemit`, `ort.register_execution_provider_library`, and `options.add_provider_for_devices` |
| Legacy backends and plugins | `default_legacy`, `default_v2`, `SPACEMIT_EP_PLUGIN_LIB` | Use `default` or omit it. Remove `SPACEMIT_EP_PLUGIN_LIB`; a nonempty value fails. Use the ORT Custom Op API (see `samples/onnxruntime_custom_op_demo.cc`). |
| Floating-point `Gelu` | Backend-dependent | QuickGelu by default for `approximate="none"`; set `SPACEMIT_EP_DISABLE_QUICK_GELU=1` for exact `GeluErf`. |

---

## Related Documentation

- **[EP operator support matrix](./onnxruntime_ep_ops.md)**: Check precision and shape constraints for the 121 ONNX operators supported across Default and TileCompiler.
- **[YOLOv8n quick start](./quick_start.md)**: Follow a YOLOv8 example from model export and quantization through Default Eager benchmarking, application integration, and standalone EPC AOT deployment.
- **[ModelZoo performance data](./modelzoo.md)**: Compare K1 and K3 measurements for Default Eager and EPC AOT. Explore the full model matrix and historical trends on the [live benchmark dashboard](https://spacemit-com.github.io/spacemit-ep-benchmark/).
- **[ONNX Runtime EP FAQ](./onnxruntime_ep_faq.md)**: Find answers to common questions and troubleshoot performance and accuracy issues.
- **Source and feedback**: Open an issue or pull request at [spacemit-com/spacemit-ep](https://github.com/spacemit-com/spacemit-ep) or join the discussion on the [SpacemiT developer forum](https://forum.spacemit.com/).
