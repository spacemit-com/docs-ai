sidebar_position: 3

# ONNXRuntime EP FAQ

- [Installation and Migration](#installation-and-migration)
- [Performance Issues](#performance-issues)
- [Accuracy Issues](#accuracy-issues)

---

## Installation and Migration

### Q: Why is `libspert.so.1` missing when I run an inference tool or load the EP?

> Starting with 2.1.0, the SDK, `ccpkg`, and both Python wheels (`onnxruntime-ep-spacemit`, `spacemit-epc`) **no longer bundle** the SpeRT runtime library. Install [spine-runtime 0.7.6](https://github.com/spacemit-com/spine-runtime/releases/tag/0.7.6) for the matching host and target platforms, and ensure the directory containing `libspert.so.1` is on the system library search path or in `LD_LIBRARY_PATH`.

### Q: Why do `-e spacemit`, `import spacemit_ort`, or `SessionOptionsSpaceMITEnvInit` fail after upgrading from 2.0.x?

> 2.1.x uses the standard ONNX Runtime (`>= 1.31.1`) Plugin EP API. The main changes are:
> - The EP name is now `SpacemiTExecutionProvider`.
> - In C++, use `spacemit::RegisterSpacemiTEpLibrary(env)` and `spacemit::AppendSpacemiTEpToSessionOptions(env, options, provider_options)` from `include/spacemit_ep/onnxruntime_ep_spacemit_env.h`.
> - In Python, use `onnxruntime-ep-spacemit` and explicitly call `ort.register_execution_provider_library` and `options.add_provider_for_devices` (do not pass `providers=`).
> - In `onnxruntime_perf_test`, use `--plugin_ep_libs`, `--plugin_eps SpacemiTExecutionProvider`, and `--plugin_ep_options`.
>
> See [Migrating from 2.0.x](./onnxruntime.md#migrating-from-20x) for the full comparison table.

### Q: Why does EP creation fail with `SPACEMIT_EP_IMPL_BACKEND=default_legacy` or `SPACEMIT_EP_PLUGIN_LIB`?

> The `default_legacy` backend and the legacy operator plugin mechanism were removed in 2.1.x:
> - Set `SPACEMIT_EP_IMPL_BACKEND` to `default` (or omit it).
> - Remove `SPACEMIT_EP_PLUGIN_LIB` from the provider options and environment variables (a nonempty value causes EP creation to fail).
> - For custom operators, migrate to the ONNX Runtime native Custom Op API (see `samples/onnxruntime_custom_op_demo.cc` in the release package).

### Q: Should I use Default Eager or EPC AOT?

> - **Default Eager**: runs `.onnx` models directly, supports dynamic shapes, and falls back to CPU for unclaimed nodes. Suitable for quick validation, dynamic input models, and integrating into existing ORT applications.
> - **EPC AOT**: for models with fixed input and output shapes whose full graph can be compiled by TileCompiler. Offline host compilation and weight prepacking mean the device does not need ONNX Runtime installed, usually with lower inference latency and smaller memory use.

---

## Performance Issues

### Q: How can multiple models share compute resources?

> If the models are confirmed to run sequentially and never trigger inference at the same time, set `SPACEMIT_EP_USE_GLOBAL_INTRA_THREAD=1` in the provider options so that multiple executor copies in the same process share one EP thread pool, reducing thread switching and memory overhead.

### Q: What if too many compute threads reduce performance instead?

> When most operators in the model are handled by `SpacemiTExecutionProvider`, set ORT's own `intra_op_num_threads` and `inter_op_num_threads` both to `1`, and disable ORT thread spinning (`session.intra_op.allow_spinning=0`, `session.inter_op.allow_spinning=0`). Use only `SPACEMIT_EP_INTRA_THREAD_NUM` to control EP worker threads (up to 4 on K1, up to 8 on K3).

### Q: How can concurrent processes or llama.cpp avoid competing for cores?

> - Use `SPACEMIT_EP_INTRA_THREAD_AFFINITY` to explicitly assign disjoint AI cores to each inference workload (for example, `"8;9;10;11"` and `"12;13;14;15"` on K3).
> - The cross-process core budget on K1/K3 is coordinated by the environment variable `SPERT_ARBITER` (default `strict`). If resources remain allocated after a process crashes, use `spacemit-tcm-smi -i` to check which cores are in use. Run `spacemit-tcm-smi -c` only if cleanup is necessary.

### Q: How can I check whether operators fall back to CPU and locate time hotspots?

> - Set `SPACEMIT_EP_DUMP_SUBGRAPHS=1` to export the subgraphs claimed by the EP as ONNX and check the subgraph count (fewer is generally better).
> - Use `bin/onnx_test_runner` with `-C "session.disable_cpu_ep_fallback|1"` to verify whether the EP executes the whole graph.
> - Set `SPACEMIT_EP_DEBUG_PROFILE=profile_` to export `<prefix>_<timestamp>.json` and open it in [Perfetto](https://ui.perfetto.dev/) to view the per-operator execution timeline.

### Q: How can I limit cache use when dynamic-shape models change input sizes frequently?

> The Default backend caches execution plans by input-shape signature, keeping up to 5 signatures by default with LRU eviction. Adjust it with `SPACEMIT_SHAPE_BUCKET_SIZE` (a positive integer) to match the number of actual input shapes, or set it to `1` when memory is tight or the shape is fixed.

---

## Accuracy Issues

### Q: Why do quantized models show accuracy differences in Python or `onnxruntime_perf_test`?

> Before graph partitioning, ORT may run the `WeightBiasQuantization` optimization by default, pre-quantizing the floating-point biases of Conv / ConvTranspose / Gemm to INT32, which can introduce extra rounding errors or even lose out-of-range biases.
> - Using the C++ helper `spacemit::AppendSpacemiTEpToSessionOptions` sets `optimization.disable_specified_optimizers=WeightBiasQuantization` automatically.
> - When using the Python ORT API, `onnxruntime_perf_test`, or `onnx_test_runner` directly, set this option explicitly before creating the session (to disable other optimizers too, join them in the same list with semicolons).

### Q: Why does a floating-point model with `Gelu` differ slightly from CPU output?

> Starting with `2.1.0-a4`, Default and TileCompiler enable the QuickGelu approximation by default for floating-point `Gelu` (`approximate="none"`) to improve performance. If your workload is sensitive to `Gelu` numerical accuracy, set `SPACEMIT_EP_DISABLE_QUICK_GELU=1` to fall back to exact `GeluErf`.

### Q: How can I switch `Attention`, FP16 `DeformConv`, or quantized postprocessing models to a higher-accuracy mode?

> - `SPACEMIT_EP_DENSE_ACCURACY_LEVEL` defaults to `1` (converts FP32 `Attention`/`SwinAttention` to FP16 for speed; FP16 `DeformConv` interpolates in FP32 then writes back to FP16 matrix multiply). Setting it to `0` keeps attention strictly FP32 and promotes FP16 `DeformConv` inputs and weights to FP32 for computation before converting back to FP16.
> - To disable the approximate FP16 postprocessing for quantized convolution/matrix multiplication, set `SPACEMIT_EP_DISABLE_FLOAT16_EPILOGUE=1`.

### Q: How can I quickly locate the specific operator causing a numerical difference?

> 1. Use `bin/onnx_test_runner` to compare `-e cpu` with `-e SpacemiTExecutionProvider` (supports `-a` / `-t` tolerances and the `--cosine 0.999` cosine similarity threshold).
> 2. Use `SPACEMIT_EP_DISABLE_OP_TYPE_FILTER` (for example `"Conv;LayerNormalization"`) or `SPACEMIT_EP_DISABLE_OP_NAME_FILTER` to temporarily run suspect operators on the CPU. Test half of the remaining candidates at a time to isolate the operator causing the discrepancy.
> 3. Set `SPACEMIT_EP_DUMP_TENSORS=dump_dir` to export each layer's output tensor and compare it layer by layer against the CPU reference.
