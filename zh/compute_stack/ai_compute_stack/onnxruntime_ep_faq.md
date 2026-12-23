sidebar_position: 3

# ONNXRuntime EP FAQ

- [安装与迁移问题](#安装与迁移问题)
- [性能问题](#性能问题)
- [精度问题](#精度问题)

---

## 安装与迁移问题

### Q: 运行推理工具或加载 EP 时提示找不到 `libspert.so.1`？

> 从 2.1.0 起，发布包 SDK、`ccpkg` 以及两种 Python wheel（`onnxruntime-ep-spacemit`、`spacemit-epc`）均**不再附带** SpeRT 运行时库。请先在主机和目标设备安装匹配平台的 [spine-runtime 0.7.6](https://github.com/spacemit-com/spine-runtime/releases/tag/0.7.6)，并确保 `libspert.so.1` 所在目录位于系统库搜索路径或 `LD_LIBRARY_PATH` 中。

### Q: 从 2.0.x 升级到 2.1.x 后，`-e spacemit`、`import spacemit_ort` 或 `SessionOptionsSpaceMITEnvInit` 报错？

> 2.1.x 已切换至 ONNX Runtime（`>= 1.31.1`）标准 Plugin EP 接口，主要变更如下：
> - EP 名称统一为 `SpacemiTExecutionProvider`。
> - C++ 改用 `include/spacemit_ep/onnxruntime_ep_spacemit_env.h` 中的 `spacemit::RegisterSpacemiTEpLibrary(env)` 和 `spacemit::AppendSpacemiTEpToSessionOptions(env, options, provider_options)`。
> - Python 改用 `onnxruntime-ep-spacemit` 并显式调用 `ort.register_execution_provider_library` 与 `options.add_provider_for_devices`（不要再传入 `providers=`）。
> - `onnxruntime_perf_test` 改用 `--plugin_ep_libs`、`--plugin_eps SpacemiTExecutionProvider` 和 `--plugin_ep_options`。
>
> 完整对照表见 [从 2.0.x 升级与旧配置迁移](./onnxruntime.md#从-20x-升级与旧配置迁移)。

### Q: 配置了 `SPACEMIT_EP_IMPL_BACKEND=default_legacy` 或 `SPACEMIT_EP_PLUGIN_LIB` 导致创建 EP 失败？

> `default_legacy` 旧后端与旧算子插件机制已在 2.1.x 移除：
> - 将 `SPACEMIT_EP_IMPL_BACKEND` 改为 `default`（或直接省略）。
> - 清除 Provider Options 和环境变量中的 `SPACEMIT_EP_PLUGIN_LIB`（非空值会导致创建 EP 报错）。
> - 若需自定义算子，请迁移至 ONNX Runtime 原生 Custom Op API（参考发布包内 `samples/onnxruntime_custom_op_demo.cc`）。

### Q: 应该选择 Default Eager 还是 EPC AOT？

> - **Default Eager**：直接运行 `.onnx` 模型，支持动态形状与未接管节点回退 CPU，适合快速验证、动态输入模型以及现有 ORT 应用接入。
> - **EPC AOT**：适合输入输出形状固定且整图可由 TileCompiler 编译的模型，通过主机离线编译与权重预打包，设备端无需安装 ONNX Runtime，通常具备更低的推理时延和更小的内存占用。

---

## 性能问题

### Q: 多个模型如何复用计算资源？

> 如果确认多个模型是串行执行、不会同时触发推理，可以在 Provider Options 中设置 `SPACEMIT_EP_USE_GLOBAL_INTRA_THREAD=1`，使同进程内多个执行器副本共享同一个 EP 线程池，减少线程切换和内存开销。

### Q: 启动的计算线程数太多反而影响性能怎么办？

> 当模型绝大多数算子由 `SpacemiTExecutionProvider` 接管时，建议将 ORT 自身的 `intra_op_num_threads` 与 `inter_op_num_threads` 均设为 `1`，并关闭 ORT 线程自旋（`session.intra_op.allow_spinning=0`、`session.inter_op.allow_spinning=0`），仅使用 `SPACEMIT_EP_INTRA_THREAD_NUM` 控制 EP 工作线程数（K1 上限 4，K3 上限 8）。

### Q: 多进程并发推理或与 llama.cpp 混跑如何避免核冲突？

> - 使用 `SPACEMIT_EP_INTRA_THREAD_AFFINITY` 为各路推理显式分配互不重叠的 AI 核心（例如 K3 上分别绑定 `"8;9;10;11"` 与 `"12;13;14;15"`）。
> - K1/K3 跨进程核预算由环境变量 `SPERT_ARBITER`（默认 `strict`）协调仲裁；如遇到此前进程异常退出导致资源未及时回收，可使用 `spacemit-tcm-smi -i` 查看占用状态，必要时用 `spacemit-tcm-smi -c` 清理。

### Q: 如何检查算子是否回退 CPU 以及定位耗时热点？

> - 设置 `SPACEMIT_EP_DUMP_SUBGRAPHS=1` 导出 EP 接管的子图 ONNX，检查子图数量（通常越少越好）。
> - 使用 `bin/onnx_test_runner` 配合 `-C "session.disable_cpu_ep_fallback|1"` 可验证整图是否完全由 EP 执行。
> - 设置 `SPACEMIT_EP_DEBUG_PROFILE=profile_` 导出 `<prefix>_<timestamp>.json`，使用 [Perfetto](https://ui.perfetto.dev/) 打开查看逐算子执行时间线。

### Q: 动态形状模型频繁变化输入尺寸如何控制缓存占用？

> Default 后端会按输入形状签名缓存执行计划，默认最多保留 5 个签名（按 LRU 淘汰）。可通过 `SPACEMIT_SHAPE_BUCKET_SIZE`（正整数）按实际输入规格数量调节，内存紧张或形状单一时可设为 `1`。

---

## 精度问题

### Q: 量化模型通过 Python 或 `onnxruntime_perf_test` 运行时出现精度偏差？

> ORT 在图分区前默认可能运行 `WeightBiasQuantization` 优化，将 Conv / ConvTranspose / Gemm 的浮点偏置预先量化为 INT32，可能引入额外舍入误差甚至越界丢失偏置。
> - 使用 C++ 辅助函数 `spacemit::AppendSpacemiTEpToSessionOptions` 时会自动设置 `optimization.disable_specified_optimizers=WeightBiasQuantization`。
> - 直接使用 Python ORT API、`onnxruntime_perf_test` 或 `onnx_test_runner` 时，请务必在创建 Session 前显式配置该项（如需同时禁用其他优化器，用分号拼接在同一列表中）。

### Q: 含 `Gelu` 的浮点模型与 CPU 输出存在细微差异？

> 从 `2.1.0-a4` 起，Default 与 TileCompiler 对浮点 `Gelu`（`approximate="none"`）默认启用 QuickGelu 近似以提升性能。若业务对 `Gelu` 数值精度敏感，可设置 `SPACEMIT_EP_DISABLE_QUICK_GELU=1` 回退到精确 `GeluErf`。

### Q: 含 `Attention`、FP16 `DeformConv` 或量化后处理的模型如何切换更高精度模式？

> - `SPACEMIT_EP_DENSE_ACCURACY_LEVEL` 缺省为 `1`（将 FP32 `Attention`/`SwinAttention` 转 FP16 加速；FP16 `DeformConv` 采用 FP32 插值后写回 FP16 矩阵乘）。将其设为 `0` 可保持严格 FP32 Attention，并将 FP16 `DeformConv` 的输入和权重提升至 FP32 完成计算后再转回 FP16。
> - 如需关闭量化卷积/矩阵乘的 FP16 近似后处理，可设置 `SPACEMIT_EP_DISABLE_FLOAT16_EPILOGUE=1`。

### Q: 如何快速定位产生数值偏差的具体算子？

> 1. 使用 `bin/onnx_test_runner` 对比 `-e cpu` 与 `-e SpacemiTExecutionProvider`（支持 `-a` / `-t` 容差与 `--cosine 0.999` 余弦相似度阈值）。
> 2. 通过 `SPACEMIT_EP_DISABLE_OP_TYPE_FILTER`（如 `"Conv;LayerNormalization"`）或 `SPACEMIT_EP_DISABLE_OP_NAME_FILTER` 将可疑算子临时回退到 CPU，二分缩小范围。
> 3. 设置 `SPACEMIT_EP_DUMP_TENSORS=dump_dir` 导出各层输出张量，与 CPU 参考结果逐层核对。
