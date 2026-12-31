---
sidebar_position: 3
---

# Skills / MCP

Skills 将模型下载、部署和评测组织为智能体可以执行的任务。MCP（Model Context Protocol）用于向智能体客户端描述可用工具、输入参数和返回结果。

以下为规划中的调用流程。具体工具名、安装方式和参数以发布版本为准。

## 任务与输入输出

| 任务 | 输入 | 预期结果 |
| --- | --- | --- |
| 下载与预检 | [模型库](../service_stack/model-zoo.md)中的模型 ID、量化变体、设备信息和文件清单 | 列出本地已有、可下载和缺失的文件，并核对文件摘要与依赖 |
| 部署 | 已校验的模型、运行配置和核绑定要求 | [AI Gateway](../service_stack/ai-gateway.md) 的加载结果、模型 ID 和可用状态 |
| 评测 | 已加载模型、测试输入与线程配置 | [AI Benchmark](ai-benchmark.md) 的性能结果和复测条件 |
| 性能分析 | 基线结果、待比较的结果与请求事件 | [AI Profiler](ai-profiler.md) 的时间线和耗时变化 |

## 示例：比较同一模型的两种线程配置

以 K3 上的 `yolov8n.q` 为例，先核对模型文件、静态 INT8 量化和 `1×3×640×640` 输入规格。在同一块板上固定系统版本、频率、模型和输入，分别以 4 线程和 8 线程运行，记录加载耗时、推理耗时和吞吐量。

[ONNX Runtime 性能表](../inference_frameworks/onnxruntime.md)中的 4 线程和 8 线程数据来自不同板型。对照时请先核对板型和测试配置，再比较同板两次执行的时间线。没有安装对应工具时，也可以按上述步骤手动复测。

智能体运行环境见 [Bianbu Agentic](../../solutions/aicomputer_solution/solutions/bianbu_agentic/index.md)，模型优化与量化见 [XSlim](../../compute_stack/ai_compute_stack/xslim.md)。
