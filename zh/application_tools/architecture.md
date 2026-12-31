---
sidebar_position: 2
---

# 框架说明（架构与分层）

## 整体软件架构

单机应用可直接调用 AI SDK，或经 AI Gateway 访问模型。多机部署时，Router 先选择设备，再由目标设备的 AI Gateway 管理模型和执行请求。

![SpacemiT AI Infra 软件栈分层图。应用通过 L2 服务栈使用 L1 推理框架，工具链负责评测与分析。](../static/ai-infra-stack.svg)

| 层次 | 职责 |
| --- | --- |
| 应用层 | 智能体、机器人和 AI Computer 应用准备输入，调用模型并处理结果。 |
| [服务栈（L2）](service_stack/index.md) | Router 选择设备，AI Gateway 管理请求和资源，AI SDK 提供本地接口。模型库提供部署包，独立能力组件处理音视频和模型输入输出。 |
| [计算软件栈（L1）](../compute_stack/index.md) | ONNX Runtime、SpacemiT EP 和 llama.cpp 执行模型推理，调用底层算子库和硬件加速能力。 |
| 系统和硬件 | 由 Bianbu、OpenHarmony 或 Buildroot 及 K 系列芯片提供运行环境。各组件支持的平台见对应文档。 |
| [工具链](toolchain/index.md) | AI Benchmark 定义评测方法，AI Profiler 定位性能瓶颈，Skills / MCP 用于智能体调用工具。 |

## Router 与 AI Gateway

| 场景 | [Router](service_stack/router.md) | [AI Gateway](service_stack/ai-gateway.md) |
| --- | --- | --- |
| 单机 | 无需启动 | 直接接收应用请求 |
| 多机 | 根据模型、设备状态和负载选择节点 | 处理本机 Router 转发的请求，分配资源并执行模型 |
| 服务端口 | 18780 | 后端 18790，控制台 8326 |

## 快速上手

1. 按照[软件栈总览](overview.md)中的步骤在 Bianbu 上安装组件，确认健康检查成功。
2. 在 [AI SDK 模型库](service_stack/model-zoo.md) 核对芯片、依赖和模型格式，按模型卡准备文件。在控制台确认模型可用并记下模型 ID。
3. 按 [AI Gateway 示例](service_stack/ai-gateway.md) 发送对话请求。使用 C++ 或 Python 在进程内集成时，可直接参阅 [AI SDK](service_stack/ai-sdk.md)。

## 常见问题

**同一台设备可以运行多个模型吗？**

网关可以管理多个模型服务实例。每个后端模型服务端口同一时间承载一个模型，多个实例需要不同端口和足够的内存。应用仍可通过网关的统一端口调用服务。

**模型能运行，但响应慢，从哪里开始排查？**

先在 [AI Benchmark](toolchain/ai-benchmark.md) 中核对输入规模、量化格式和线程数，再用 [AI Profiler](toolchain/ai-profiler.md) 区分排队、加载、预处理和推理耗时。

**为什么引擎基准与应用耗时不同？**

计算软件栈的 [ModelZoo](../compute_stack/ai_compute_stack/modelzoo.md) 使用 `onnxruntime_perf_test` 或 `llama-bench` 测量引擎性能。应用还可能执行图像预处理、音频编码和结果解码。比较时应使用相同的计时起点和终点。
