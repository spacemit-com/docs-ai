---
sidebar_position: 2
---

# 框架说明（架构与分层）

## 整体软件架构

![SpacemiT AI Infra 软件栈分层图。应用通过 L2 服务栈使用 L1 推理框架，工具链负责评测与分析。](../static/ai-infra-stack.svg)

## 层次说明

| 层次 | 归属 | 内容与职责 |
| --- | --- | --- |
| 应用层 | 上层应用 | 智能体、机器人和 AI Computer 应用准备输入，调用模型并处理结果。 |
| [L2 · AI Service Stack](service_stack/index.md) | AI Infra | Router 选择设备，AI Gateway 管理请求和资源，AI SDK 提供本地接口。模型库提供部署包，独立能力组件处理音视频和模型输入输出。 |
| [AI Infra Toolchain](toolchain/index.md) | AI Infra | AI Benchmark 定义评测方法，AI Profiler 辅助定位性能瓶颈，Skills / MCP 介绍规划中的智能体调用流程。 |
| [L1 · Compute Software Stack](../compute_stack/index.md) | 计算软件栈 | ONNX Runtime、SpacemiT EP 和 llama.cpp 执行模型推理，调用底层算子库和硬件加速能力。 |
| 系统层 / 芯片 | 运行环境 | Bianbu、OpenHarmony 或 Buildroot 及 K 系列芯片提供运行环境。各组件支持的平台见对应文档。下文的 apt 安装步骤适用于 Bianbu。 |

## Router 与 AI Gateway 的职责边界

| 维度 | [Router](service_stack/router.md) | [AI Gateway](service_stack/ai-gateway.md) |
| --- | --- | --- |
| 角色 | 同一节点可按请求承担入口（Host）或执行节点（Owner）的角色。 | 集群模式下只接收本机 Router 转发的请求。 |
| 作用范围 | 在多机集群中维护成员与信任关系，按能力筛选设备，再根据负载选择目标节点并转发请求。 | 在单台设备上检查权限和并发限制，分配资源，管理模型并返回执行结果。 |
| 服务端口 | 独立进程，默认使用 18780。 | HTTP / WebSocket 后端使用 18790，控制台使用 8326。 |
| 单机模式 | 无需启动。 | 直接接收应用请求。 |

上述集群流程适用于启用 Router 的部署。若各层均记录了同一请求 ID，可用该 ID 对照 Router、AI Gateway、AI SDK 和推理进程的日志，定位选路、等待或执行阶段的耗时。

## 与计算软件栈 ModelZoo 的分工（回答「性能数据放哪」）

| 维度 | 计算软件栈 · [ModelZoo](../compute_stack/ai_compute_stack/modelzoo.md) | 应用软件栈 · [AI Benchmark](toolchain/ai-benchmark.md) |
| --- | --- | --- |
| 层次 | 引擎与算子基准 | 按发布批次汇总模型测试结果 |
| 回答的问题 | 引擎在特定配置下的延迟和吞吐如何？ | 该批次测试了哪些模型、使用了什么输入和配置？ |
| 测试方法 | `onnxruntime_perf_test`、`llama-bench` 等 | ONNX Runtime 记录模型加载与推理时间。llama.cpp 按任务使用 `llama-server`、`llama-bench` 或 `llama-tts`。 |
| 核心指标 | 单帧延迟、预填充和生成吞吐量 | 加载与推理耗时、吞吐量、首个 token 延迟（TTFT）、实时率（RTF）和帧率 |
| 数据源 | [SpacemiT EP 在线跑分看板](https://spacemit-com.github.io/spacemit-ep-benchmark/) | [AI Infra 测试报告与发布包](https://archive.spacemit.com/spacemit-ai/ai-infra/ai-infra-20261215.tar.gz) |

K3 的 306 条记录分别见 [ONNX Runtime](inference_frameworks/onnxruntime.md) 和 [llama.cpp](inference_frameworks/llama.cpp.md)。模型推理时间不能直接代表应用端到端延迟。评估应用时，还需按实际调用路径测量排队、数据传输和前后处理时间。

## 快速上手与常见问题

### 三步跑通

1. **安装组件。** 在 K3 的 Bianbu 系统上安装网关和 llama.cpp 工具。软件源要求和预装组件见[软件栈总览](overview.md#bianbu-系统预装与版本对应)。

   ```bash
   sudo apt update
   sudo apt install spacemit-ai-gateway llama.cpp-tools-spacemit curl
   ```

2. **下载模型。** 在设备浏览器中打开 `http://127.0.0.1:8326/console/`，在 LLM 模型列表中选择 `qwen3-0.6b-q4_0` 并下载。若从另一台电脑访问，请把 `127.0.0.1` 换成设备 IP。等待模型状态变为 `downloaded` 或 `loaded`。也可按 [AI Gateway](service_stack/ai-gateway.md) 中的命令检查下载进度。

3. **调用统一入口。** 在设备终端中检查网关状态，再发送对话请求。若选择了其他模型，请将 `model` 替换为对应 ID。首次调用可能需要加载模型。

   ```bash
   curl -fsS http://127.0.0.1:18790/healthz
   curl -fsS http://127.0.0.1:18790/v1/chat/completions \
     -H 'Content-Type: application/json' \
     -d '{"model":"qwen3-0.6b-q4_0","messages":[{"role":"user","content":"你好"}],"stream":false}'
   ```

### 常见问题

| 问题 | 回答 |
| --- | --- |
| AI Infra 和 AI SDK 是什么关系？ | AI Infra 包含服务栈和工具链。[AI SDK](service_stack/ai-sdk.md) 提供 C++ 和 Python 本地接口，通过 HTTP 或 WebSocket 调用时可使用 [AI Gateway](service_stack/ai-gateway.md)。 |
| 单机用不用开 Router？ | 不用。需要在多台设备之间分配请求时再启动 Router。 |
| 为什么工具链和性能 CI 不放一起？ | AI Benchmark 定义场景、基线和判据，AI Profiler 分析性能变化。模型仓库和推理框架分支在各自的 CI 中执行回归测试。 |
| 模型从哪下、怎么知道能不能跑？ | 在网关中下载预设模型，或通过 [AI SDK 模型库](service_stack/model-zoo.md) 中的归档站和模型主页获取部署包。检查模型卡中的芯片、格式和依赖版本，并按文件清单确认本地已有、可下载或缺失的文件。 |
| 同一端口能同时跑多个模型吗？ | 应用可通过网关的 18790 端口指定不同模型。网关管理的本地推理实例各自使用独立端口。能否同时加载还取决于可用内存和后端配置。 |
| 性能数字怎么复现？ | 按 [AI Benchmark](toolchain/ai-benchmark.md) 核对 K3 板型、系统和推理库版本、线程数、量化格式及输入规模。结果差异较大时，用 [AI Profiler](toolchain/ai-profiler.md) 检查各阶段耗时。 |
