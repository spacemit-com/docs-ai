---
title: 软件栈总览
sidebar_label: 软件栈总览
sidebar_position: 1
---

# 软件栈总览

SpacemiT AI Infra 为 K 系列芯片上的智能体、机器人和 AI Computer 应用提供模型部署、推理和性能分析工具。应用可以直接调用 C++ 或 Python 接口，也可以通过 HTTP 或 WebSocket 访问设备上的模型服务。

## 按任务查找文档

| 任务 | 入口 |
| --- | --- |
| 了解应用、服务栈和推理引擎之间的关系 | [框架说明与分层图](architecture.md) |
| 在应用中集成本地推理 | [AI SDK（能力组件）](service_stack/ai-sdk.md) |
| 在单机上调用服务，或在多台设备之间分配请求 | [AI Gateway](service_stack/ai-gateway.md)、[Router](service_stack/router.md) |
| 选择模型、量化格式和依赖版本 | [AI SDK 模型库](service_stack/model-zoo.md) |
| 查询框架版本和模型实测结果 | [ONNX Runtime](inference_frameworks/onnxruntime.md)、[llama.cpp](inference_frameworks/llama.cpp.md) |
| 比较性能、定位耗时 | [AI Benchmark](toolchain/ai-benchmark.md)、[AI Profiler](toolchain/ai-profiler.md) |

## Bianbu 系统预装与版本对应

不同系统镜像的预装组件可能不同。先检查本机版本，再按需安装。下表列出常用软件包及其用途。

| 软件包 | 用途 |
| --- | --- |
| `spacemit-ai-gateway` | 提供 HTTP、WebSocket 接口（18790）和管理控制台（8326） |
| `llama.cpp-tools-spacemit` | 提供 `llama-server` 等推理工具，独立服务默认使用 8080 端口 |
| `spacemit-ort` | 提供 ONNX Runtime 推理库、头文件和 SpacemiT 执行提供程序（EP） |
| `spacemit-ollama-toolkit` | 在 Ollama 中部署量化模型 |
| `spacemit-ailab` | 在 K3 桌面使用 [AI Lab](../solutions/aicomputer_solution/demos/other/ailab.md) 体验模型 |
| `spacemit-asr` | 提供语音识别 Python 组件 |
| `spacemit-tcm-smi` | 查询和管理 TCM 资源 |

在 Bianbu 终端中查看已安装版本（`Installed`）和软件源候选版本（`Candidate`）。

```bash
apt-cache policy spacemit-ai-gateway llama.cpp-tools-spacemit spacemit-ort \
  spacemit-ollama-toolkit spacemit-ailab spacemit-asr spacemit-tcm-smi
```

## 安装与验证

以单机对话服务为例，安装网关和 llama.cpp 工具。在桌面环境中需要图形界面时，可另行安装 `spacemit-ailab`。

```bash
sudo apt update
sudo apt install spacemit-ai-gateway llama.cpp-tools-spacemit
systemctl is-active spacemit-ai-gateway
curl -fsS http://127.0.0.1:18790/healthz
```

服务状态为 `active` 且健康检查成功后，按 [AI Gateway 调用示例](service_stack/ai-gateway.md) 验证具体模型。健康检查只确认服务可访问，模型仍需单独配置。

## K3 性能数据

[2026 年 12 月 15 日的测试报告](https://archive.spacemit.com/spacemit-ai/ai-infra/ai-infra-20261215.tar.gz)基于 K3 和 Bianbu 4.0.9，包含 ONNX Runtime 的 242 条记录和 llama.cpp 的 64 条记录。复测时请记录实际安装的推理库版本、模型文件、量化格式和线程数。仅凭系统版本无法确定推理库版本。
