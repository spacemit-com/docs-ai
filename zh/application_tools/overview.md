---
title: 软件栈总览
sidebar_label: 软件栈总览
sidebar_position: 1
---

# 软件栈总览

## 一句话定位

SpacemiT AI Infra 为进迭时空 K 系列芯片提供智能体、机器人和 AI Computer 应用可调用的服务，并提供统一的性能评测与分析工具。

## 整体软件分层

![SpacemiT AI Infra 软件栈分层图。应用通过 L2 服务栈使用 L1 推理框架，工具链负责评测与分析。](../static/ai-infra-stack.svg)

## 本栏目包含什么

| 栏目 | 内容 |
| --- | --- |
| [统一服务底座](service_stack/index.md) | Router 选择设备，AI Gateway 管理请求和资源，AI SDK 提供本地接口。模型库和独立能力组件提供部署包及模型前后处理能力。 |
| [性能与评价体系](toolchain/index.md) | AI Benchmark 定义评测方法，AI Profiler 辅助定位耗时，Skills / MCP 介绍规划中的智能体调用流程。 |
| [推理框架 · 版本与性能](inference_frameworks/index.md) | 提供 [ONNX Runtime](inference_frameworks/onnxruntime.md) 和 [llama.cpp](inference_frameworks/llama.cpp.md) 的版本说明、下载方式和模型实测数据。 |
| [模型与成绩单](service_stack/model-zoo.md) | 介绍模型下载渠道、量化格式和部署依赖。[AI Benchmark](toolchain/ai-benchmark.md) 说明评测条件。K3 [测试报告](https://archive.spacemit.com/spacemit-ai/ai-infra/ai-infra-20261215.tar.gz)包含 ONNX Runtime 的 242 条记录和 llama.cpp 的 64 条记录。 |

## 快速入口

| 我想… | 去哪里 |
| --- | --- |
| 了解整体分层与各组件的职责 | [框架说明（架构与分层）](architecture.md) |
| 调用语音、视觉、对话或多模态模型 | [AI Gateway](service_stack/ai-gateway.md) · [AI SDK（能力组件）](service_stack/ai-sdk.md) |
| 查找模型部署包和运行依赖 | [AI SDK 模型库](service_stack/model-zoo.md) |
| 查看 K3 的实测性能 | [AI Benchmark](toolchain/ai-benchmark.md) |
| 在 Bianbu 上安装组件并运行示例 | [Bianbu 系统预装与版本对应](#bianbu-系统预装与版本对应) · [快速上手与常见问题](architecture.md#快速上手与常见问题) |

## Bianbu 系统预装与版本对应

### 预装 / apt 包清单

以下以 K3 的 Bianbu 系统为例。预装组件和可安装版本取决于系统镜像与软件源。可先按[预装组件与版本](#预装组件与版本发布时维护)检查本机环境。

| 包名 | 端口 / 服务 | 用途 |
| --- | --- | --- |
| `spacemit-ai-gateway` | 后端 18790，控制台 8326 | 提供 HTTP、WebSocket 接口和模型管理功能 |
| `llama.cpp-tools-spacemit` | `llama-server` 默认使用 8080 端口 | 提供 SpacemiT 优化版 llama.cpp 推理工具 |
| `spacemit-onnxruntime` / `python3-spacemit-ort` | 推理库 / Python 绑定 | 提供 ONNX Runtime、SpacemiT 执行提供程序（EP）和 Python 接口 |
| `spacemit-ollama-toolkit` | Ollama | 在 Ollama 中部署量化模型 |
| `spacemit-ailab` | 桌面应用 | 在 K3 桌面使用 [AI Lab](../solutions/aicomputer_solution/demos/other/ailab.md) 体验模型 |
| `spacemit-tcm` | TCM 运行环境 | 为使用 TCM 的推理任务提供运行支持 |

### 一键安装与验证

确认已配置对应的 Bianbu 软件源，且设备可访问网关安装时使用的 Python 包源。`spacemit-asr` 是网关安装的 Python 组件，`spacemit-tcm-smi` 是查询 TCM 资源的命令。

在 Bianbu 桌面环境中安装 AI Lab、网关和 llama.cpp 工具。仅需单机对话服务时，可省略 `spacemit-ailab`。

```bash
sudo apt update
sudo apt install spacemit-ailab spacemit-ai-gateway llama.cpp-tools-spacemit curl
systemctl is-active spacemit-ai-gateway
curl -fsS http://127.0.0.1:18790/healthz
```

服务状态为 `active` 且健康检查成功后，按 [AI Gateway 调用示例](service_stack/ai-gateway.md) 验证具体模型。健康检查只确认服务可访问，模型仍需单独配置。

### 预装组件与版本（发布时维护）

| 预装组件 | apt 包名 | 说明 |
| --- | --- | --- |
| AI Gateway | `spacemit-ai-gateway` | 服务端口和检查方法见 [AI Gateway](service_stack/ai-gateway.md)。 |
| AI Lab / Ollama 工具 | `spacemit-ailab`、`spacemit-ollama-toolkit` | 核对系统镜像中的已安装版本和软件源中的候选版本。 |
| 推理框架 | `spacemit-onnxruntime`、`python3-spacemit-ort`、`llama.cpp-tools-spacemit` | 版本说明与性能数据分别见 [ONNX Runtime](inference_frameworks/onnxruntime.md) 和 [llama.cpp](inference_frameworks/llama.cpp.md)。 |

在 Bianbu 终端中查看已安装版本（`Installed`）和软件源候选版本（`Candidate`）。

```bash
apt-cache policy spacemit-ai-gateway llama.cpp-tools-spacemit spacemit-onnxruntime \
  python3-spacemit-ort spacemit-ollama-toolkit spacemit-ailab spacemit-tcm
```

2026 年 12 月 15 日的 [K3 发布包](toolchain/ai-benchmark.md)面向 Bianbu 4.x，包含 ONNX Runtime 相关软件包 `2.0.8+20261215` 和 llama.cpp 工具 `0.2.6+20261215`。复测时请记录实际安装的版本、板型、模型文件、量化格式和线程数。
