# 进迭时空 RISC-V AI 计算平台

[English](README.md) · **简体中文** · [中文文档目录](zh/index.md)

本仓库收录进迭时空 K 系列 RISC-V 处理器的 AI 开发文档，涵盖 AI Robot 和 AI Computer 解决方案、应用软件栈、计算软件栈及底层计算架构。

## 快速上手

| 目标 | 推荐入口 |
| --- | --- |
| 在 K3 上体验模型 | 在本地开发板上运行 [SpacemiT AI Lab](zh/solutions/aicomputer_solution/demos/other/ailab.md)，或通过浏览器申请云端 K3 实例。 |
| 部署目标检测模型 | 按 [YOLOv8n 快速入门指南](zh/compute_stack/ai_compute_stack/quick_start.md)导出和量化模型，测试推理性能，再通过 C++ 或 Python 调用。 |
| 运行本地大语言模型 | 按 [llama.cpp 使用指南](zh/compute_stack/ai_compute_stack/llama.cpp.md)下载 GGUF 模型，用 `llama-cli` 验证对话，再用 `llama-server` 启动服务。 |
| 为应用接入视觉、语音或对话能力 | 使用 [AI SDK](zh/application_tools/service_stack/ai-sdk.md) 在本地调用，或通过 [AI Gateway](zh/application_tools/service_stack/ai-gateway.md) 使用 HTTP 和 WebSocket 接口。 |
| 查询模型性能 | 在 [AI Benchmark](zh/application_tools/toolchain/ai-benchmark.md) 查看 K3 测试结果和复测条件，在 [ModelZoo](zh/compute_stack/ai_compute_stack/modelzoo.md) 查阅引擎基准和测试方法。 |

## 平台架构

[平台简介](zh/intro/root_overview.md)介绍了从应用到芯片的各层组件。以目标检测为例，应用通过 AI SDK 对图像进行预处理，ONNX Runtime 调用 SpacemiT 执行提供程序（EP）加速推理，最后由后处理组件将检测框映射回原图。

![进迭时空 AI 平台架构，包含应用、SDK、模型服务、推理框架、操作系统和 RISC-V AI CPU](zh/static/ai-structure.png)

## 文档导航

### 1. [解决方案](zh/solutions/index.md)

- [AI Robot](zh/solutions/airobot_solution_list.md) 面向 ROS 与机器人应用，涵盖视觉感知、语音交互和运动控制。
- [AI Computer](zh/solutions/aicomputer_solution/index.md) 提供 Bianbu Agentic、边缘视觉智能、语音智能、本地知识库、AI NAS 和数字人等[解决方案](zh/solutions/aicomputer_solution/solutions/index.md)，以及 AI Agent、AI Lab 等[应用 Demo](zh/solutions/aicomputer_solution/demos/index.md)。

### 2. [应用软件栈](zh/application_tools/index.md)

从[软件栈总览](zh/application_tools/overview.md)了解 Bianbu 预装组件和安装方法，再通过[框架说明](zh/application_tools/architecture.md)了解应用、服务栈与推理框架的调用关系。

| 模块 | 主要内容 |
| --- | --- |
| [AI Service Stack · 服务栈](zh/application_tools/service_stack/index.md) | [AI Gateway](zh/application_tools/service_stack/ai-gateway.md) 管理单机模型服务，[Router](zh/application_tools/service_stack/router.md) 负责集群选路。[AI SDK](zh/application_tools/service_stack/ai-sdk.md)、[模型库](zh/application_tools/service_stack/model-zoo.md)和[独立能力组件](zh/application_tools/service_stack/components.md)提供开发接口、模型文件和通用处理能力。 |
| [AI Infra Toolchain · 工具链](zh/application_tools/toolchain/index.md) | 用 [AI Benchmark](zh/application_tools/toolchain/ai-benchmark.md) 核对评测条件，用 [AI Profiler](zh/application_tools/toolchain/ai-profiler.md) 定位耗时，了解 [Skills / MCP](zh/application_tools/toolchain/skills-mcp.md) 规划中的智能体调用流程。 |
| [推理框架 · 版本与性能](zh/application_tools/inference_frameworks/index.md) | 查阅 [ONNX Runtime](zh/application_tools/inference_frameworks/onnxruntime.md) 和 [llama.cpp](zh/application_tools/inference_frameworks/llama.cpp.md) 的发布说明、安装包和 K3 模型实测数据。 |

### 3. [计算软件栈](zh/compute_stack/index.md)

- [AI 计算软件栈概述](zh/compute_stack/ai_compute_stack.md)介绍推理引擎、量化工具与部署方式。
- [AI 计算软件栈列表](zh/compute_stack/ai_compute_stack/index.md)按工具和框架组织文档。
  - 部署 ONNX 模型时，可参考 [SpacemiT EP 与 EPC 部署指南](zh/compute_stack/ai_compute_stack/onnxruntime.md)、[加速算子清单](zh/compute_stack/ai_compute_stack/onnxruntime_ep_ops.md)和[常见问题](zh/compute_stack/ai_compute_stack/onnxruntime_ep_faq.md)。
  - 使用 [XSlim](zh/compute_stack/ai_compute_stack/xslim.md) 量化模型，使用 [llama.cpp](zh/compute_stack/ai_compute_stack/llama.cpp.md) 运行大语言模型，或用 [Triton](zh/compute_stack/ai_compute_stack/triton.md) 开发算子。[vLLM](zh/compute_stack/ai_compute_stack/vllm.md) 仍在适配中。
- [计算机视觉库](zh/compute_stack/cv_library.md)和[其他数学库](zh/compute_stack/math_library.md)介绍基础库的编译与性能优化。

### 4. [计算架构](zh/architecture/index.md)

通过[设计理念](zh/architecture/concept.md)了解 AI CPU 如何协同执行标量、向量和矩阵运算。开发底层算子时，可查阅 [Matrix 扩展指令集](zh/architecture/instruction.md)和[进迭时空 AI 矩阵扩展指令集](zh/architecture/ime_extension.md)中的编程模型、数据布局与指令编码。
