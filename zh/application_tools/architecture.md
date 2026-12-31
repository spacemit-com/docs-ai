---
sidebar_position: 2
---

# 框架说明（架构与分层）

## 软件分层

- **服务栈（L2）** 包含 AI Gateway、Router、AI SDK（能力组件）、AI SDK 模型库和独立能力组件。应用可以直接调用 [AI SDK](service_stack/ai-sdk.md)，也可以通过 [AI Gateway](service_stack/ai-gateway.md) 访问服务。
- **推理框架（L1）** 为上层组件执行模型推理。[ONNX Runtime](inference_frameworks/onnxruntime.md) 和 [llama.cpp](inference_frameworks/llama.cpp.md) 各自维护版本说明、下载入口和模型性能数据。

[AI Infra 工具链](toolchain/index.md) 支持跨层评测和性能分析。模型与推理框架分支的回归测试标准见 [AI Benchmark](toolchain/ai-benchmark.md)。

## 快速上手与常见问题

即将更新，敬请期待
