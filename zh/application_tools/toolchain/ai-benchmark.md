---
sidebar_position: 1
---

# AI Benchmark

## 推理框架分支与 CI 门禁

AI Benchmark 定义测试场景、性能基线和精度要求。模型仓库及 ONNX Runtime、llama.cpp 分支在持续集成（CI）中按同一套标准执行回归测试。

比较同一模型的性能时，需固定硬件、系统、线程数和量化版本。性能优化需通过精度回归测试，新的性能基线需经确认后才能采用。

## 模型性能数据

[2026 年 12 月 15 日的 AI Infra 测试报告](https://archive.spacemit.com/spacemit-ai/ai-infra/ai-infra-20261215.tar.gz)共收录 306 条结果，测试平台为 K3，系统为 Bianbu 4.0.9。

- [ONNX Runtime](../inference_frameworks/onnxruntime.md) 涵盖 121 个模型，每个模型分别在 4 线程和 8 线程下测试。
- [llama.cpp](../inference_frameworks/llama.cpp.md) 涵盖 64 个模型，按模型类型列出吞吐、耗时等指标。

引擎级基准测试见计算软件栈的 [ModelZoo](../../compute_stack/ai_compute_stack/modelzoo.md)。

## 评测脚本与使用示例

即将更新，敬请期待
