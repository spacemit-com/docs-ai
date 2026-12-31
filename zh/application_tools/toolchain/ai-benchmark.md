---
sidebar_position: 1
---

# AI Benchmark

AI Benchmark 用于比较模型在相同条件下的性能。先按任务选取指标，再核对硬件、软件、模型变体和输入规模。排查性能下降时，可进一步查看 [AI Profiler](ai-profiler.md) 的时间线。

## K3 模型测试结果

[2026 年 12 月 15 日的 AI Infra 发布包](https://archive.spacemit.com/spacemit-ai/ai-infra/ai-infra-20261215.tar.gz)包含 K3、Bianbu 4.0.9 环境下的详细测试报告。两份报告共有 306 条记录。表中的破折号表示报告未给出有效数值。

| 框架与完整数据 | 测试范围 | 记录数 |
| --- | --- | ---: |
| [ONNX Runtime · 4 线程](../inference_frameworks/onnxruntime.md#4-线程) | 视觉 109、语音识别 3、语音合成 7、交付用例 2 | 121 |
| [ONNX Runtime · 8 线程](../inference_frameworks/onnxruntime.md#8-线程) | 和 4 线程相同的模型与任务 | 121 |
| [llama.cpp](../inference_frameworks/llama.cpp.md#完整性能数据) | LLM 32、VLM 13、ASR 5、TTS 2、Embed 7、Rerank 2、Intent 1、VL Embed 1、VL Rerank 1 | 64 |

## 如何读表

| 指标 | 含义 | 比较条件 |
| --- | --- | --- |
| 加载、推理（ms） | 加载模型和执行推理的耗时分别记录 | 固定模型文件、输入规格、数据类型和线程数 |
| `pp`、`tg`（token/s） | 预填充和生成阶段每秒处理的 token 数 | 核对提示长度、生成长度和量化格式 |
| 服务端 TTFT（s） | 服务端生成首个 token 前的等待时间 | 固定提示内容、图像尺寸或音频长度 |
| 耗时（s） | 从输入开始处理到完整输出的实际时间 | 核对是否包含预处理、编码和解码 |
| 实时率 RTF | 处理耗时除以音频时长，ASR 使用输入时长，TTS 使用输出时长 | 小于 1 表示处理耗时短于音频时长 |
| 吞吐、帧率 | 单位时间内的帧数、调用次数、图片对数或题数 | 只比较单位相同的任务 |

## 如何比较两组结果

**线程数对推理耗时的影响。** `yolov8n.q` 在相同输入下的推理耗时从 4 线程的 14.0696 ms 降至 8 线程的 10.1112 ms，而 `genderage.q` 从 0.5315 ms 变为 0.5486 ms。增加线程前应先在目标模型上测量收益。

**上下文长度对生成速度的影响。** 使用 8 线程运行 `Qwen3-0.6B-Q4_0` 时，1k 提示下的生成吞吐为 34.64 token/s，10k 提示下为 13.01 token/s。比较两个框架版本时，应选取相同提示长度下的结果。

## 评测层次

| 层次 | 用途 |
| --- | --- |
| 算子（Micro） | 确认单个算子的性能上限和版本变化 |
| 子图（Subgraph） | 分析算子融合、执行提供程序分配和内存访问开销 |
| 应用（Application） | 比较真实任务中的延迟和吞吐，覆盖不同批量、并行模型和上下文长度 |

单独评估推理引擎时，可参考计算软件栈的 [ModelZoo](../../compute_stack/ai_compute_stack/modelzoo.md) 和 [SpacemiT EP 在线跑分看板](https://spacemit-com.github.io/spacemit-ep-benchmark/)。引擎测试使用 `onnxruntime_perf_test` 或 `llama-bench`，计时范围与应用端到端耗时不同。

## 复测与回归检查

1. 下载详细报告，选定一条记录，记下模型文件名、量化方式、线程数、输入规格和目标指标。
2. 核对系统和推理包版本，按[模型卡](../service_stack/model-zoo.md)准备模型及前后处理依赖。使用 [AI SDK 示例](../service_stack/ai-sdk.md) 验证输出。
3. 固定输入和运行配置，每次只改变一个条件。记录原始耗时、输出规模和结果精度。对比版本时保留基线与候选版本的原始记录。
4. 若出现性能下降，用相同输入采集时间线，区分等待、模型加载和推理耗时。

模型仓库与 ONNX Runtime、llama.cpp 分支在持续集成（CI）中使用相同的评测场景和判据。性能优化需先通过精度回归检查，确认后再更新基线。
