---
sidebar_position: 4
---

# AI SDK 模型库（SpacemiT Model Zoo）

AI SDK 模型库提供可部署的模型、量化变体、依赖说明和运行示例。选择模型时，先确认任务和芯片，再核对模型卡中的推理框架版本、量化格式、许可证和运行命令。

## 获取模型

| 渠道 | 内容 |
| --- | --- |
| [Hugging Face · SpacemiT](https://huggingface.co/SpacemiT) | 模型卡、部署包及运行示例 |
| [SpacemiT 归档站](https://archive.spacemit.com/spacemit-ai/) | 发布包、性能报告、[语言模型](https://archive.spacemit.com/spacemit-ai/model_zoo/llm/)和[多模态模型](https://archive.spacemit.com/spacemit-ai/model_zoo/vlm/) |
| GitHub | [视觉](https://github.com/spacemit-com/model-zoo-vision)、[语音识别](https://github.com/spacemit-com/model-zoo-asr)、[语音合成](https://github.com/spacemit-com/model-zoo-tts)等组件代码与配置 |
| [魔搭 ModelScope](https://modelscope.cn/organization/SpacemiT) | 国内镜像处于规划阶段。下载前请核对实际发布的文件和版本。 |

## 按任务选择部署包

下表列出 SpacemiT 在 Hugging Face 上的 10 个部署包。同一系列的不同参数规模分别计数。

| 任务 | 模型 | 部署时需要核对的内容 |
| --- | --- | --- |
| 图文生成 | Qwen3.5-0.8B、Qwen3.5-2B、Qwen3.5-4B | GGUF 文本解码模型和配套 ONNX 视觉编码器 |
| 图文生成 | Qwen3-VL-30B-A3B | Q4_1 GGUF 和 `qwen3_vl_vision.onnx` |
| 图像描述 | FastVLM-0.5B | 对应部署包使用 ONNX Runtime 2.0.6 和 llama.cpp v0.1.7 |
| OCR 与图文理解 | PaddleOCR-VL0.9B | 图片预处理、提示模板和模型配置 |
| 语音合成 | Qwen3-TTS-0.6B | 文本输入、音色和输出音频配置 |
| 语音识别 | Qwen3-ASR-0.6B | 输入音频格式及量化变体 |
| 文本分类与决策 | Laya-Multilingual-Pilot-322M | 标签、输入格式和本地推理配置 |
| 视频分类 | V-JEPA2-ViT-L-SSv2 | 视频采样方式和输入规格 |

更多向量化、重排序、意图识别、目标检测、跟踪和机器人推理示例见 [AI SDK](ai-sdk.md)。

## 部署前检查

1. **核对文件。** 根据模型卡和文件清单（manifest）区分本地已有、可下载和缺失的文件。对已下载文件核对摘要。缺少必要文件时先补齐依赖。
2. **匹配格式。** GGUF 常见量化格式包括 `Q4_0`、`Q4_1`、`Q4_K_M`、`Q2_K` 和 `Q3_K`。ONNX 模型常见数据类型为 FP32、FP16 和 INT8，INT8 还需区分静态与动态量化。
3. **匹配前后处理。** 对照模型卡核对输入归一化、分词器、输出解码和 [ai-prepost](components.md) 版本。多模态模型需要配套的视觉编码器与文本解码器。
4. **验证结果。** 用模型卡提供的输入和命令运行一次，再通过 [AI Gateway](ai-gateway.md) 或 SDK 接入应用。

## 查询性能

[ONNX Runtime](../inference_frameworks/onnxruntime.md) 列出模型输入规格、加载时间、推理时间和吞吐量。[llama.cpp](../inference_frameworks/llama.cpp.md) 按任务给出预填充、生成、首个 token 延迟或实时率。比较前请确认模型变体、输入和线程数一致。引擎级基准见计算软件栈的 [ModelZoo](../../compute_stack/ai_compute_stack/modelzoo.md)。
