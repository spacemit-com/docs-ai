---
sidebar_position: 4
---

# AI SDK 模型库（SpacemiT Model Zoo）

AI SDK 模型库提供可部署的模型、量化变体、依赖说明和运行示例。选择模型时，先确认任务和芯片，再核对模型卡中的推理框架版本、量化格式、许可证和运行命令。

## 获取模型

| 渠道 | 内容 |
| --- | --- |
| [Hugging Face · SpacemiT](https://huggingface.co/SpacemiT) | 查阅已发布的模型卡和部署说明。如无法访问，可从归档站获取对应模型 |
| [SpacemiT 归档站](https://archive.spacemit.com/spacemit-ai/) | 发布包、性能报告、[语言模型](https://archive.spacemit.com/spacemit-ai/model_zoo/llm/)、[多模态模型](https://archive.spacemit.com/spacemit-ai/model_zoo/vlm/)、[语音识别](https://archive.spacemit.com/spacemit-ai/model_zoo/asr/)和[语音合成](https://archive.spacemit.com/spacemit-ai/model_zoo/tts/)模型 |
| GitHub | [视觉](https://github.com/spacemit-com/model-zoo-vision)、[语音识别](https://github.com/spacemit-com/model-zoo-asr)、[语音合成](https://github.com/spacemit-com/model-zoo-tts)等组件代码与配置 |
| [魔搭 ModelScope](https://modelscope.cn/organization/SpacemiT) | 国内镜像处于规划阶段。下载前请核对实际发布的文件和版本。 |

## 按任务选择部署包

下表列出各类任务的模型示例。不同渠道提供的变体和文件名可能不同，下载前请对照对应版本的部署说明。

| 任务 | 模型 | 部署时需要核对的内容 |
| --- | --- | --- |
| 图文生成 | Qwen3.5-0.8B、Qwen3.5-2B、Qwen3.5-4B | GGUF 文本解码模型和配套 ONNX 视觉编码器 |
| 图文生成 | Qwen3-VL-30B-A3B | Q4_1 GGUF 和 `qwen3_vl_vision.onnx` |
| 图像描述 | FastVLM-0.5B | 核对 FastVLM-MM 的文本模型、视觉编码器及配置文件，见 [VLM 示例](ai-sdk.md#38-vlm) |
| OCR 与图文理解 | PaddleOCR-VL0.9B | 图片预处理、提示模板和模型配置 |
| 语音合成 | Qwen3-TTS-0.6B | 文本输入、音色和输出音频配置 |
| 语音识别 | Qwen3-ASR-0.6B | 输入音频格式及量化变体 |
| 文本分类与决策 | Laya-Multilingual-Pilot-322M | 标签、输入格式和本地推理配置 |
| 视频分类 | V-JEPA2-ViT-L-SSv2 | 视频采样方式和输入规格 |

目标检测、跟踪和机器人策略推理见 [AI SDK](ai-sdk.md)。向量化和重排序接口见 [AI Gateway README](https://github.com/spacemit-com/ai-gateway/blob/main/README.md)。意图识别的测试结果见 [llama.cpp](../inference_frameworks/llama.cpp.md#完整性能数据)。

## 部署前检查

1. **核对文件。** 按模型卡或组件说明检查所需文件。若提供文件清单（manifest）和校验值，逐项核对文件名和摘要，补齐缺失文件。
2. **匹配格式。** GGUF 常见量化格式包括 `Q4_0`、`Q4_1`、`Q4_K_M`、`Q2_K` 和 `Q3_K`。ONNX 模型常见数据类型为 FP32、FP16 和 INT8，INT8 还需区分静态与动态量化。
3. **匹配前后处理。** 对照模型卡核对输入归一化、分词器、输出解码和 [ai-prepost](components.md) 版本。图文生成模型需核对视觉编码器与文本解码器是否匹配，语音模型则需核对采样率和音频特征配置。
4. **验证结果。** 用模型卡或组件示例提供的输入和命令运行一次，再通过 [AI Gateway](ai-gateway.md) 或 SDK 接入应用。

## 查询性能

[ONNX Runtime](../inference_frameworks/onnxruntime.md) 列出模型输入规格、加载时间、推理时间和吞吐量。[llama.cpp](../inference_frameworks/llama.cpp.md) 按任务给出预填充、生成、首个 token 延迟或实时率。比较前请确认板型、软件版本、模型变体、输入和线程数一致。引擎级基准见计算软件栈的 [ModelZoo](../../compute_stack/ai_compute_stack/modelzoo.md)。
