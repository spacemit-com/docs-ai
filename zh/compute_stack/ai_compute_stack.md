sidebar_position: 1

# AI 计算软件栈

## 软件栈框架

![AI软件栈图](./images/ai_compute_stack.png)

## 多层级交付

进迭时空AI计算软件栈提供多层级交付产物，以满足AI生态上的多类用户多样化的需求

### 端到端模型推理

* [SpacemiT-EP（ONNX Runtime / EPC）](./ai_compute_stack/onnxruntime.md)
  > 面向 SpacemiT K1/K3 的推理加速引擎，通过标准插件接口 `SpacemiTExecutionProvider` 接入 ONNX Runtime（Default Eager），同时支持离线编译为 EPC bundle 独立部署（EPC AOT），覆盖 Linux 与 OpenHarmony 系统

* [XSlim](./ai_compute_stack/xslim.md)
  > 模型量化精简工具链，支持多种量化格式与量化调优策略

* [Llama.cpp](./ai_compute_stack/llama.cpp.md)
  > 轻量大模型推理引擎，完全开源并同步社区

* [vLLM](./ai_compute_stack/vllm.md)
  > 热门的高性能大语言模型推理与服务框架，支持原生部署大模型

### AI算子加速库

* TBD

### AI编程语言

* [Triton](./ai_compute_stack/triton.md)
  > 提供Python交互的高性能AI算子编程体验

### 示例

* [QuickStart](./ai_compute_stack/quick_start.md)
* [ModelZoo](./ai_compute_stack/modelzoo.md)
