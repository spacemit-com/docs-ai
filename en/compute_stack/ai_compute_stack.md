sidebar_position: 1

# AI Compute Software Stack

## Software Stack Architecture

![AI Software Stack](./images/ai_compute_stack.png)s

## Multi-Level Delivery

The SpacemiT AI compute software stack provides **multi-level deliverables** to address the diverse needs of different users across the AI ecosystem.

### End-to-End Model Inference

- [SpacemiT-EP (ONNX Runtime / EPC)](./ai_compute_stack/onnxruntime.md)
  > SpacemiT-EP accelerates inference on SpacemiT K1 and K3 devices running Linux or OpenHarmony. It integrates with ONNX Runtime through the standard `SpacemiTExecutionProvider` plugin interface (Default Eager) and supports offline compilation into EPC bundles for standalone deployment (EPC AOT).

- [XSlim](./ai_compute_stack/xslim.md)  
  > A model quantization and compression toolchain that supports multiple quantization formats and tuning strategies.

- [Llama.cpp](./ai_compute_stack/llama.cpp.md)  
  > A lightweight large-model inference engine that is fully open-source and kept in sync with the upstream community.

- [vLLM](./ai_compute_stack/vllm.md)  
  > A popular high-performance framework for large language model inference and serving, supporting native deployment of LLMs.

### AI Operator Acceleration Libraries

> TBD

### AI Programming Languages

- [Triton](./ai_compute_stack/triton.md)  
  > Provides a high-performance AI operator programming experience with a Python-based interface.

### Examples

- [QuickStart](./ai_compute_stack/quick_start.md)
- [ModelZoo](./ai_compute_stack/modelzoo.md)
