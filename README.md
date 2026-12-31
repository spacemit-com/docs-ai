# SpacemiT RISC-V AI Computing Platform

**English** · [简体中文](README_zh.md) · [English documentation index](en/index.md)

This repository documents AI development on SpacemiT K-series RISC-V processors. It covers AI Robot and AI Computer solutions, the application and compute software stacks, and the underlying processor architecture.

## Get started

| Goal | Where to start |
| --- | --- |
| Try a model on K3 | Run [SpacemiT AI Lab](en/solutions/aicomputer_solution/demos/other/ailab.md) on a local board or request a cloud K3 instance in your browser. |
| Deploy an object detector | Follow the [YOLOv8n quick start](en/compute_stack/ai_compute_stack/quick_start.md) to export and quantize a model, benchmark it, and run it from C++ or Python. |
| Run a local language model | Use the [llama.cpp guide](en/compute_stack/ai_compute_stack/llama.cpp.md) to download a GGUF model, test it with `llama-cli`, and serve it with `llama-server`. |
| Add vision, speech, or chat to an app | Call the [AI SDK](en/application_tools/ai-sdk.md) locally or use [AI Gateway (Chinese)](zh/application_tools/service_stack/ai-gateway.md) over HTTP or WebSocket. |
| Check model performance | See [AI Benchmark (Chinese)](zh/application_tools/toolchain/ai-benchmark.md) for K3 results and test conditions, and [ModelZoo](en/compute_stack/ai_compute_stack/modelzoo.md) for engine benchmarks and test methods. |

## Platform architecture

The [platform overview](en/intro/root_overview.md) explains how applications use the software stack and hardware. In an object detection pipeline, the AI SDK prepares the image, ONNX Runtime uses the SpacemiT Execution Provider (EP) to accelerate inference, and the postprocessing component maps the bounding boxes back to the original image.

![SpacemiT AI platform showing applications, SDKs, model services, inference engines, operating systems, and the RISC-V AI CPU](en/static/ai-structure.png)

## Documentation map

### 1. [Solutions](en/solutions/index.md)

- [AI Robot](en/solutions/airobot_solution_list.md) covers visual perception, speech interaction, and motion control for ROS and robotics applications.
- [AI Computer](en/solutions/aicomputer_solution/index.md) includes [solutions](en/solutions/aicomputer_solution/solutions/index.md) for Bianbu Agentic, edge vision, speech, local knowledge bases, AI NAS, and digital humans, along with [application demos](en/solutions/aicomputer_solution/demos/index.md) for AI agents and AI Lab.

### 2. [Application software stack](en/application_tools/index.md)

The guides below are in Chinese except for the AI SDK guide, which is available in English.

Start with the [stack overview](zh/application_tools/overview.md) to check preinstalled Bianbu components and installation steps. The [architecture guide](zh/application_tools/architecture.md) explains how applications call the service stack and inference frameworks.

| Module | Topics |
| --- | --- |
| [AI Service Stack](zh/application_tools/service_stack/index.md) | [AI Gateway](zh/application_tools/service_stack/ai-gateway.md) manages model services on one device. [Router](zh/application_tools/service_stack/router.md) routes requests across a cluster. The [AI SDK](en/application_tools/ai-sdk.md), [Model Zoo](zh/application_tools/service_stack/model-zoo.md), and [standalone components](zh/application_tools/service_stack/components.md) provide APIs, model files, and shared processing functions. |
| [AI Infra Toolchain](zh/application_tools/toolchain/index.md) | Check test conditions with [AI Benchmark](zh/application_tools/toolchain/ai-benchmark.md), locate bottlenecks with [AI Profiler](zh/application_tools/toolchain/ai-profiler.md), and explore planned agent workflows in [Skills / MCP](zh/application_tools/toolchain/skills-mcp.md). |
| [Inference frameworks · Versions and performance](zh/application_tools/inference_frameworks/index.md) | Find release notes, installation packages, and K3 model benchmarks for [ONNX Runtime](zh/application_tools/inference_frameworks/onnxruntime.md) and [llama.cpp](zh/application_tools/inference_frameworks/llama.cpp.md). |

### 3. [Compute software stack](en/compute_stack/index.md)

- The [AI compute stack overview](en/compute_stack/ai_compute_stack.md) introduces inference engines, quantization tools, and deployment options.
- The [AI compute stack index](en/compute_stack/ai_compute_stack/index.md) groups guides by tool and framework.
  - For ONNX models, see the [SpacemiT EP and EPC deployment guide](en/compute_stack/ai_compute_stack/onnxruntime.md), [accelerated operators](en/compute_stack/ai_compute_stack/onnxruntime_ep_ops.md), and [FAQ](en/compute_stack/ai_compute_stack/onnxruntime_ep_faq.md).
  - Quantize models with [XSlim](en/compute_stack/ai_compute_stack/xslim.md), run language models with [llama.cpp](en/compute_stack/ai_compute_stack/llama.cpp.md), or write kernels with [Triton](en/compute_stack/ai_compute_stack/triton.md). Support for [vLLM](en/compute_stack/ai_compute_stack/vllm.md) is in development.
- The [computer vision libraries](en/compute_stack/cv_library.md) and [math libraries](en/compute_stack/math_library.md) guides cover compilation and performance tuning.

### 4. [Compute architecture](en/architecture/index.md)

The [design philosophy](en/architecture/concept.md) explains how the AI CPU combines scalar, vector, and matrix operations. For kernel development, see the [matrix extension overview](en/architecture/instruction.md) and the [SpacemiT AI matrix extension specification](en/architecture/ime_extension.md) for the programming model, data layouts, and instruction encodings.
