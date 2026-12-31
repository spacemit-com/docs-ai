---
sidebar_position: 1
---

<!--
 * Copyright 2022-2023 SPACEMIT. All rights reserved.
 * Use of this source code is governed by a BSD-style license
 * that can be found in the LICENSE file.
 *
 * @Author: David(qiang.fu@spacemit.com)
 * @Date: 2026-05-13 09:46:09
 * @LastEditTime: 2026-12-18 15:11:56
 * @FilePath: \doc\docs-ai\zh\application_tools\ai-infra.md
 * @Description:
-->

# AI Infra 总览

SpacemiT AI Infra 将 K 系列芯片的推理能力封装成应用可调用的接口和服务，并提供性能评测与分析工具。各层的职责见[框架说明（架构与分层）](architecture.md)。

## 应用开发

[AI SDK（能力组件）](service_stack/ai-sdk.md) 提供编译步骤、组件示例和应用开发接口。

## 性能数据

2026 年 12 月 15 日的 AI Infra 测试报告包含 306 条记录。测试环境与评测标准见 [AI Benchmark](toolchain/ai-benchmark.md)，完整数据按推理框架列出。

- [ONNX Runtime](inference_frameworks/onnxruntime.md)（4 线程和 8 线程各 121 条）
- [llama.cpp](inference_frameworks/llama.cpp.md)（64 条）

## Bianbu 预装与版本对应

即将更新，敬请期待
