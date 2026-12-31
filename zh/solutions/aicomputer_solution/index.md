---
slug: /ai
sidebar_position: 2
---

<!--
 * Copyright 2022-2023 SPACEMIT. All rights reserved.
 * Use of this source code is governed by a BSD-style license
 * that can be found in the LICENSE file.
 * 
 * @Author: David(qiang.fu@spacemit.com)
 * @Date: 2026-03-17 11:27:55
 * @LastEditTime: 2026-05-23 15:44:24
 * @FilePath: \doc\docs-ai\zh\solutions\aicomputer_solution\index.md
 * @Description: 
-->

# AI Computer 解决方案汇总

AI Computer 基于进迭时空 K 系列 RISC-V AI CPU。开发者可以按任务选择端侧解决方案，也可以直接试用智能体应用或在线评估 K3 的推理性能。

## 整体架构

![AI Computer 整体架构：场景方案层、功能 SDK 层、Agent OS 与 AI Infra 软件层](images/architecture.svg)

| 层次 | 核心能力 |
| --- | --- |
| 场景解决方案 | 提供视觉分析、语音交互、本地知识库、AI NAS 和数字人应用。 |
| [Bianbu Agentic](solutions/bianbu_agentic/index.md) 与 [AI SDK](../../application_tools/service_stack/ai-sdk.md) | 管理智能体任务、记忆和权限，为应用提供模型和工具调用接口。 |
| AI Infra | 管理模型，调度推理引擎。参见[软件栈总览](../../application_tools/overview.md)。 |
| 芯片算力 | K 系列 RISC-V AI CPU 提供计算和多媒体处理能力。 |

## 解决方案与应用 Demo

### 场景与平台方案

[浏览全部解决方案](solutions/index.md)

| 场景说明 | 对应方案 | 配套案例和开发指南 |
| --- | --- | --- |
| 面向个人助理、数字员工与行业 Agent，智能体需要在设备端长期运行、数据可控、安全可管时，提供一套可复用的 Agent 运行底座 | [Bianbu Agentic](solutions/bianbu_agentic/index.md) | [BiBit 快速上手](solutions/bianbu_agentic/bibit/quickstart.md) |
| 智慧园区、交通监控、零售分析、工业巡检等场景，多路摄像头需要同时实时分析，又要避免视频上云带来的带宽成本与隐私风险 | [边缘视觉智能](solutions/edge_vision/index.md) | [多路视频分析](solutions/edge_vision/multi_stream_vision.md) · [见智](solutions/edge_vision/seewise.md) |
| 智能客服、会议转写、语音质检等场景，多路语音同时低延迟转写，且语音数据不能离开设备 | [语音智能](solutions/speech/index.md) | [多路语音识别](solutions/speech/multi_stream_asr.md) · [与会](solutions/speech/yumeet.md) |
| 私有知识库问答、文档数字化与结构化等场景，数据不出端，就能完成检索、问答与文档处理，兼顾隐私与可用性 | [本地知识库](solutions/knowledge_base/index.md) | [File2MD](solutions/knowledge_base/file2md.md) · [知了](solutions/knowledge_base/zenow.md) |
| 家庭与小型办公的私有数据中枢等场景，希望存储设备不只是“存数据”，还能在本地理解图像、视频、文档并直接问答 | [AI NAS](solutions/ai_nas/index.md) | [AI NAS 开发指南](solutions/ai_nas/ainas.md) |
| 展会、展厅与门店前台场景，提供一个可对话、可打断、具象化的 AI 形象承载交互 | [数字人](solutions/digital_human/index.md) | [数字人使用指南](solutions/digital_human/user_guide.md) |

### 独立应用 Demo

[浏览全部应用 Demo](demos/index.md)

| 场景说明 | 应用分类 | 使用指南 |
| --- | --- | --- |
| 在 RISC-V 架构下适配的各种第三方 AI 应用，可以快速体验 RISC-V 架构这些主流应用 | [AI Agent 应用](demos/ai_agent/index.md) | [Claude Code](demos/ai_agent/claude.md) · [OpenClaw](demos/ai_agent/openclaw.md) · [Hermes](demos/ai_agent/hermes.md) · [DeepSeek Harness](demos/ai_agent/ds_harness.md) |
| 快速测试和评估模型推理性能，Model Zoo 支持模型快速使用参考 | [其他应用 Demo](demos/other/index.md) | [SpacemiT AI Lab](demos/other/ailab.md) |
| 创建和管理数字员工，在端侧设备体验 Agent | [其他应用 Demo](demos/other/index.md) | [点将（Agentforce）](demos/other/agentforce.md) |

## 目录层级

![AI Computer 文档目录：六类解决方案及配套示例、AI Agent 应用和其他应用 Demo](images/directory.svg)
