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

![AI Computer 整体架构：K 系列芯片、AI Infra 软件栈、Bianbu Agentic 与功能 SDK、场景解决方案](images/architecture.png)

| 层次 | 核心能力 |
| --- | --- |
| 场景解决方案 | 提供视觉分析、语音交互、本地知识库、AI NAS 和数字人应用。 |
| [Bianbu Agentic](solutions/bianbu_agentic/index.md) 与 [AI SDK](../../application_tools/ai-sdk.md) | 管理智能体任务、记忆和权限，为应用提供模型和工具调用接口。 |
| [AI Infra](../../application_tools/ai-infra.md) | 管理模型，调度推理引擎。 |
| 芯片算力 | K 系列 RISC-V AI CPU 提供计算和多媒体处理能力。 |

## 解决方案与应用 Demo

### 场景与平台方案

[浏览全部解决方案](solutions/index.md)

| 任务 | 推荐方案 | 配套示例与指南 |
| --- | --- | --- |
| 让智能体长期运行，控制工具和文件访问权限 | [Bianbu Agentic](solutions/bianbu_agentic/index.md) | [BiBit 快速上手](solutions/bianbu_agentic/bibit/quickstart.md) |
| 实时检测多路画面，或按描述查找录像片段 | [边缘视觉智能](solutions/edge_vision/index.md) | [多路视频分析](solutions/edge_vision/multi_stream_vision.md) · [见智](solutions/edge_vision/seewise.md) |
| 并行转写多路音频，或整理会议纪要 | [语音智能](solutions/speech/index.md) | [多路语音识别](solutions/speech/multi_stream_asr.md) · [与会](solutions/speech/yumeet.md) |
| 把扫描件转成可编辑文档，或针对私有资料提问 | [本地知识库](solutions/knowledge_base/index.md) | [File2MD](solutions/knowledge_base/file2md.md) · [知了](solutions/knowledge_base/zenow.md) |
| 在家庭或办公存储设备上检索照片、视频和文件 | [AI NAS](solutions/ai_nas/index.md) | [AI NAS 开发指南](solutions/ai_nas/ainas.md) |
| 用语音驱动人物口型，生成数字人视频 | [数字人](solutions/digital_human/index.md) | [数字人使用指南](solutions/digital_human/user_guide.md) |

### 独立应用 Demo

[浏览全部应用 Demo](demos/index.md)

| 任务 | 应用分类 | 使用指南 |
| --- | --- | --- |
| 在终端或 Web 界面调用云端模型，验证编程和任务执行能力 | [AI Agent 应用](demos/ai_agent/index.md) | [Claude Code](demos/ai_agent/claude.md) · [OpenClaw](demos/ai_agent/openclaw.md) · [Hermes](demos/ai_agent/hermes.md) · [DeepSeek Harness](demos/ai_agent/ds_harness.md) |
| 评估模型推理性能 | [其他应用 Demo](demos/other/index.md) | [SpacemiT AI Lab](demos/other/ailab.md) |
| 创建和管理数字员工 | [其他应用 Demo](demos/other/index.md) | [点将（Agentforce）](demos/other/agentforce.md) |

## 目录层级

![AI Computer 文档目录：六类解决方案及配套示例、AI Agent 应用和其他应用 Demo](images/directory.svg)
