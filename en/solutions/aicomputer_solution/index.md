---
slug: /ai
sidebar_position: 2
---

# AI Computer Solution Overview

AI Computer is powered by SpacemiT K-series RISC-V AI CPUs. Developers can choose an edge solution for a specific task, try an agent application, or evaluate K3 inference performance online.

## System Architecture

![AI Computer architecture showing scenario solutions, SDKs, Agent OS, AI Infra, and chip compute](images/architecture.svg)

| Layer | Core capabilities |
| --- | --- |
| Scenario solutions | Vision analytics, speech interaction, local knowledge bases, AI NAS, and digital humans. |
| [Bianbu Agentic](solutions/bianbu_agentic/index.md) and [AI SDK](../../application_tools/ai-sdk.md) | Manage agent tasks, memory, and permissions, and provide model and tool invocation APIs. |
| [AI Infra](../../application_tools/ai-infra.md) | Manage models and schedule inference engines. |
| Chip compute | K-series RISC-V AI CPUs provide compute and multimedia processing. |

## Solutions and Application Demos

### Scenario and Platform Solutions

[Browse all solutions](solutions/index.md)

| Scenario | Solution | Related examples and developer guides |
| --- | --- | --- |
| Personal assistants, digital employees, and industry agents that need a reusable runtime on-device, with controlled data and manageable security | [Bianbu Agentic](solutions/bianbu_agentic/index.md) | [BiBit quick start](solutions/bianbu_agentic/bibit/quickstart.md) |
| Smart campuses, traffic monitoring, retail analytics, and industrial inspection need real-time analysis of multiple cameras while avoiding cloud bandwidth costs and privacy risks | [Edge Vision Intelligence](solutions/edge_vision/index.md) | [Multi-stream video analysis](solutions/edge_vision/multi_stream_vision.md) · [Seewise](solutions/edge_vision/seewise.md) |
| Customer service, meeting transcription, and speech quality inspection need low-latency transcription across multiple streams while keeping audio on-device | [Speech Intelligence](solutions/speech/index.md) | [Multi-stream ASR](solutions/speech/multi_stream_asr.md) · [Yumeet](solutions/speech/yumeet.md) |
| Private knowledge Q&A and document digitization need on-device retrieval, Q&A, and document processing with privacy and usability | [Local Knowledge Base](solutions/knowledge_base/index.md) | [File2MD](solutions/knowledge_base/file2md.md) · [Zenow](solutions/knowledge_base/zenow.md) |
| Home and small-office private data hubs need storage that can understand images, videos, and documents locally and answer questions | [AI NAS](solutions/ai_nas/index.md) | [AI NAS developer guide](solutions/ai_nas/ainas.md) |
| Exhibitions, showrooms, and store counters need a tangible AI character that can converse and be interrupted | [Digital Human](solutions/digital_human/index.md) | [Digital human user guide](solutions/digital_human/user_guide.md) · [Avatar component source](https://github.com/spacemit-com/model-zoo-avatar) |

### Standalone Application Demos

[Browse all application demos](demos/index.md)

| Scenario | Application category | Guides |
| --- | --- | --- |
| Try popular third-party AI applications adapted for RISC-V | [AI Agent applications](demos/ai_agent/index.md) | [Claude Code](demos/ai_agent/claude.md) · [OpenClaw](demos/ai_agent/openclaw.md) · [Hermes](demos/ai_agent/hermes.md) · [DeepSeek Harness](demos/ai_agent/ds_harness.md) |
| Quickly test and evaluate model inference performance with Model Zoo examples | [Other application demos](demos/other/index.md) | [SpacemiT AI Lab](demos/other/ailab.md) |
| Create and manage digital employees on edge devices | [Other application demos](demos/other/index.md) | [Agentforce](demos/other/agentforce.md) |

## Documentation Map

![AI Computer documentation map showing solution pages and application demos](images/directory.svg)
