---
sidebar_position: 2
---

# AI Computer Solution Overview

AI Computer is powered by SpacemiT K-series RISC-V AI CPUs. Developers can choose an edge solution for a specific task, try an agent application, or evaluate K3 inference performance online.

## System Architecture

![AI Computer architecture showing scenario solutions, SDKs, Agent OS, AI Infra, and chip compute](images/architecture.svg)

| Layer | Core capabilities |
| --- | --- |
| Scenario solutions | Vision analytics, speech interaction, local knowledge bases, AI NAS, and digital humans. |
| [Bianbu Agentic](agentic/index.md) and AI SDK | Manage agent tasks, memory, and permissions, and provide model and tool invocation APIs. |
| AI Infra | Manage models and schedule inference engines. |
| Chip compute | K-series RISC-V AI CPUs provide compute and multimedia processing. |

## Solutions and Application Demos

### Scenario and Platform Solutions

[Browse all solutions](solutions/index.md)

| Scenario | Solution | Related examples and developer guides |
| --- | --- | --- |
| Personal assistants, digital employees, and industry agents that need a reusable runtime on-device, with controlled data and manageable security | [Bianbu Agentic](agentic/index.md) | [BiBit quick start](agentic/user_guide/quickstart.md) |
| Smart campuses, traffic monitoring, retail analytics, and industrial inspection need real-time analysis of multiple cameras while avoiding cloud bandwidth costs and privacy risks | [Edge Vision Intelligence](solutions/edge_vision/index.md) | [Multi-stream video analysis](multi_stream_vision.md) · [Seewise](seewise.md) |
| Customer service, meeting transcription, and speech quality inspection need low-latency transcription across multiple streams while keeping audio on-device | [Speech Intelligence](solutions/speech/index.md) | [Multi-stream ASR](multi_stream_asr.md) · [Yumeet](yumeet.md) |
| Private knowledge Q&A and document digitization need on-device retrieval, Q&A, and document processing with privacy and usability | [Local Knowledge Base](solutions/knowledge_base/index.md) | [File2MD](file2md.md) · [Zenow](zenow.md) |
| Home and small-office private data hubs need storage that can understand images, videos, and documents locally and answer questions | [AI NAS](solutions/ai_nas/index.md) | [AI NAS developer guide](ainas.md) |
| Exhibitions, showrooms, and store counters need a tangible AI character that can converse and be interrupted | [Digital Human](solutions/digital_human/index.md) | [Avatar component source](https://github.com/spacemit-com/model-zoo-avatar) |

### Standalone Application Demos

[Browse the application demos below](#standalone-application-demos)

| Scenario | Application category | Guides |
| --- | --- | --- |
| Try popular third-party AI applications adapted for RISC-V | AI Agent applications | [Claude Code](claude.md) · [OpenClaw](openclaw.md) · [Hermes](hermes.md) · [DeepSeek Harness](ds_harness.md) |
| Quickly test and evaluate model inference performance with Model Zoo examples | Other application demos | [SpacemiT AI Lab](ailab.md) |
| Create and manage digital employees on edge devices | Other application demos | [Agentforce](agentforce.md) |

## Documentation Map

![AI Computer documentation map showing solution pages and application demos](images/directory.svg)
