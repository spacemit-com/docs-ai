---
title: Bianbu Agentic
sidebar_position: 1
---

# Bianbu Agentic

**Bianbu Agentic** is the native Agent OS developed by SpacemiT for its K-series RISC-V processors. It is not a large-language-model chat demo running on a development board, but a software foundation that treats Agents as system-level entities. Its 14 software components cover the Agent Runtime, memory, security, intent routing, local semantic search, desktop interaction, and more. They are organized as Git submodules, each with Debian packaging for inclusion in the Bianbu system image. The main repository is licensed under Apache-2.0.

> Rather than adding an AI chat app to an operating system, Bianbu Agentic provides a Harness for Agents.

To clarify how the two fit together: **Bianbu Agentic is the system foundation; BiBit is the native system-level Agent that runs on it.** This page introduces the Agent OS first, then BiBit.

---

## 1. What Is Bianbu Agentic?

Traditional operating systems are designed around people opening applications: processes, windows, and permissions all serve human actions. In the Agent era, actions may also be initiated by software entities that can be compromised or make mistakes and therefore need to be constrained. They need a new system foundation.

Bianbu Agentic provides a system of capabilities for Agents, built around **security, memory, on-device/cloud coordination, and Runtime**. It runs on Bianbu and is deeply adapted to RISC-V CPU hardware.

Why we are building an Agent OS:

- **An ecosystem gap:** Agent orchestration and runtime components are currently packaged inside individual applications, while desktop and mobile operating systems are also evolving toward Agent OS models. The RISC-V ecosystem still needs a practical on-device Agent foundation that makes capabilities reusable, user experiences consistent, and the ecosystem extensible.
- **Technical exploration:** On-device Agents are a key application for SpacemiT AI CPUs. By building an Agent OS, we can optimize on-device inference, model concurrency, memory scheduling, and hardware/software coordination, turning chip capabilities into experiences users can feel—not just numbers on a spec sheet.
- **Real-world adoption:** We want to give developers and users an open-source Agent Runtime foundation that can be reused, referenced, and deployed across scenarios. Developers can define an Agent declaratively and focus on business logic.

---

## 2. System Architecture

### 2.1 Layered Model

Bianbu Agentic has six responsibility-based layers, from top to bottom: applications, Runtime, capability services, resources and tooling, the AI capability stack, and system interfaces and foundation. Each layer exposes standard interfaces and can be replaced or upgraded independently.

![Bianbu Agentic system architecture](images/agentic_framework_en.svg)

*The diagram redraws the six-layer model from the Feishu document. The memory subsystem is an independent daemon; it is grouped under Runtime by responsibility and does not run inside the Runtime process.*

| Layer | Responsibility | Main components |
| --- | --- | --- |
| Applications · Agents | Applications that run on Agent OS. Developers can use the foundation and Skills to build their own Agents. | BiBit, knowledge Q&A Agent, development and debugging Agent, personal memory Agent |
| Runtime · Harness | Manages the Agent lifecycle: session event streams, lifecycle management, model calls, and Tool/Plugin execution; centralizes security and sandboxing. | `bianbu-agent-runtime`, `bianbu-agent-security` |
| Memory subsystem | An independent daemon with namespaces for accounts, Agents, and memory spaces, keeping data from different Agents separate; provides L1 session, L2 working, and L3 long-term memory. | `bianbu-agent-memory` |
| Capability services | Wraps low-level capabilities as user-facing services, including intent understanding and task orchestration, and local knowledge retrieval; currently focused mainly on the Bianbu LXQt desktop. | `bibit-intent`, `bibit-filesearch` |
| Resources and tooling | Provides capabilities: one-click installation from the open Skills library and unified management of Skills, Plugins, MCP, and Experts. | `bianbu-skill`, `agent-power-manager` |
| AI capability stack | Adapts multi-engine inference to different hardware and models; manages model lifecycle, multi-model concurrency, task-aware scheduling, and on-device/cloud decisions. | `ai-sdk` |
| System interfaces and foundation | Provides an OS foundation adapted to RISC-V, with standard interfaces for each layer. | Bianbu and other systems |

### 2.2 Key Capabilities

#### 2.2.1 On-Device/Cloud Coordination: Make Full Use of Local Compute

- **On-device operation:** System control, file search, intent recognition, inference, memory, and Skill execution are handled locally; they work offline and keep data on the device.
- **Cloud fallback:** Complex reasoning, long contexts, and specialized Q&A can use the cloud when needed.
- **K3 compute foundation:** RISC-V CPU plus integrated AI compute, unified memory, and low-latency execution of LLMs, ASR, and OCR.

#### 2.2.2 Security Model: Defense in Depth

Assume an execution component may be compromised; the system provides safeguards: **authorization → isolation → boundaries → audit**.

- **Authorization:** Confirmation is risk-tiered from L1 to L4; L4 requires a second confirmation. Unauthorized requests are rejected.
- **Isolation:** Each Skill runs in its own sandbox. File, CPU, memory, and network access are isolated by policy; high-risk system calls are blocked by default.
- **Boundaries and audit:** Control and execution planes are separated, credentials are stored encrypted, audit records are tamper-resistant, and processes are cleaned up on exit.

#### 2.2.3 Runtime: Leave the Complexity to the System

Harness orchestration, Runtime execution, and the Model layer are decoupled and can be upgraded or replaced independently.

- **Lifecycle:** Start, pause, resume, and stop Agents with second-level scheduling and controlled resource use.
- **Crash recovery:** Restore from checkpoints to support long-running tasks.
- **Model routing:** The Agent configuration specifies the model name while connection details are managed separately; failure of one model does not affect the Runtime.

#### 2.2.4 Open Capabilities: Integrate MCP and SKILL

Align with the **MCP open protocol and the SKILL.md specification**; define an Agent with a single declaration.

- **Zero-change integration:** Install standard Skills directly and call existing MCP services; Plugins are signature-verified.
- **Three package formats:** `.expert` role packages, `.skill` capability packages, and `.agent` standalone application packages.
- **Dependency resolution:** Local cache → private repository → public repository → built-in fallback, with clear failure reasons.

---

## 3. Source Code and Build

### 3.1 Get the Main Repository

A recursive clone is recommended to fetch all components in one command:

```bash
git clone --recurse-submodules https://github.com/spacemit-com/bianbu-agentic.git
cd bianbu-agentic
```

If you have already cloned the repository but not its submodules:

```bash
cd bianbu-agentic
make init          # equivalent to scripts/submodules.sh init
```

Common commands:

```bash
make status        # show each component's pinned commit, branch, and working-tree status
make sync          # advance all components to the latest commits on their tracked branches
make update        # fast-forward submodules to the commits recorded by this repository
```

The main repository stores submodule pointers, documentation, and tools—not component source code. Each component is pinned to a specific commit, so the parent repository's SHA reproduces the complete system image. `git describe` serves as the release identifier. The `branch` field in `.gitmodules` only affects operations that use `--remote`; the actual pinned component commit is recorded in the parent repository's index.

### 3.2 Component Source List

**Runtime core**

| Component | Repository | Purpose | Form / branch |
| --- | --- | --- | --- |
| Bianbu Agent Runtime | [bianbu-agent-runtime](https://github.com/spacemit-com/bianbu-agent-runtime) | YAML-configured Agent service and Runtime core: session event streams, Agent lifecycle, model calls, Tool and Plugin execution, and security boundaries. | Python / `main` |
| Bianbu Agent Security | [bianbu-agent-security](https://github.com/spacemit-com/bianbu-agent-security) | Security boundary: Tool approvals, per-Agent capability synchronization, and signed `securityd` manifests; includes design, H-LD, and LLD documents and Debian packaging. | Daemon + Debian / `main` |
| Bianbu Agent Memory | [bianbu-agent-memory](https://github.com/spacemit-com/bianbu-agent-memory) | Memory subsystem: L1 session, L2 working, and L3 long-term memory, with SDKs, adapters, and migrations. | Rust / `main` |
| BiBit Intent | [bibit-intent](https://github.com/spacemit-com/bibit-intent) | Intent routing and Tool execution: deterministic rules → on-device inference → cloud escalation. | Python / `main` |

**Desktop and interaction**

| Component | Repository | Purpose | Form / branch |
| --- | --- | --- | --- |
| BiBit GUI | [bibit](https://github.com/spacemit-com/bibit) | Agent desktop frontend built on the Jan foundation: chat, rich messages, attachments, conversation history, and desktop shell. | TypeScript / Rust (Tauri) / `main` |
| BiBit Voice | [bibit-voice](https://github.com/spacemit-com/bibit-voice) | Offline voice service: KWS wake word, VAD, and ASR, provided through `/run/bibit/audio.sock`. | C++ / Python / `main` |
| BiBit File Search | [bibit-filesearch](https://github.com/spacemit-com/bibit-filesearch) | Local semantic file search service with an HTTP contract; data stays on the device. | Python / `main` |
| lxqt-schedule | [lxqt-schedule](https://github.com/spacemit-com/lxqt-schedule) | LXQt calendar and reminders: D-Bus daemon + CLI, integrated with notifications, the panel world clock, and `bibit-intent`. | C++ / `main` |

**BiBit desktop Plugins**

| Component | Repository | Purpose | Form / branch |
| --- | --- | --- | --- |
| Runtime Plugin | [bibit-runtime-plugin](https://github.com/spacemit-com/bibit-runtime-plugin) | Settings for Experts, providers, local models, tools, MCP, Skills, Hooks, Plugins, and security, plus Agent Top, Runtime status, and logs. | TypeScript / `main` |
| Agent Hub Plugin | [bibit-agenthub-plugin](https://github.com/spacemit-com/bibit-agenthub-plugin) | Agent Hub pages and settings; integrates through `service:store`, `file:transfer`, `job:manage`, and Provider Protocol v2. | TypeScript / `bianbu-26.04` |
| File Search Plugin | [bibit-filesearch-plugin](https://github.com/spacemit-com/bibit-filesearch-plugin) | **Settings → Features → File Search** page for configuring and monitoring `bibit-filesearch`. | TypeScript / `main` |
| Memory Plugin | [bibit-memory-plugin](https://github.com/spacemit-com/bibit-memory-plugin) | **Settings → Memory** page: enable memory, set retention, clear a conversation or all data, and import/export JSON. | TypeScript / `main` |

**Resources and tooling**

| Component | Repository | Purpose | Form / branch |
| --- | --- | --- | --- |
| Bianbu Skills | [bianbu-skill](https://github.com/spacemit-com/bianbu-skill) | Read-only mirror of public Skills for SpacemiT APC; files in `skills/` are unpacked as published. | Markdown / `main` |
| Agent Power Manager | [agent-power-manager](https://github.com/spacemit-com/agent-power-manager) | CLI for managing Skills, Plugins, MCP, and Expert capabilities. | Go / `bianbu-26.04` |
| SpacemiT AI SDK | [ai-sdk](https://github.com/spacemit-com/ai-sdk) | AI capabilities including LLM, VLM, ASR, TTS, VAD, KWS, Vision, Avatar, and file2md. | Multi-language SDK |

> Refer to each component repository for code, issues, and releases. Do not modify component source code in the `bianbu-agentic` aggregation repository; send changes to the upstream component repository, then update the pointer. `make sync` only changes the working tree; commit updated submodule pointers only when preparing a release.

### 3.3 Build and Install

The aggregation repository does not orchestrate compilation. Its responsibilities are to:

1. Record a reproducible combination of components, each pinned to a commit;
2. Provide consistent setup commands (`make init` / `make sync` / `make status`);
3. Maintain cross-component architecture documentation and versioning strategy.

Components are built and packaged through their `debian/rules`, CI, and the Bianbu image pipeline. Artifacts enter the system image as Debian packages, such as `bianbu-agent-securityd` and `bianbu-agent-runtime`. For target hardware, `bianbu-agent-runtime` currently supports SpacemiT K3 (`riscv64`); `bibit-voice` and `lxqt-schedule` target K3 / Bianbu Desktop; frontend-only Plugins and `bianbu-skill` are architecture-independent.

Install on a K3 device running Bianbu with the LXQt desktop and a working network connection:

```bash
sudo apt update
sudo apt upgrade
sudo apt install bi-bit
```

The first installation automatically downloads a local model. You can add a cloud model API key as needed. See the [Model Provider Configuration Guide](user_guide/runtime/providers.md). For more features and instructions, see the [BiBit Quick Start Guide](user_guide/quickstart.md).

---

# BiBit: The Native Agent on Agent OS

BiBit is the **native system-level Agent** running on Bianbu Agentic. It ships with Bianbu and can be installed in one step. Rather than being just an LLM chat window, BiBit delegates intent recognition, task orchestration, memory, and security to the underlying Agent OS, focusing on the interaction between people and their systems.

In addition to general Agent task orchestration and handling, BiBit focuses on three areas:

- **System control powered by on-device AI:** Check CPU, memory, disk, and temperature with a sentence; manage networks, Wi-Fi, Bluetooth, volume, themes, windows, and processes; bring chat, screenshots, text selection, and file imports together; and search local files semantically without uploading data to the cloud.
- **SpacemiT Knowledge Assistant:** Built-in technical support and development/debugging Experts provide one-click references and answers from community documents, GitHub, and other resources.
- **Extensible Agent capabilities:** Comes with development and debugging Skills, supports standard MCP and one-click installation of community Skills, and lets developers deploy their own Skills and MCP services for immediate use in BiBit.

![BiBit main window](images/chat-main-window.png)

---

## 1. Why the Name BiBit?

**Bi** comes from **Bianbu**, and **Bit** is the smallest unit of information—suggesting that BiBit helps users complete tasks bit by bit. The two B's in BiBit also echo the Bianbu brand, representing the close connection and shared growth of BiBit and Bianbu.

---

## 2. Product Positioning

| Aspect | BiBit |
| --- | --- |
| Core role | **Bianbu's native system assistant**, Bianbu's Agent interaction entry point |
| Audience | **Developers + system users** |
| Core capabilities | **Task orchestration + system management + local file search** |
| Technical approach | **On-device capabilities first + on-device/cloud coordination** |
| Developer value | **Core value (system management + custom development)** |

**In one sentence:** Bianbu Agentic OS is the Agent system foundation for developers. BiBit is the native Agent on that foundation and provides users with an interaction entry point—an “AI system steward” for everyday users and an “AI pair partner” for developers.

---

## 3. Product Architecture

BiBit is built on a unified technical foundation: the client handles desktop integration such as windows, the tray, and shortcuts; Agent Tool calls follow Runtime and security policies and respect device permissions.

![BiBit product architecture](images/bibit_arch_v04.png)

The diagram shows the overall architecture. The current desktop version supports keyboard input only in Quick Chat.

---

## 4. Core Features

| Feature | Description |
| --- | --- |
| On-device intent recognition | Rules and on-device capabilities handle clear device-operation intents first, with low latency and an on-device loop; complex tasks are broken down automatically. |
| System operations | Use natural language to operate files, windows, networks, volume, themes, and more; software installation, environment setup, and system configuration proceed with step-by-step confirmation and results. |
| Local file search | On-device models support local file search using filenames, metadata, and content embeddings. Semantic search locates files in seconds; results can be opened, located in their folders, or selected for a summary. |
| Task orchestration | Orchestrate composite tasks through Skill call chains, with visible steps, progress, and failures; cross-application operations use available tools. |
| File parsing | Parse PDFs, Word documents, images, and other files locally; convert formats such as PDF → Markdown; make parsed results searchable and citable. |
| Screenshot understanding | Take a quick screenshot to ask BiBit, using the image as input; preview, remove, or replace the screenshot before confirming upload. |
| Agent Hub | Access the community Skill marketplace for one-click installation; expand the knowledge base and create custom Skills as capabilities grow. |
| Developer support | Connect to the SpacemiT community knowledge base for one-click citations and answers; use preinstalled development and testing Skills for low-level and AI development; connect VibeCoding tools to help users develop with AI. |
| Schedule and reminders | Work with the system calendar to create events through conversation, receive reminders when due, and manage Do Not Disturb periods. |
| Memory and personalization | When memory is enabled, BiBit can save a preferred name, usual preferences, and development habits, and refer to recent conversation summaries to tailor future responses. Users can set retention periods, clear memory, and import or export memory data. |
| Security and privacy | Permission controls (risk-classified tasks with confirmation for sensitive actions), sandbox isolation (process, file, and network isolation), and privacy detection (sensitive data stays on-device). |

---

## 5. Value for Bianbu Users

- **Operate the system with natural language** — “Dim the screen,” “open a terminal,” or “switch to a dark theme” in one request and receive a result; installation, configuration, and Agent and Skill management proceed with step-by-step confirmation and execution.
- **Search local files semantically** — Use filenames, metadata, and content embeddings to find “last month's documents about Agent scheduling”; open results, locate their folders, or summarize them.
- **Make development and troubleshooting easier** — Ask “How do I create an Agent or register a Skill?” and get answers with sources from the SpacemiT Knowledge Assistant; paste an error log for analysis or run `bibit --doctor` to diagnose the environment.
- **Automate workflows** — Orchestrate Skills: check the environment → confirm installation → verify the result; view the steps, progress, and failures of multistep tasks.
- **Get help that knows you better over time** — When memory is enabled, BiBit can refer to saved names, preferences, and recent conversation summaries, reducing repeated explanations and making later conversations more coherent.

---

## 6. Quick Start

| Entry point | Action | Use case |
| --- | --- | --- |
| Tray icon | Click the BiBit icon in the taskbar to open Quick Chat | Mouse users |
| CLI | `bibit` or `bibit "your question"`; `bibit --doctor` | Developer terminal |

---

*BiBit ships with Bianbu. The Bianbu Agentic stack is open source, and community contributions are welcome.*

For complete setup and operating instructions, see the [BiBit User Guide](user_guide/index.md), or start with [Quick Start](user_guide/quickstart.md).
