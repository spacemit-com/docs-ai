---
title: Bianbu Agentic
sidebar_position: 1
---

# Bianbu Agentic

**Bianbu Agentic** is an agent operating system (Agent OS) developed by SpacemiT for its K-series RISC-V processors. It provides task scheduling, permission management, memory, and local retrieval capabilities for personal assistants, digital employees, and industry-specific agents. **BiBit** is a native agent running on Bianbu Agentic that enables users to perform desktop operations and development tasks.

| What you want to do | Where to start |
| --- | --- |
| Install BiBit, start a conversation, or find files | [BiBit User Guide](bibit/index.md) |
| Configure models and tools, manage security policies, or view logs | [Runtime Management and Monitoring](runtime/index.md) |

## 1. Key Capabilities

- **Task execution:** Recognizes user intent, schedules models and tools, manages session and task states, and supports error recovery.
- **Permission management:** Configures tool permissions and file access scopes for individual agents and requests user confirmation for sensitive operations.
- **Application development:** Developers can define agents using declarative files and reuse the system's built-in memory, retrieval, and desktop interaction capabilities.

The main repository is licensed under Apache-2.0 and manages 14 components through Git submodules. Each component is independently packaged as a Debian package and integrated into the Bianbu system image.

---

## 2. System Architecture

### 2.1 Layered Model

Bianbu Agentic has six responsibility-based layers, from top to bottom: applications, Runtime, capability services, resources and tooling, the AI capability stack, and system interfaces and foundation. Each layer exposes standard interfaces and can be replaced or upgraded independently.

![Bianbu Agentic system architecture](images/agentic_framework_en.svg)

The diagram groups the memory subsystem under the runtime layer to illustrate its responsibilities. In actual deployments, the memory service runs as an independent daemon.

| Layer | Responsibility | Main components |
| --- | --- | --- |
| Applications · Agents | Applications running on Agent OS. Developers can reuse system services and skills to build agents. | BiBit, knowledge Q&A Agent, development and debugging Agent, personal memory Agent |
| Runtime | Manages agent lifecycles and session event streams, schedules models, tools, and plugins, and centrally enforces security policies and sandbox isolation. | `bianbu-agent-runtime`, `bianbu-agent-security` |
| Memory subsystem | An independent daemon with namespaces for accounts, Agents, and memory spaces, keeping data from different Agents separate; provides L1 session, L2 working, and L3 long-term memory. | `bianbu-agent-memory` |
| Capability services | Wraps low-level capabilities as user-facing services, including intent understanding and task orchestration, and local knowledge retrieval; currently focused mainly on the Bianbu LXQt desktop. | `bibit-intent`, `bibit-filesearch` |
| Resources and Tooling | Supports skill installation from open skill libraries and centralized management of skills, plugins, MCP services, and experts. | `bianbu-skill`, `agent-power-manager` |
| AI capability stack | Adapts multi-engine inference to different hardware and models; manages model lifecycle, multi-model concurrency, task-aware scheduling, and on-device/cloud decisions. | `ai-sdk` |
| System Interfaces and Foundation | Provides upper-layer components with operating system interfaces adapted to RISC-V. | Bianbu and other systems |

### 2.2 Key Features

#### 2.2.1 On-Device/Cloud Coordination: Make Full Use of Local Compute

- **On-device processing:** Operations such as system control and file retrieval can be performed on the device. These operations can run offline when the required models and services are available locally.
- **Cloud processing:** Cloud models can be used for complex analysis and specialized Q&A. Before sending files or screenshots, confirm that their contents are suitable for upload. For details, see [Intent Recognition](bibit/intent.md) and [Files and Reference Materials](bibit/files.md).
- **K3 compute foundation:** RISC-V CPU plus integrated AI compute, unified memory, and low-latency execution of LLMs, ASR, and OCR.

#### 2.2.2 Security Model: Defense in Depth

The system restricts the scope of agent operations through authorization, sandbox isolation, access controls, and activity auditing.

- **Authorization:** Confirmation is risk-tiered from L1 to L4; L4 requires a second confirmation. Unauthorized requests are rejected.
- **Isolation:** Each Skill runs in its own sandbox. File, CPU, memory, and network access are isolated by policy; high-risk system calls are blocked by default.
- **Boundaries and audit:** Control and execution planes are separated, credentials are stored encrypted, audit records are tamper-resistant, and processes are cleaned up on exit.

#### 2.2.3 Runtime and Model Scheduling

Task orchestration, runtime execution, and model services are implemented as separate layers. Each layer can be upgraded or replaced independently.

- **Lifecycle:** Start, pause, resume, and stop Agents with second-level scheduling and controlled resource use.
- **Crash recovery:** Restore from checkpoints to support long-running tasks.
- **Model routing:** The Agent configuration specifies the model name while connection details are managed separately; failure of one model does not affect the Runtime.

#### 2.2.4 Open Capabilities: Integrate MCP and SKILL

Align with the **MCP open protocol and the SKILL.md specification**; define an Agent with a single declaration.

- **Capability integration:** Supports installing standard skills, calling configured MCP services, and verifying plugin signatures.
- **Three package formats:** `.expert` role packages, `.skill` capability packages, and `.agent` standalone application packages.
- **Dependency resolution:** Local cache → private repository → public repository → built-in fallback, with clear failure reasons.

---

## 3. Source Code and Build

### 3.1 Get the Main Repository

[Bianbu Agentic Source Repository](https://github.com/spacemit-com/bianbu-agentic)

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

On a K3 device running the Bianbu LXQt desktop environment, follow the [BiBit Quick Start](bibit/quickstart.md) to update the package index and install `bi-bit`. A full system upgrade is not required.

Local models are downloaded automatically during the initial installation. You can then add an API key for a cloud-based large language model as needed. For configuration instructions, see the [Model Provider Configuration Guide](runtime/providers.md).

---

## 4. BiBit, the Native Agent

BiBit provides a conversational interface on the Bianbu desktop. Bianbu Agentic handles intent recognition, task scheduling, and permission management.

- **Desktop operations:** Check device status, adjust the volume or theme, manage windows, and search local files by content.
- **Technical support:** Use built-in experts to search community documentation and development resources for troubleshooting assistance.
- **Capability extension:** Add tools to agents through skills and MCP services.

![BiBit main window](images/chat-main-window.png)

---

### 4.1 Why the Name BiBit?

In BiBit, **Bi** comes from Bianbu, and **Bit** refers to the basic unit of information.

---

### 4.2 Product Positioning

| Aspect | BiBit |
| --- | --- |
| Core role | **Bianbu's native system assistant**, Bianbu's Agent interaction entry point |
| Audience | **Developers + system users** |
| Core capabilities | **Task orchestration + system management + local file search** |
| Technical approach | **On-device capabilities first + on-device/cloud coordination** |
| Developer capabilities | Reuse system services to develop and extend agents. |

---

### 4.3 Product Architecture

BiBit is built on a unified technical foundation: the client handles desktop integration such as windows, the tray, and shortcuts; Agent Tool calls follow Runtime and security policies and respect device permissions.

![BiBit product architecture](images/bibit_arch_v04.png)

The diagram shows the overall architecture. The current desktop version supports keyboard input only in Quick Chat.

---

### 4.4 Core Features

| Feature | Description |
| --- | --- |
| On-device intent recognition | Rules and on-device capabilities handle clear device-operation intents first, with low latency and an on-device loop; complex tasks are broken down automatically. |
| System operations | Use natural language to operate files, windows, networks, volume, themes, and more; software installation, environment setup, and system configuration proceed with step-by-step confirmation and results. |
| Local file search | Search for files by filename, metadata, or content. Open files, locate their directories, or request summaries. |
| Task orchestration | Orchestrate composite tasks through Skill call chains, with visible steps, progress, and failures; cross-application operations use available tools. |
| File parsing | Parse PDFs, Word documents, images, and other files locally; convert formats such as PDF → Markdown; make parsed results searchable and citable. |
| Screenshot understanding | Take a quick screenshot to ask BiBit, using the image as input; preview, remove, or replace the screenshot before confirming upload. |
| Agent Hub | Install skills from the community, expand knowledge bases, or create custom skills. |
| Developer support | Search the SpacemiT community knowledge base, reference technical documentation, and use built-in skills and programming tools to assist with development and testing. |
| Schedule and reminders | Work with the system calendar to create events through conversation, receive reminders when due, and manage Do Not Disturb periods. |
| Memory and personalization | When memory is enabled, BiBit can save a preferred name, usual preferences, and development habits, and refer to recent conversation summaries to tailor future responses. Users can set retention periods, clear memory, and import or export memory data. |
| Security and privacy | Request authorization based on task risk, isolate process, file, and network access, and detect sensitive information according to configured policies. |

---

### 4.5 Typical Tasks

- **Control the system:** Enter “Dim the screen” or “Open a terminal” and follow the prompts to confirm operations that require authorization.
- **Find documents:** Enter “Find last month's documents about agent scheduling.” Open a file from the search results or locate its containing directory.
- **Troubleshoot issues:** Run `bibit --doctor` to check the environment. If further analysis is required, remove credentials and personal information from the logs first.
- **Perform multi-step tasks:** Use skills to check the runtime environment, confirm installation, and verify the results. Monitor execution progress in the conversation.
- **Remember preferences:** When memory is enabled, BiBit can refer to your saved name, preferences, and recent conversation summaries.

---

### 4.6 Quick Start

| Entry point | Action | Use case |
| --- | --- | --- |
| Tray icon | Click the BiBit icon in the taskbar to open Quick Chat | Mouse users |
| CLI | `bibit` or `bibit "your question"`; `bibit --doctor` | Developer terminal |

---

For complete setup and operating instructions, see the [BiBit User Guide](bibit/index.md), or start with [Quick Start](bibit/quickstart.md).
