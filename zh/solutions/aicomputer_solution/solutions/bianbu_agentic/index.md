---
title: Bianbu Agentic
sidebar_position: 1
---

# Bianbu Agentic

**Bianbu Agentic** 是进迭时空面向 SpacemiT K 系列 RISC-V 处理器开发的智能体操作系统（Agent OS），为个人助理、数字员工和行业智能体提供任务调度、权限管理、记忆和本地检索能力。**BiBit** 是运行在 Bianbu Agentic 上的原生智能体，用户可以通过它完成桌面操作和开发任务。

| 你想做什么 | 阅读入口 |
| --- | --- |
| 安装 BiBit、开始对话或查找文件 | [BiBit 用户指南](bibit/index.md) |
| 配置模型和工具、管理安全策略或查看日志 | [运行时管理与监控](runtime/index.md) |

## 1. 主要能力

- **任务执行**：识别用户意图，调度模型和工具，管理会话与任务状态，并支持异常恢复。
- **权限管理**：按智能体配置工具权限和文件访问范围，对敏感操作请求用户确认。
- **应用开发**：开发者可以通过声明文件定义智能体，复用系统提供的记忆、检索和桌面交互能力。

主仓库采用 Apache-2.0 许可，通过 Git 子模块管理 14 个组件。各组件独立打包为 Debian 软件包，集成到 Bianbu 系统镜像中。

---

## 2. 系统框架

### 2.1 分层模型

Bianbu Agentic 按职责自上而下分成六层：应用、运行时、能力服务、资源与工具、AI 能力栈、系统接口与底座。每一层通过标准接口对外，可单独替换、单独升级。

![Bianbu Agentic 系统框架](images/agentic_framework_cn.png)

图中将记忆子系统归入运行时层以说明其职责。实际部署时，记忆服务作为独立的守护进程运行。

| 层级 | 职责 | 主要组件 |
| --- | --- | --- |
| 应用 · Agent | 运行在 Agent OS 上的应用。开发者可复用系统服务和技能（Skill）开发智能体 | BiBit、知识问答 Agent、开发调试 Agent、个人记忆 Agent |
| 运行时 · Runtime | 管理智能体的生命周期和会话事件流，调度模型、工具和插件，统一执行安全策略与沙箱隔离 | bianbu-agent-runtime、bianbu-agent-security |
| 记忆子系统 | 独立守护进程，按账号、Agent、记忆空间建立命名空间，多 Agent 数据互不可见；分 L1 会话、L2 工作、L3 长期记忆 | bianbu-agent-memory |
| 能力服务 · Services | 把底层能力包装成用户可感知的服务：意图理解与任务编排、本地知识检索；当前主要面向 Bianbu LXQt 桌面 | bibit-intent、bibit-filesearch |
| 资源与工具 · Tooling | 支持从开放技能库安装技能，统一管理技能、插件、MCP 服务和专家 | bianbu-skill、agent-power-manager |
| AI 能力栈 · AI Stack | 多引擎推理适配不同硬件与模型，模型生命周期管理、多模型并发与任务感知调度、端云决策 | ai-sdk |
| 系统接口与底座 | 为上层组件提供适配 RISC-V 的操作系统接口 | Bianbu 等系统 |

### 2.2 功能特点

#### 2.2.1 端云协同：充分复用本地算力

- **本地处理**：支持在设备上执行系统控制和文件检索等操作。所需模型和服务已在本地就绪时，相关操作可离线完成。
- **云端处理**：复杂分析和专业问答可调用云端模型。发送文件或截图前，请确认内容适合上传。详见[意图识别](bibit/intent.md)和[文件与资料](bibit/files.md)。
- **K3 算力底座**：RISC-V CPU + AI 融合算力，统一内存，低时延运行 LLM / ASR / OCR。

#### 2.2.2 安全模型：纵深防御

系统通过授权、沙箱隔离、访问边界和操作审计限制智能体的执行范围。

- **授权**：按 L1–L4 风险分级确认，L4 强制二次确认；未授权即拒绝。
- **隔离**：Skill 独立沙箱，文件 / CPU / 内存 / 网络按策略隔离，高危系统调用默认拦截。
- **边界与审计**：控制面与执行面分离，凭据加密托管，审计防篡改，退出自动收尾。

#### 2.2.3 运行时与模型调度

任务编排、运行时和模型服务分层实现，各层可独立升级或替换。

- **生命周期**：启动、暂停、恢复、停止秒级调度，资源可控。
- **崩溃恢复**：Checkpoint 快照恢复，支持长时连续运行。
- **模型路由**：模型名随 Agent 配置，连接信息独立；单模型故障不影响运行时。

#### 2.2.4 开放能力：接入 MCP 与 SKILL

对齐 **MCP 开放协议与 SKILL.md 规范**，一份声明定义 Agent。

- **能力接入**：支持安装标准技能、调用已配置的 MCP 服务及校验插件签名。
- **三类包形态**：`.expert` 角色包、`.skill` 能力包、`.agent` 独立应用包。
- **依赖解析**：本地缓存 → 私有仓库 → 公开仓库 → 内置兜底，失败原因明确。

---

## 3. 源码下载与构建

### 3.1 获取主仓源码

[Bianbu Agentic 源码仓库](https://github.com/spacemit-com/bianbu-agentic)

推荐递归克隆，一条命令把所有组件一起拉下来：

```bash
git clone --recurse-submodules https://github.com/spacemit-com/bianbu-agentic.git
cd bianbu-agentic
```

已经克隆但没有拉子模块：

```bash
cd bianbu-agentic
make init          # 等价于 scripts/submodules.sh init
```

常用命令：

```bash
make status        # 查看每个组件的锁定提交、分支与脏状态
make sync          # 让所有子模块跟进各自跟踪分支的最新提交
make update        # 把子模块快进到本仓库记录的提交
```

主仓只保存 submodule 指针、文档和工具，不存放组件源码。每个组件钉在具体提交上，只凭父仓库的 SHA 就能复现整套系统镜像，`git describe` 即发布标识。`.gitmodules` 里的 `branch` 只影响带 `--remote` 的操作，真正被锁定的是父仓库索引中记录的组件提交。

### 3.2 各模块源码清单

**运行时核心**

| 模块 | 仓库 | 作用 | 形态 / 分支 |
| --- | --- | --- | --- |
| Bianbu Agent Runtime | [bianbu-agent-runtime](https://github.com/spacemit-com/bianbu-agent-runtime) | YAML 配置驱动的 Agent 服务与运行时核心：会话事件流、Agent 生命周期、模型调用、Tool 与插件执行、安全边界 | Python / `main` |
| Bianbu Agent Security | [bianbu-agent-security](https://github.com/spacemit-com/bianbu-agent-security) | 安全边界：Tool 审批、per-Agent 能力同步、`securityd` 签名清单；含设计 / H-LD / LLD 文档与 Debian 打包 | 守护进程 + Debian / `main` |
| Bianbu Agent Memory | [bianbu-agent-memory](https://github.com/spacemit-com/bianbu-agent-memory) | 记忆子系统：L1 会话、L2 工作记忆、L3 长期记忆，含 SDK、adapters 与 migrations | Rust / `main` |
| Bibit Intent | [bibit-intent](https://github.com/spacemit-com/bibit-intent) | 意图路由与工具执行：确定性规则 → 本地推理 → 云端升级 | Python / `main` |

**桌面与交互**

| 模块 | 仓库 | 作用 | 形态 / 分支 |
| --- | --- | --- | --- |
| BiBit GUI | [bibit](https://github.com/spacemit-com/bibit) | Agent 桌面前端（以 Jan 为骨架）：对话、富消息、附件、会话历史、桌面外壳 | TypeScript / Rust (Tauri) / `main` |
| Bibit Voice | [bibit-voice](https://github.com/spacemit-com/bibit-voice) | 离线语音服务：KWS 唤醒、VAD、ASR，经 `/run/bibit/audio.sock` 提供服务 | C++ / Python / `main` |
| Bibit File Search | [bibit-filesearch](https://github.com/spacemit-com/bibit-filesearch) | 本地语义文件检索服务，对外是 HTTP 契约，数据不出本机 | Python / `main` |
| lxqt-schedule | [lxqt-schedule](https://github.com/spacemit-com/lxqt-schedule) | LXQt 日程与提醒模块：D-Bus 守护进程 + CLI，对接通知、面板世界时钟与 bibit-intent | C++ / `main` |

**BiBit 桌面插件**

| 模块 | 仓库 | 作用 | 形态 / 分支 |
| --- | --- | --- | --- |
| Runtime Plugin | [bibit-runtime-plugin](https://github.com/spacemit-com/bibit-runtime-plugin) | 专家、服务商、本地模型、工具、MCP、技能、Hook、插件、安全等设置页，以及 Agent Top / Runtime 状态 / 日志 | TypeScript / `main` |
| Agent Hub Plugin | [bibit-agenthub-plugin](https://github.com/spacemit-com/bibit-agenthub-plugin) | Agent Hub 页面与设置，通过 `service:store`、`file:transfer`、`job:manage` 与 Provider Protocol v2 接入 | TypeScript / `bianbu-26.04` |
| File Search Plugin | [bibit-filesearch-plugin](https://github.com/spacemit-com/bibit-filesearch-plugin) | 「设置 → Features → File Search」页面，用于配置与观测 bibit-filesearch | TypeScript / `main` |
| Memory Plugin | [bibit-memory-plugin](https://github.com/spacemit-com/bibit-memory-plugin) | 「设置 → Memory」页面：开关记忆、保留时长、清空会话、全部清除、JSON 导入导出 | TypeScript / `main` |

**资源与工具**

| 模块 | 仓库 | 作用 | 形态 / 分支 |
| --- | --- | --- | --- |
| Bianbu Skills | [bianbu-skill](https://github.com/spacemit-com/bianbu-skill) | SpacemiT APC 上公开 Skill 的只读镜像，`skills/` 按发布包原样解包 | Markdown / `main` |
| Agent Power Manager | [agent-power-manager](https://github.com/spacemit-com/agent-power-manager) | 管理 Skill、Plugin、MCP、Expert 能力的命令行工具 | Go / `bianbu-26.04` |
| SpacemiT AI SDK | [ai-sdk](https://github.com/spacemit-com/ai-sdk) | LLM / VLM / ASR / TTS / VAD / KWS / Vision / Avatar / file2md 等 AI 能力 | 多语言 SDK |

> 代码、issue 和发布以各组件仓库为准。不要在 bianbu-agentic 汇总仓里改组件源码，改动发到上游仓库后再让指针跟进。`make sync` 只改工作区，确认要发布新版本时再提交 submodule 指针。

### 3.3 构建与安装

汇总仓库本身不承担编译编排，它的职责是：

1. 记录一份可复现的组件组合，每个组件一个提交；
2. 提供一致的引导方式（`make init` / `make sync` / `make status`）；
3. 承载跨组件的架构说明与版本策略。

构建与出包由各组件的 `debian/rules`、CI 和 Bianbu 镜像流水线完成，产物按 Debian 包名（例如 `bianbu-agent-securityd`、`bianbu-agent-runtime`）进入系统镜像。目标硬件方面，`bianbu-agent-runtime` 目前支持 SpacemiT K3（riscv64）；`bibit-voice`、`lxqt-schedule` 面向 K3 / Bianbu Desktop；纯前端插件与 `bianbu-skill` 与架构无关。

在 K3 的 Bianbu LXQt 桌面环境中，请按 [BiBit 快速开始](bibit/quickstart.md) 更新软件包索引并安装 `bi-bit`。无需为此执行全系统升级。

首次安装会自动下载本地模型。之后按需添加云端大模型的 API Key，配置方法见 [模型 Provider 配置指南](runtime/providers.md)。

---

## 4. BiBit 原生智能体

BiBit 在 Bianbu 桌面提供对话入口，由 Bianbu Agentic 负责意图识别、任务调度和权限管理。

- **桌面操作**：查询设备状态，调整音量或主题，管理窗口，并按文件内容检索本地资料。
- **技术支持**：通过预置专家查询社区文档和开发资料，辅助排查问题。
- **能力扩展**：通过技能和 MCP 服务为智能体添加工具。

![BiBit 主界面](images/chat-main-window.png)

---

### 4.1 名称含义

BiBit 中的 **Bi** 取自 Bianbu，**Bit** 表示信息的基本单位“比特”。

---

### 4.2 产品定位

| 维度 | BiBit |
| --- | --- |
| 核心定位 | **Bianbu 原生系统助理**，Bianbu 的 Agent 交互入口 |
| 服务对象 | **开发者 + 系统用户** |
| 核心能力 | **任务编排 + 系统托管 + 本地文件检索** |
| 技术路线 | **端侧能力优先 + 端云协同** |
| 开发者能力 | 复用系统服务，开发和扩展智能体 |

---

### 4.3 产品架构

BiBit 自上而下构建于统一的技术底座之上：窗口、托盘、快捷键等桌面集成由客户端处理；Agent 工具调用经 Runtime 与安全策略约束，遵守设备权限。

![BiBit 产品架构](images/bibit_arch_v04.png)

此图展示整体架构。当前桌面版本的快速对话仅支持键盘输入。

---

### 4.4 核心功能

| 功能模块 | 说明 |
| --- | --- |
| 端侧意图识别 | 规则与端侧能力优先完成明确设备操作的意图识别，低时延、端侧闭环，复杂任务自动拆解 |
| 系统操控 | 自然语言执行系统操作：文件、窗口、网络、音量、主题等；软件安装、环境搭建、系统配置等任务按步骤确认并反馈结果 |
| 本地文件检索 | 按文件名、元数据或内容检索文件，可打开文件、定位目录或请求生成摘要。 |
| 任务编排 | 复合任务通过 Skill 调用链编排，展示步骤、进度与失败结果；跨应用操作调用可用工具 |
| 文件解析 | 本地解析 PDF、Word、图片等文档，支持 PDF → Markdown 等格式转换，解析结果可直接检索与引用 |
| 截图理解 | 快捷截图问 BiBit，图片即输入；可预览、删除或替换截图，上传前确认 |
| 能力中心 | 从社区安装技能，扩展知识库或创建自定义技能。 |
| 开发者支持 | 查询进迭时空社区知识库，引用技术文档，使用预置技能和编程工具辅助开发与测试。 |
| 日程与提醒 | 与系统日历联动，对话创建日程、到点提醒、免打扰时段管理 |
| 记忆与个性化 | 开启记忆后，可保存用户称呼、常用偏好和开发习惯，并参考近期对话摘要，让后续回答更贴合用户需求；支持设置保留时长、清除及导入导出记忆 |
| 安全与隐私 | 按任务风险请求授权，隔离进程、文件和网络访问，并按策略检测敏感信息。 |

---

### 4.5 典型任务

- **控制系统**：输入“调暗屏幕”或“打开终端”，按提示确认需要授权的操作。
- **检索资料**：输入“查找上个月关于 Agent 调度的文档”，从结果中打开文件或定位所在目录。
- **排查问题**：运行 `bibit --doctor` 检查环境。需要进一步分析时，先移除日志中的密钥和个人信息。
- **执行多步任务**：使用技能检查运行环境、确认安装并验证结果，在对话中查看执行进度。
- **保留偏好**：开启记忆后，BiBit 可参考已保存的称呼、偏好和近期对话摘要。

---

### 4.6 快速开始

| 使用入口 | 操作 | 适用场景 |
| --- | --- | --- |
| 托盘图标 | 点击任务栏 BiBit 图标，打开快速对话 | 鼠标用户 |
| CLI | `bibit` 或 `bibit "你的问题"`；`bibit --doctor` | 开发者终端 |

---

完整安装与使用说明见 [BiBit 用户指南](bibit/index.md)，也可从[快速开始](bibit/quickstart.md)进入。
