---
title: Bianbu Agentic
sidebar_position: 1
---

# Bianbu Agentic

**Bianbu Agentic** 是进迭时空面向 SpacemiT K 系列（RISC-V）处理器打造的原生 Agent OS。它不是跑在开发板上的大模型对话 Demo，而是一套把 Agent 当作系统级实体来承载的软件底座：Agent 运行时、记忆、安全、意图路由、本地语义检索与桌面交互等 14 个软件组件，以 Git submodule 组织，各自带 Debian 打包进入 Bianbu 系统镜像。主仓采用 Apache-2.0 许可。

> 不是给系统加个 AI 对话应用，而是为 Agent 提供一套 Harness。

Bianbu Agentic 与 BiBit 的关系先说清楚：**Bianbu Agentic 是系统底座，BiBit 是跑在这套底座上的系统级原生 Agent**。本文先介绍 Agent OS 本身，再介绍 BiBit。

---

## 1. Bianbu Agentic 是什么

传统操作系统围绕「人打开程序」设计：进程、窗口、权限，都为人的操作服务。Agent 时代，发起操作的不再只是人，而是一个可能被攻陷、会犯错、需要被约束的软件实体——它需要一套新的系统底座。

Bianbu Agentic 从**安全、记忆、端云协同、运行时**出发，为 Agent 设计了一整套系统能力，运行于 Bianbu 系统之上，与 RISC-V CPU 硬件深度适配。

我们为什么做 Agent OS：

- **生态空缺**：今天 Agent 的 Harness 与 Runtime 封装在各自的应用中，桌面系统与手机系统也各自向 Agent OS 演进；RISC-V 生态还缺少一套可用的端侧 Agent 系统底座，让能力可复用、体验可一致、生态可扩展。
- **技术探索**：端侧 Agent 是 SpacemiT AI CPU 的核心应用场景之一。通过自研 Agent OS，把端侧推理、模型并发、记忆调度与软硬件协同优化做好，让芯片能力变成用户可感知的体验，而不只是参数表上的数字。
- **场景落地**：给开发者和用户一套开源的 Agent 运行底座，让面向各种场景的 Agent 可复用、可参考、可落地。开发者用一份声明就能定义 Agent，把精力留给业务逻辑。

---

## 2. 系统框架

### 2.1 分层模型

Bianbu Agentic 按职责自上而下分成六层：应用、运行时、能力服务、资源与工具、AI 能力栈、系统接口与底座。每一层通过标准接口对外，可单独替换、单独升级。

![Bianbu Agentic 系统框架](images/agentic_framework_cn.png)

*框架图按飞书文档的六层模式重绘。记忆子系统是独立守护进程，图中放在运行时层是按职责归类，不代表它运行在 Runtime 进程内。*

| 层级 | 职责 | 主要组件 |
| --- | --- | --- |
| 应用 · Agent | 跑在 Agent OS 上的各类应用，开发者可基于底座和 Skill 快速生产自己的 Agent | BiBit、知识问答 Agent、开发调试 Agent、个人记忆 Agent |
| 运行时 · Harness | Agent 全生命周期：会话事件流、生命周期、模型调用、Tool / Plugin 执行；安全与沙箱统一收口 | bianbu-agent-runtime、bianbu-agent-security |
| 记忆子系统 | 独立守护进程，按账号、Agent、记忆空间建立命名空间，多 Agent 数据互不可见；分 L1 会话、L2 工作、L3 长期记忆 | bianbu-agent-memory |
| 能力服务 · Services | 把底层能力包装成用户可感知的服务：意图理解与任务编排、本地知识检索；当前主要面向 Bianbu LXQt 桌面 | bibit-intent、bibit-filesearch |
| 资源与工具 · Tooling | 能力从哪里来：开放技能库一键安装，Skill / Plugin / MCP / Expert 统一管理 | bianbu-skill、agent-power-manager |
| AI 能力栈 · AI Stack | 多引擎推理适配不同硬件与模型，模型生命周期管理、多模型并发与任务感知调度、端云决策 | ai-sdk |
| 系统接口与底座 | 承载适配 RISC-V 的 OS 系统，各层通过标准接口对接 | Bianbu等系统 |

### 2.2 功能特点

#### 2.2.1 端云协同：充分复用本地算力

- **端侧闭环**：系统控制、文件检索、意图识别、推理、记忆与技能执行本地完成，断网可用，数据不出端。
- **云端兜底**：复杂推理、长上下文、专业问答按需上云。
- **K3 算力底座**：RISC-V CPU + AI 融合算力，统一内存，低时延运行 LLM / ASR / OCR。

#### 2.2.2 安全模型：纵深防御

假设执行体可能被攻陷，由系统兜底：**授权 → 隔离 → 边界 → 审计**。

- **授权**：按 L1–L4 风险分级确认，L4 强制二次确认；未授权即拒绝。
- **隔离**：Skill 独立沙箱，文件 / CPU / 内存 / 网络按策略隔离，高危系统调用默认拦截。
- **边界与审计**：控制面与执行面分离，凭据加密托管，审计防篡改，退出自动收尾。

#### 2.2.3 Runtime：把复杂性留给系统

Harness 编排 / Runtime 运行时 / Model 模型层三层解耦，可独立升级与替换。

- **生命周期**：启动、暂停、恢复、停止秒级调度，资源可控。
- **崩溃恢复**：Checkpoint 快照恢复，支持长时连续运行。
- **模型路由**：模型名随 Agent 配置，连接信息独立；单模型故障不影响运行时。

#### 2.2.4 开放能力：接入 MCP 与 SKILL

对齐 **MCP 开放协议与 SKILL.md 规范**，一份声明定义 Agent。

- **零改动接入**：标准 Skill 直接安装，现成 MCP 服务可直接调用；插件签名校验。
- **三类包形态**：`.expert` 角色包、`.skill` 能力包、`.agent` 独立应用包。
- **依赖解析**：本地缓存 → 私有仓库 → 公开仓库 → 内置兜底，失败原因明确。

---

## 3. 源码下载与构建

### 3.1 获取主仓源码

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

在 K3 设备上安装（Bianbu 系统、LXQt 桌面，确保网络连接正常）：

```bash
sudo apt update
sudo apt upgrade
sudo apt install bi-bit
```

首次安装会自动下载本地模型。之后按需添加云端大模型的 API Key，配置方法见 [模型 Provider 配置指南](user_guide/runtime/providers.md)。更多功能与操作步骤见 [BiBit 快速使用指南](user_guide/quickstart.md)。

---

# BiBit：Agent OS 上的原生 Agent

BiBit 是运行在 Bianbu Agentic 上的**系统级原生 Agent**，随 Bianbu 分发、一键安装。它不是一个大模型聊天窗口，而是把意图识别、任务编排、记忆、安全都交给底层 Agent OS，专注做好「人与系统对话」的交互入口。

除了通用的 Agent 任务编排与处理能力，BiBit 重点做了三件事：

- **基于端侧 AI 算力的系统操控**：一句话查 CPU / 内存 / 磁盘 / 温度，管网络、Wi-Fi、蓝牙、音量、主题、窗口与进程；对话、截图、划词、文件导入多入口归一；本地文件语义检索，数据不用上传云端。
- **进迭时空知识库专家**：预置技术支持与开发调试专家，社区文档、GitHub 等资源一键引用、即问即答。
- **可扩展的 Agent 能力**：预置开发调试技能，也支持标准 MCP、一键安装社区 Skill；开发者开发的 Skill / MCP 可一键部署，即刻在 BiBit 里调用。

![BiBit 主界面](images/chat-main-window.png)

---

## 1. 为什么叫 BiBit

**Bi** 取自 **Bianbu**，**Bit** 是信息的最小单元——寓意 BiBit 一点一滴地帮用户完成每一件事。两个 B（Bi + Bit）也与 Bianbu 品牌呼应，代表 BiBit 与 Bianbu 一体共生、共同成长。

---

## 2. 产品定位

| 维度 | BiBit |
| --- | --- |
| 核心定位 | **Bianbu 原生系统助理**，Bianbu 的 Agent 交互入口 |
| 服务对象 | **开发者 + 系统用户** |
| 核心能力 | **任务编排 + 系统托管 + 本地文件检索** |
| 技术路线 | **端侧能力优先 + 端云协同** |
| 开发者价值 | **核心价值（系统托管 + 二次开发）** |

**一句话定位**：Bianbu Agentic OS 是面向开发者的 Agent 系统基座，BiBit 是这个基座上的原生 Agent，为用户提供交互入口——既是普通用户的「AI 系统管家」，也是开发者的「AI 结对伙伴」。

---

## 3. 产品架构

BiBit 自上而下构建于统一的技术底座之上：窗口、托盘、快捷键等桌面集成由客户端处理；Agent 工具调用经 Runtime 与安全策略约束，遵守设备权限。

![BiBit 产品架构](images/bibit_arch_v04.png)

此图展示整体架构。当前桌面版本的快速对话仅支持键盘输入。

---

## 4. 核心功能

| 功能模块 | 说明 |
| --- | --- |
| 端侧意图识别 | 规则与端侧能力优先完成明确设备操作的意图识别，低时延、端侧闭环，复杂任务自动拆解 |
| 系统操控 | 自然语言执行系统操作：文件、窗口、网络、音量、主题等；软件安装、环境搭建、系统配置等任务按步骤确认并反馈结果 |
| 本地文件检索 | 端侧模型支持本地文件检索（文件名 + 元数据 + 内容向量化），语义搜索秒级定位文件；结果支持打开、定位目录和总结选中项 |
| 任务编排 | 复合任务通过 Skill 调用链编排，展示步骤、进度与失败结果；跨应用操作调用可用工具 |
| 文件解析 | 本地解析 PDF、Word、图片等文档，支持 PDF → Markdown 等格式转换，解析结果可直接检索与引用 |
| 截图理解 | 快捷截图问 BiBit，图片即输入；可预览、删除或替换截图，上传前确认 |
| 能力中心 | 接入社区 Skill 市场一键安装；支持知识库扩展与自定义 Skill 创建，能力持续生长 |
| 开发者支持 | 接入进迭时空社区知识库，一键引用、答疑解惑；预置多个开发和测试的 Skill，方便底层与 AI 开发；接入 VibeCoding 工具，方便用户使用 AI 开发 |
| 日程与提醒 | 与系统日历联动，对话创建日程、到点提醒、免打扰时段管理 |
| 记忆与个性化 | 开启记忆后，可保存用户称呼、常用偏好和开发习惯，并参考近期对话摘要，让后续回答更贴合用户需求；支持设置保留时长、清除及导入导出记忆 |
| 安全与隐私 | 权限控制（任务按风险分级，敏感操作需确认）、沙箱隔离（进程 / 文件 / 网络隔离）、隐私检测（敏感数据不出端） |

---

## 5. 为 Bianbu 用户带来的价值

- **自然语言操控系统** —— 「调暗屏幕」「打开终端」「切换深色主题」一句话发起并取得结果；安装、配置、Agent 与 Skill 管理按步骤确认和执行；
- **语义检索本地文件** —— 文件名 + 元数据 + 内容向量化，检索「上个月关于 Agent 调度的文档」；结果可打开、定位目录和总结；
- **降低开发与排错门槛** —— 直接问「怎么创建 Agent / 注册 Skill」，进迭知识库助手答疑并附来源；粘贴错误日志请助手分析，`bibit --doctor` 一键诊断环境；
- **工作流自动化** —— Skill 编排：环境检查 → 确认安装 → 验证结果；多步任务可以查看执行步骤、进度与失败反馈；
- **越用越懂你** —— 开启记忆后，BiBit 可以参考已保存的称呼、偏好和近期交流摘要，减少重复说明，让后续交流更连贯。

---

## 6. 快速开始

| 使用入口 | 操作 | 适用场景 |
| --- | --- | --- |
| 托盘图标 | 点击任务栏 BiBit 图标，打开快速对话 | 鼠标用户 |
| CLI | `bibit` 或 `bibit "你的问题"`；`bibit --doctor` | 开发者终端 |

---

*BiBit 随 Bianbu 系统分发，Bianbu Agentic 全栈开源，欢迎社区共建。*

完整安装与使用说明见 [BiBit 用户指南](user_guide/index.md)，也可从[快速开始](user_guide/quickstart.md)进入。
