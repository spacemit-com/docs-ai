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

<img src="images/architecture.svg" alt="AI Computer 整体架构：场景方案层、功能 SDK 层、Agent OS 与 AI Infra 软件层" style={{ width: '100%', display: 'block' }} />

<table style={{ width: '100%', tableLayout: 'fixed' }}>
  <colgroup>
    <col style={{ width: '24%' }} />
    <col style={{ width: '76%' }} />
  </colgroup>
  <thead>
    <tr><th>层次</th><th>核心能力</th></tr>
  </thead>
  <tbody>
    <tr><td>场景解决方案</td><td>提供视觉分析、语音交互、本地知识库、AI NAS 和数字人应用。</td></tr>
    <tr><td><a href="/community/document/info?nodepath=ai/solutions/aicomputer_solution/solutions/bianbu_agentic/index.md&lang=zh">Bianbu Agentic</a> 与 <a href="/community/document/info?nodepath=ai/application_tools/ai-sdk.md&lang=zh">AI SDK</a></td><td>管理智能体任务、记忆和权限，为应用提供模型和工具调用接口。</td></tr>
    <tr><td><a href="/community/document/info?nodepath=ai/application_tools/ai-infra.md&lang=zh">AI Infra</a></td><td>管理模型，调度推理引擎。</td></tr>
    <tr><td>芯片算力</td><td>K 系列 RISC-V AI CPU 提供计算和多媒体处理能力。</td></tr>
  </tbody>
</table>

## 解决方案与应用 Demo

### 场景与平台方案

[浏览全部解决方案](solutions/index.md)

<table style={{ width: '100%', tableLayout: 'fixed' }}>
  <colgroup>
    <col style={{ width: '46%' }} />
    <col style={{ width: '20%' }} />
    <col style={{ width: '34%' }} />
  </colgroup>
  <thead>
    <tr><th>任务</th><th>推荐方案</th><th>配套示例与指南</th></tr>
  </thead>
  <tbody>
    <tr><td>让智能体长期运行，控制工具和文件访问权限</td><td><a href="/community/document/info?nodepath=ai/solutions/aicomputer_solution/solutions/bianbu_agentic/index.md&lang=zh">Bianbu Agentic</a></td><td><a href="/community/document/info?nodepath=ai/solutions/aicomputer_solution/solutions/bianbu_agentic/bibit/quickstart.md&lang=zh">BiBit 快速上手</a></td></tr>
    <tr><td>实时检测多路画面，或按描述查找录像片段</td><td><a href="/community/document/info?nodepath=ai/solutions/aicomputer_solution/solutions/edge_vision/index.md&lang=zh">边缘视觉智能</a></td><td><a href="/community/document/info?nodepath=ai/solutions/aicomputer_solution/solutions/edge_vision/multi_stream_vision.md&lang=zh">多路视频分析</a> · <a href="/community/document/info?nodepath=ai/solutions/aicomputer_solution/solutions/edge_vision/seewise.md&lang=zh">见智</a></td></tr>
    <tr><td>并行转写多路音频，或整理会议纪要</td><td><a href="/community/document/info?nodepath=ai/solutions/aicomputer_solution/solutions/speech/index.md&lang=zh">语音智能</a></td><td><a href="/community/document/info?nodepath=ai/solutions/aicomputer_solution/solutions/speech/multi_stream_asr.md&lang=zh">多路语音识别</a> · <a href="/community/document/info?nodepath=ai/solutions/aicomputer_solution/solutions/speech/yumeet.md&lang=zh">与会</a></td></tr>
    <tr><td>把扫描件转成可编辑文档，或针对私有资料提问</td><td><a href="/community/document/info?nodepath=ai/solutions/aicomputer_solution/solutions/knowledge_base/index.md&lang=zh">本地知识库</a></td><td><a href="/community/document/info?nodepath=ai/solutions/aicomputer_solution/solutions/knowledge_base/file2md.md&lang=zh">File2MD</a> · <a href="/community/document/info?nodepath=ai/solutions/aicomputer_solution/solutions/knowledge_base/zenow.md&lang=zh">知了</a></td></tr>
    <tr><td>在家庭或办公存储设备上检索照片、视频和文件</td><td><a href="/community/document/info?nodepath=ai/solutions/aicomputer_solution/solutions/ai_nas/index.md&lang=zh">AI NAS</a></td><td><a href="/community/document/info?nodepath=ai/solutions/aicomputer_solution/solutions/ai_nas/ainas.md&lang=zh">AI NAS 开发指南</a></td></tr>
    <tr><td>用语音驱动人物口型，生成数字人视频</td><td><a href="/community/document/info?nodepath=ai/solutions/aicomputer_solution/solutions/digital_human/index.md&lang=zh">数字人</a></td><td><a href="/community/document/info?nodepath=ai/solutions/aicomputer_solution/solutions/digital_human/user_guide.md&lang=zh">数字人使用指南</a></td></tr>
  </tbody>
</table>

### 独立应用 Demo

[浏览全部应用 Demo](demos/index.md)

<table style={{ width: '100%', tableLayout: 'fixed' }}>
  <colgroup>
    <col style={{ width: '46%' }} />
    <col style={{ width: '20%' }} />
    <col style={{ width: '34%' }} />
  </colgroup>
  <thead>
    <tr><th>任务</th><th>应用分类</th><th>使用指南</th></tr>
  </thead>
  <tbody>
    <tr><td>在终端或 Web 界面调用云端模型，验证编程和任务执行能力</td><td><a href="/community/document/info?nodepath=ai/solutions/aicomputer_solution/demos/ai_agent/index.md&lang=zh">AI Agent 应用</a></td><td><a href="/community/document/info?nodepath=ai/solutions/aicomputer_solution/demos/ai_agent/claude.md&lang=zh">Claude Code</a> · <a href="/community/document/info?nodepath=ai/solutions/aicomputer_solution/demos/ai_agent/openclaw.md&lang=zh">OpenClaw</a> · <a href="/community/document/info?nodepath=ai/solutions/aicomputer_solution/demos/ai_agent/hermes.md&lang=zh">Hermes</a> · <a href="/community/document/info?nodepath=ai/solutions/aicomputer_solution/demos/ai_agent/ds_harness.md&lang=zh">DeepSeek Harness</a></td></tr>
    <tr><td>评估模型推理性能</td><td><a href="/community/document/info?nodepath=ai/solutions/aicomputer_solution/demos/other/index.md&lang=zh">其他应用 Demo</a></td><td><a href="/community/document/info?nodepath=ai/solutions/aicomputer_solution/demos/other/ailab.md&lang=zh">SpacemiT AI Lab</a></td></tr>
    <tr><td>创建和管理数字员工</td><td><a href="/community/document/info?nodepath=ai/solutions/aicomputer_solution/demos/other/index.md&lang=zh">其他应用 Demo</a></td><td><a href="/community/document/info?nodepath=ai/solutions/aicomputer_solution/demos/other/agentforce.md&lang=zh">点将（Agentforce）</a></td></tr>
  </tbody>
</table>

## 目录层级

<img src="images/directory.svg" alt="AI Computer 文档目录：六类解决方案及配套示例、AI Agent 应用和其他应用 Demo" style={{ width: '100%', display: 'block' }} />
