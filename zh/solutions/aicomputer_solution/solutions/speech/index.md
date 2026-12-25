---
title: 语音智能
sidebar_position: 3
---

# 语音智能

**面向场景**　智能客服、会议转写、语音质检：多路语音需要同时低延迟转写，且语音数据不能离开设备。

**方案概述**　在端侧一颗 CPU 上完成 ASR / TTS / 翻译 / 会议总结等模型的并发调度；采用「在线 Zipformer + 离线 Qwen3-ASR」两级流水线，在线快速反馈、离线逐句校正，全程本地处理。

**功能特性**

![语音智能产品形态示意图](../../../static/aicomputer_solution/speech_product.png)

- 1～8 路任意并发，进程级隔离；在线 Zipformer + 离线 Qwen3-ASR 两级识别
- 目标：在线帧时延约 50 ms、离线 RTF ≤ 0.4
- VAD + ASR + 声纹 + 翻译 + TTS 多模型并发调度

**配套 Demo**

- [多路语音识别](multi_stream_asr.md)
- [与会 Yumeet 智能会议](yumeet.md)
