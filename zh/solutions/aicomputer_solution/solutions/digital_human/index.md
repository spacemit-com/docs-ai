---
title: 数字人
sidebar_position: 6
---

# 数字人

**面向场景**　产品讲解、展厅播报和课程制作都可以用数字人呈现。讲解内容更新后，更换语音即可生成新版视频。

**方案概述**　数字人（Avatar）以录音或合成语音为输入，通过人物专属模型生成与语音对应的口型，再将人物画面和语音合成为视频。视频生成在 SpacemiT K3 本地完成。

**功能特性**

![数字人产品形态示意图](../../../static/aicomputer_solution/digital_human_product.svg)

- 内置“函姐”和“进迭小哥”两个人物，各有配套的口型模型和 750 帧画面素材，下载后即可使用。
- 使用 SpacemiT EP 加速口型生成，使用硬件编码器输出视频。在 K3 Bianbu 上的渲染速度约为 29 FPS，高于输出视频的 25 FPS。
- 输入 16 kHz 单声道 WAV 语音，输出带声音的 MP4 或 PNG 图片序列，提供命令行、Python 和 C++ 接口。

**配套 Demo**

- [数字人使用指南](user_guide.md)
- [Avatar 组件源码](https://github.com/spacemit-com/model-zoo-avatar)
