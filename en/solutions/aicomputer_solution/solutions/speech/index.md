---
title: Speech Intelligence
sidebar_position: 3
---

# Speech Intelligence

**Use cases**　Customer service, meeting transcription, and speech quality inspection need low-latency transcription across multiple streams while keeping audio on-device.

**Overview**　A single edge CPU concurrently schedules ASR, TTS, translation, and meeting summarization models. An online Zipformer and offline Qwen3-ASR pipeline provides fast initial results followed by sentence-level correction, entirely on-device.

**Features**

![Speech intelligence product flow](../../../static/aicomputer_solution/speech_product.png)

- 1–8 concurrent streams with process isolation and online Zipformer plus offline Qwen3-ASR recognition
- Target online frame latency of about 50 ms and offline RTF ≤ 0.4
- Concurrent scheduling of VAD, ASR, speaker recognition, translation, and TTS models

**Related demos**

- [Multi-stream ASR](../../multi_stream_asr.md)
- [Yumeet intelligent meeting assistant](../../yumeet.md)
