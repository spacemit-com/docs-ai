---
sidebar_position: 1
---

# AI Gateway

AI Gateway 在单台设备上提供统一的 HTTP 和 WebSocket 接口。应用可通过网关调用语音识别（ASR）、语音合成（TTS）、语音活动检测（VAD）、视觉、对话、图文理解、向量化和重排序等能力。对话接口兼容 OpenAI 的请求格式。

## 安装与检查

在 Bianbu 上安装网关，检查后端与控制台服务。

```bash
sudo apt update
sudo apt install spacemit-ai-gateway
systemctl status spacemit-ai-gateway spacemit-ai-gateway-frontend --no-pager
curl -fsS http://127.0.0.1:18790/healthz
```

| 服务 | 默认端口 | 用途 |
| --- | --- | --- |
| `spacemit-ai-gateway` | 18790 | 接收 HTTP 和 WebSocket 请求，管理模型 |
| `spacemit-ai-gateway-frontend` | 8326 | 提供浏览器控制台 |

在设备上打开 `http://127.0.0.1:8326`，检查模型文件、模型 ID 和加载状态。下列示例假定请求从本机发出，且已配置对应模型。模型下载与依赖见 [AI SDK 模型库](model-zoo.md)。

## 调用示例

### 文本对话

将 `model` 设为本机已配置的模型 ID。`stream` 为 `false` 时，服务生成完整回复后一次返回。

```bash
curl -fsS http://127.0.0.1:18790/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3-0.6b-q4_0",
    "messages": [{"role": "user", "content": "你好，请用一句话介绍你自己。"}],
    "stream": false
  }'
```

### 语音识别

下载示例音频，按表单上传 WAV 文件并指定语言。

```bash
curl -fLO https://archive.spacemit.com/spacemit-ai/model_zoo/assets/audio/001_zh_daily_weather.wav
curl -fsS http://127.0.0.1:18790/v1/asr/recognize \
  -F file=@001_zh_daily_weather.wav -F language=zh
```

### 语音合成

将返回的音频保存为当前目录下的 `tts.wav`。

```bash
curl -fsS http://127.0.0.1:18790/v1/tts/synthesize \
  -H 'Content-Type: application/json' \
  -d '{"text":"你好，欢迎使用 SpacemiT AI Gateway","response_format":"wav"}' \
  --output tts.wav
```

视觉检测、图文对话和流式输出示例见 [AI SDK 第 4 章](ai-sdk.md#4-gateway-统一-httpws-接入层)。

## 请求与资源管理

网关检查请求权限、模型状态、可用内存和并发限制，再为任务分配计算资源。它负责模型的加载、切换和卸载。同一模型服务端口同一时间只承载一个模型服务。多机部署由 [Router](router.md) 选择目标设备。

- **健康检查失败**时，运行 `journalctl -u spacemit-ai-gateway -n 50 --no-pager` 查看最近的启动日志。
- **服务正常但调用失败**时，检查请求中的模型 ID、可用能力和模型依赖。
- **收到 HTTP 429** 时，降低并发数，按服务返回的重试提示重新提交。

接口与配置以安装版本的 [AI Gateway 文档](https://github.com/spacemit-com/ai-gateway/blob/main/README.md) 为准。
