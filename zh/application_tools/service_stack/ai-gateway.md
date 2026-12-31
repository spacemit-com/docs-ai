---
sidebar_position: 1
---

# AI Gateway

AI Gateway 在单台设备上提供统一的 HTTP 和 WebSocket 接口。应用可通过网关调用语音识别（ASR）、语音合成（TTS）、语音活动检测（VAD）、视觉、对话、图文理解、向量化和重排序等能力。对话接口兼容 OpenAI 的请求格式。

## 安装与检查

以下步骤以 K3 的 Bianbu 系统为例。先确认 apt 软件源提供 `spacemit-ai-gateway`，且设备可访问安装脚本所用的 Python 包源。安装后检查后端与控制台服务。

```bash
sudo apt update
sudo apt install spacemit-ai-gateway curl
systemctl status spacemit-ai-gateway spacemit-ai-gateway-frontend --no-pager
curl -fsS http://127.0.0.1:18790/healthz
```

| 服务 | 默认端口 | 用途 |
| --- | --- | --- |
| `spacemit-ai-gateway` | 18790 | 接收 HTTP 和 WebSocket 请求，管理模型 |
| `spacemit-ai-gateway-frontend` | 8326 | 提供浏览器控制台 |

在设备浏览器中打开 `http://127.0.0.1:8326/console/`。从其他电脑访问时，将地址中的 `127.0.0.1` 换成设备 IP。下列命令在设备终端执行，使用默认的本机访问配置。若已启用鉴权，请按网关配置为请求添加认证信息。`/healthz` 用于检查网关服务，模型是否已下载和加载需另查模型列表。

## 调用示例

### 文本对话

先查询 LLM 模型列表，确认所需的模型 ID 和 `status`。

```bash
curl -fsS http://127.0.0.1:18790/v1/llm/models
```

以预设模型 `qwen3-0.6b-q4_0` 为例。若状态为 `available`，执行第一条命令发起后台下载。若已在下载，只需重复执行第二条命令查询进度。

```bash
curl -fsS -X POST http://127.0.0.1:18790/v1/llm/models/qwen3-0.6b-q4_0/download
curl -fsS http://127.0.0.1:18790/v1/llm/models/qwen3-0.6b-q4_0/download
```

状态为 `downloaded` 或 `loaded` 后再发送请求。首次推理会按需加载已下载的模型。`stream` 为 `false` 时，服务生成完整回复后一次返回。使用其他模型时，请同步替换 URL 和请求体中的模型 ID。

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

语音识别和语音合成示例使用网关配置的语音模型。首次调用可能触发下载，需保证网络可用。下载示例音频后，按表单上传 WAV 文件并指定语言。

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

网关检查请求权限、模型状态、可用内存和并发限制，再为任务分配计算资源。它负责模型的加载、切换和卸载。应用通过统一的网关端口选择模型，本地推理实例使用各自的后端端口。启用 [Router](router.md) 后，可在集群中选择目标设备。

- **健康检查失败**时，运行 `journalctl -u spacemit-ai-gateway -n 50 --no-pager` 查看最近的启动日志。
- **模型未就绪**时，`model_not_downloaded` 表示需要先下载模型，`model_downloading` 表示下载仍在进行。下载状态为 `error` 时，检查返回的 `error_code` 和 `error_message`。
- **服务正常但调用失败**时，检查请求中的模型 ID、可用能力和模型依赖。可在设备上打开 `http://127.0.0.1:18790/docs` 核对当前版本的接口。
- **收到 HTTP 429** 时，降低并发数，按服务返回的重试提示重新提交。

接口与配置以安装版本的 [AI Gateway 文档](https://github.com/spacemit-com/ai-gateway/blob/main/README.md) 为准。
