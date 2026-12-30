---
sidebar_position: 3
---

# Hermes Agent (Cloud Compute)

**Hermes Agent** is an open-source AI agent framework that supports multiple LLM providers. It offers capabilities such as tool calling, scheduled tasks, MCP protocol support, and web access, and can be used from a terminal CLI or integrated into messaging platforms such as Telegram and Discord.

## Platform Support

| Platform & OS         | Supported |
| --------------------- | --------- |
| K1 Buildroot          | ❌ No     |
| K1 OpenHarmony        | ❌ No     |
| K1 Bianbu LXQt/GNOME  | ✅ Yes    |
| K3 Buildroot          | ❌ No     |
| K3 OpenHarmony        | ❌ No     |
| K3 Bianbu LXQt/GNOME  | ✅ Yes    |

## Installation

### Option 1: `apt` Installation (Recommended)

Install it directly through `apt` on Bianbu OS:

```bash
sudo apt update
sudo apt install hermes-agent
```

After installation, you can run the `hermes` command directly without any additional environment configuration.
![Hermes Agent interface](../../../static/hermes/hermes-agent.png)

### Option 2: Source Installation (For Developers)

This method is intended for users who need to modify the codebase or contribute to development.

#### Prerequisites

- Python 3.11+ (uv will download it automatically)
- `libffi8` (runtime library, included in the system)
- `libffi-dev` headers (see Step 3)

#### 1. Clone the Repository

```bash
git clone https://github.com/NousResearch/hermes-agent.git "$HOME/hermes-agent"
cd "$HOME/hermes-agent"
```

#### 2. Install uv

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc
```

#### 3. Prepare libffi Development Files

First, run `dpkg-query -W libffi-dev` to check whether the package is installed. If it is not installed and you have administrator privileges, run:

```bash
sudo apt install libffi-dev
```

If you do not have administrator privileges, you can extract the package in a user-accessible directory. The following commands change directories within a subshell, leaving you in the project directory afterward. Ensure that the system runtime library `libffi8` is installed.

```bash
ffi_dir=$(mktemp -d) && (
  cd "$ffi_dir" && apt-get download libffi-dev &&
  dpkg-deb -x libffi-dev_*.deb .
)
export CPATH="$ffi_dir/usr/include/riscv64-linux-gnu${CPATH:+:$CPATH}"
export LIBRARY_PATH="$ffi_dir/usr/lib/riscv64-linux-gnu${LIBRARY_PATH:+:$LIBRARY_PATH}"
export PKG_CONFIG_PATH="$ffi_dir/usr/lib/riscv64-linux-gnu/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
```

Verify that the extraction completed successfully. If the temporary directory or environment variables are no longer available, repeat the steps above before rebuilding the dependencies.

#### 4. Create a Virtual Environment and Install Dependencies

Continue from the source root directory specified in Step 1. If you have opened a new terminal, run `cd "$HOME/hermes-agent"` first.

```bash
uv venv venv --python 3.11
source venv/bin/activate

uv pip install -e ".[cron,cli,dev,mcp,web]"
```

> The `voice` and `messaging` extras have limitations on `riscv64`. See [Unavailable Features](#unavailable-features) for details.

## Configuration

### 1. Configure the API Key

Edit `~/.hermes/.env` (generated automatically on first run, or create it manually). The following example uses the MiniMax China endpoint.

```env
MINIMAX_CN_API_KEY=your_key_here
MINIMAX_CN_BASE_URL=https://api.minimaxi.com/v1
```

For a source installation, you can also edit the `.env` file directly under the project directory:

```bash
test -e .env || cp .env.example .env
```

### 2. Configure the Model

Edit `~/.hermes/config.yaml` (generated automatically on first run, or create it manually):

```yaml
model:
  default: MiniMax-M2.7-highspeed
  provider: custom
  base_url: https://api.minimaxi.com/v1
  api_mode: chat_completions

custom_providers:
- name: minimax-cn
  base_url: https://api.minimaxi.com/v1
  api_key: your_key_here
  api_mode: chat_completions
  model: MiniMax-M2.7-highspeed
```

> The MiniMax API accepts only the plain model name, for example `MiniMax-M2.7-highspeed`. Provider-prefixed formats such as `minimax-cn/MiniMax-M2.7-highspeed` are not supported.

## Start the Agent

For an **`apt` installation**, run:

```bash
hermes
```

For a **source installation**, activate the virtual environment each time you open a new terminal:

```bash
cd "$HOME/hermes-agent"
source venv/bin/activate
hermes
```

## Supported LLM Providers

Set the corresponding key in `.env` to switch providers.

| Provider          | Environment Variable   |
| ----------------- | ---------------------- |
| OpenRouter        | `OPENROUTER_API_KEY`   |
| Google Gemini     | `GOOGLE_API_KEY`       |
| Kimi / Moonshot   | `KIMI_API_KEY`         |
| MiniMax (Global)  | `MINIMAX_API_KEY`      |
| MiniMax (China)   | `MINIMAX_CN_API_KEY`   |
| GLM / z.ai        | `GLM_API_KEY`          |
| Hugging Face      | `HF_TOKEN`             |

## Unavailable Features

The following features are currently unavailable because of `riscv64` platform limitations:

| Feature                        | Reason                                                                               |
| ------------------------------ | ------------------------------------------------------------------------------------ |
| `voice` (speech recognition)   | No `riscv64` wheel is available for `ctranslate2`, which prevents its dependent package `faster-whisper` from being installed. |
| Local STT (speech-to-text)     | Same as above. |
| `messaging` Discord encryption | `pynacl` requires `cffi` to be compiled and was skipped during installation due to issues with the `libffi` headers. |

## Messaging Feature (Optional)

The `messaging` feature allows Hermes Agent to connect to messaging platforms such as Telegram, Discord, Slack, WhatsApp, Signal, and Matrix. After configuring the bot token for the target platform, you can interact with the agent directly from those applications.

To enable messaging in a source installation, first prepare the `libffi` development files as described in Step 3, then run the following commands:

```bash
cd "$HOME/hermes-agent"
source venv/bin/activate

uv pip install -e ".[messaging]"
```

Start the messaging gateway:

```bash
hermes gateway
```
