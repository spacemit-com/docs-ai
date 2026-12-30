---
sidebar_position: 4
---

# DeepSeek Harness

## Overview

**DeepSeek Harness** is an open-source agent runtime framework developed by DeepSeek. It provides a web interface that connects to cloud models to perform tasks such as code generation, file editing, command execution, and issue resolution.
This guide describes how to install and run DeepSeek Harness on a K3 device running Bianbu.

## Platform Support

The installation and startup procedures described in this guide have been verified on a K3 device running the Bianbu LXQt desktop environment.

## 1. Installation

### 1.1 Install Dependencies

Open a terminal on K3 and run:

```bash
sudo apt update
sudo apt install -y npm bubblewrap build-essential python3
```

Check the Node.js version:
```bash
node -v
```

Use Node.js 22.19.0 or a later 22.x release. Node.js 24 or later is also supported. This page was tested with Node.js 22.22.0.

### 1.2 Install DeepSeek Harness

Create a dedicated directory and install the specified version:

```bash
mkdir -p "$HOME/deepseek-harness-k3"
cd "$HOME/deepseek-harness-k3"
npm install --save-exact @deepseek-ai/dsh@0.1.0-rc.6
```

The initial installation requires an internet connection to download the complete dependency tree and may compile a few native modules. In our test on K3 with a cold cache, installation took approximately 22 minutes. The actual duration depends on network, storage, and cache conditions. High CPU usage or a period without new output does not necessarily indicate a failure. Avoid repeatedly interrupting the installation.

Keep the generated `package-lock.json` file. It records the exact dependency versions resolved during installation.

### 1.3 Run DeepSeek Harness

Run the following command to start the DeepSeek Harness web service:

```bash
node --expose-internals "$HOME/deepseek-harness-k3/node_modules/.bin/dsh" web
```

The following output indicates that the web service is running:

```text
dsh web: http://127.0.0.1:3080
```

Keep the terminal running, then open this address in the device browser:
```text
http://127.0.0.1:3080
```

Configure the API key in the web interface, then create a new session and send a test message. Once you receive a response, DeepSeek Harness is ready to use.

![DeepSeek Harness web interface](../../../static/ds_harness_00.png)

To start DeepSeek Harness from any directory, follow the instructions in the appendix to create the user-level `dsh` command.

## Appendix

### Create the `dsh` Command

Run the following commands to create a user-level `dsh` command. If `~/.local/bin/dsh` already exists, inspect and back up the existing file first.

```bash
mkdir -p "$HOME/.local/bin"

printf '%s\n' \
  '#!/bin/sh' \
  'exec node --expose-internals "$HOME/deepseek-harness-k3/node_modules/.bin/dsh" "$@"' \
  > "$HOME/.local/bin/dsh"

chmod 755 "$HOME/.local/bin/dsh"
export PATH="$HOME/.local/bin:$PATH"
```

The `export` command above modifies the search path only for the current terminal session. In a new terminal, run `command -v dsh` first. If there is no output, add `$HOME/.local/bin` to your user's `PATH`, then verify the version.

```bash
dsh --version
```

This output confirms that the command is configured correctly:

```text
0.1.0-rc.6
```
