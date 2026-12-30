---
sidebar_position: 2
---

# OpenClaw (Cloud Compute)

## Environment Requirements

- Platform: Linux RISC-V 64
- Node.js: >= 22.12.0
- Package manager: npm, included with Node.js. Neither of the two installation methods below requires pnpm.
- Hardware: SpacemiT K1 or K3 development board

## Platform Support

| Platform & OS        | Supported |
| -------------------- | --------- |
| K1 Buildroot         | ❌ No     |
| K1 OpenHarmony       | ❌ No     |
| K1 Bianbu LXQt/GNOME | ✅ Yes    |
| K3 Buildroot         | ❌ No     |
| K3 OpenHarmony       | ❌ No     |
| K3 Bianbu LXQt/GNOME | ✅ Yes    |

## Install and Configure OpenClaw

### 1. Install `nvm` for Node.js Version Management

```bash
wget -qO- https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.3/install.sh | bash
```

![nvm installation output](../../../static/image-1.png)

If the terminal reports that `nvm` cannot be found, load nvm in the current terminal:

```bash
export NVM_DIR="$HOME/.nvm"
[ -s "$NVM_DIR/nvm.sh" ] && \. "$NVM_DIR/nvm.sh"  # This loads nvm
[ -s "$NVM_DIR/bash_completion" ] && \. "$NVM_DIR/bash_completion"
source ~/.bashrc
```

### 2. Choose an Installation Method

This guide uses the RISC-V-compatible `@dengxifeng/openclaw` package, version `2026.3.8-riscv64.1`. Both installation methods use the same version.

- **Install via npm:** No manual download is required. Proceed directly to Step 3. Package information is available in the [npm registry](https://registry.npmjs.org/@dengxifeng%2fopenclaw).
- **Install from a local file:** First, [download the RISC-V installation package (.tgz)](https://registry.npmjs.org/@dengxifeng/openclaw/-/openclaw-2026.3.8-riscv64.1.tgz), transfer it to the development board, and navigate to the directory containing the file before installation.

### 3. Install Node.js 22

For the K3 development board:

```bash
NVM_NODEJS_ORG_MIRROR=https://archive.spacemit.com/nodejs/k3 nvm install 22
```

For the K1 development board:

```bash
NVM_NODEJS_ORG_MIRROR=https://archive.spacemit.com/nodejs/k1 nvm install 22
```

Then run:
```bash
nvm use 22
node --version
npm --version
```

### 4. Install OpenClaw

Depending on the installation method selected in Step 2, run one of the following two commands.

**Install via npm**

```bash
npm install -g --legacy-peer-deps @dengxifeng/openclaw@2026.3.8-riscv64.1 --registry=https://registry.npmjs.org/
```

**Install from a local file**

```bash
npm install -g --legacy-peer-deps ./openclaw-2026.3.8-riscv64.1.tgz
```

Run `openclaw --version` to verify the installation. Even when installing from a local package, npm may still require an internet connection to download dependencies.

### 5. Configure OpenClaw

Run the following command to launch the configuration wizard:

```bash
openclaw onboard
```

Follow the configuration wizard to select a model and enter the provider information. The following example uses Kimi.
![Select the Kimi model in the OpenClaw configuration wizard](../../../static/image-2.png)

After configuration is complete, the terminal displays a local access URL containing a token, for example:

```text
http://127.0.0.1:18789/#token=<generated-token>
```

Open the complete URL displayed in the terminal in a browser on the development board to access the OpenClaw Web UI. The URL contains an access token. Do not share it with others.

## Developer Guide: Building and Customizing OpenClaw

### Code Repository

[https://github.com/SpaceX-mit/openclaw-riscv64](https://github.com/SpaceX-mit/openclaw-riscv64)

### Guides

[https://github.com/SpaceX-mit/openclaw-riscv64/blob/main/BUILD_RUN_GUIDE.md](https://github.com/SpaceX-mit/openclaw-riscv64/blob/main/BUILD_RUN_GUIDE.md)

[https://github.com/SpaceX-mit/openclaw-riscv64/blob/main/PACKAGE_BUILD_COMPLETE.md](https://github.com/SpaceX-mit/openclaw-riscv64/blob/main/PACKAGE_BUILD_COMPLETE.md)

## Official References

- [OpenClaw Source Repository](https://github.com/openclaw/openclaw)
- [Official OpenClaw Documentation](https://docs.openclaw.ai/)
