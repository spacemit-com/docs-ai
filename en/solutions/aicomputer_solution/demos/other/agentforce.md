---
sidebar_position: 2
---

# AgentForce

**AgentForce** is a digital employee management platform built on Hermes Agent and OpenClaw. Through its web interface, users can create digital employees, configure their individual roles, memory, and skills, and assign tasks through conversations.

## Platform Support

| Platform & OS         | Supported |
| --------------------- | --------- |
| K1 Buildroot          | ❌ No     |
| K1 OpenHarmony        | ❌ No     |
| K1 Bianbu LXQt/GNOME  | ✅ Yes     |
| K3 Buildroot          | ❌ No     |
| K3 OpenHarmony        | ❌ No     |
| K3 Bianbu LXQt/GNOME  | ✅ Yes    |

## Key Features

- **Digital Employee Management**: Create, edit, and delete AI employees, each with an independent personality, memory, and skill set
- **Seven Employee Templates**: Product Manager, Code Documentarian, Schedule Manager, Security Engineer, Contract Reviewer, Meituan Coupon Assistant, and Competitive Intelligence Analyst
- **Multi-Employee Parallelism**: Manage multiple employees simultaneously with one-click switching
- **Streaming Conversations**: SSE-based real-time streaming responses with tool calling and approval workflows
- **Multi-Model Support**: Compatible with OpenAI, Anthropic, MiniMax, Kimi, OpenRouter, and custom endpoints
- **Scheduled Tasks (coming soon)**: Employees will be able to run scheduled tasks in the background and send notifications with the results.
- **File Management**: Built-in workspace file browser with preview, editing, and upload capabilities
- **Autonomous Learning**: Employees automatically accumulate memories and skills across sessions

## Technical Architecture

AgentForce uses a frontend/backend separation architecture:

![AgentForce Architecture](../../../static/agentforce/agentforce-arch.png)

```text
Browser (Vue 3 + Vite frontend)
    ↓ HTTP REST + SSE
Node.js Server (port 8881) — Static file serving + API proxy
    ↓ HTTP REST
Python Backend (port 8787) — AgentForce WebUI
    ↓ Python calls
Hermes Agent / OpenClaw (AI Engine)
    ↓ API calls
LLM Providers (OpenAI / Anthropic / MiniMax / etc.)
```

**Backend**: Python 3.12+, using the standard-library `HTTPServer` with no framework dependency; lightweight and efficient

**Frontend**: Vue 3 + Vite (TypeScript), with the Ant Design Vue component library

**Communication**: HTTP REST for CRUD operations and SSE for real-time streaming responses

**Data Storage**: Local JSON files; no database required

## Installation

### Option 1: `apt` Installation (Recommended)

Use APT to install AgentForce on Bianbu. After updating the package index, check that `apt-cache policy` lists a candidate version. If no candidate is available, check your system version and enabled repositories before proceeding.

```bash
sudo apt update
apt-cache policy bianbu-agentforce
sudo apt install bianbu-agentforce
```

The service starts automatically after installation. Open `http://127.0.0.1:8881` in a browser on the board.

### Option 2: Source Installation (For Developers)

This method is for developers who have access to the project repository. If you do not have access, use the APT installation method above.

#### 1. Get the Source Code

Clone the project using the repository URL provided by the maintainers. From the root of the cloned repository, switch to the `hermesClaw` branch:

```bash
git checkout hermesClaw
```

#### 2. Install Dependencies

Create a virtual environment in the project root. If `venv` is unavailable, install `python3-venv` first.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

#### 3. Start the Service

For development and debugging, start the backend locally first. If the APT-installed service is already running, do not start another instance on the same port.

```bash
python server.py
```

By default, the backend listens only on the local machine on port 8787. If LAN access is necessary, stop the current process, set an access password, and restrict access before restarting the service as described under [Environment Variables](#environment-variables).

## First-Time Setup: Installation Wizard

After installing through APT, open `http://127.0.0.1:8881` on the development board. If you started the backend from source as described above, the default address is `http://127.0.0.1:8787`. On first access, follow the setup wizard to complete the following steps:

1. **Agent Platform Selection** — Select Hermes Agent or OpenClaw
2. **Environment Detection & Installation** — Detect installation status automatically; install with a sudo password if needed
3. **Model Engine Configuration** — Select SpacemiT Engine or a custom API
4. **Employee Template Selection** — Select from seven preset templates
5. **Employee Customization** — Edit name, description, and emoji avatar
6. **Configuration Review** — View summary and toggle capability switches
7. **Complete** — Automatically navigate to the employee chat page

## Employee Templates

| Template | Avatar | Use Case |
| -------- | ------ | -------- |
| Product Manager | 🧑‍💼 | Requirements analysis, product planning, user research |
| Code Documentarian | 🧑‍💻 | Code comments, documentation generation, architecture explanation |
| Schedule Manager | 📅 | Schedule planning, reminders, time management |
| Security Engineer | 🔒 | Code audits, vulnerability detection, security recommendations |
| Contract Reviewer | 📄 | Contract clause analysis, risk identification |
| Meituan Coupon Assistant | 🍔 | Coupon information lookup and push notifications |
| Competitive Intelligence Analyst | 🔍 | Competitor analysis, market research |

Each employee can be customized with a name, description, avatar, and the following capability toggles:

| Capability | Description |
| ---------- | ----------- |
| Web Search | Access online information in real time |
| Long-term Memory | Retain user preferences and context across sessions |
| Autonomous Execution | Execute terminal commands (requires approval) |
| Knowledge Base Integration | Read and write workspace files |

## Configuration

### Environment Variables

| Variable | Default | Description |
| -------- | ------- | ----------- |
| `HERMES_WEBUI_HOST` | `127.0.0.1` | Bind address; use `0.0.0.0` for LAN access |
| `HERMES_WEBUI_PORT` | `8787` | Backend port |
| `HERMES_WEBUI_PASSWORD` | None | Access password (optional) |
| `HERMES_WEBUI_STATE_DIR` | `~/.hermes/webui` | Data storage directory |
| `HERMES_HOME` | `~/.hermes` | Hermes home directory |

### Model Configuration

For **Hermes Agent mode**, edit `~/.hermes/profiles/emp-xxx/config.yaml`:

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

Store API keys in the `.env` file in the same directory:

```env
MINIMAX_CN_API_KEY=your_key_here
MINIMAX_CN_BASE_URL=https://api.minimaxi.com/v1
```

### Supported LLM Providers

| Provider | Environment Variable |
| -------- | -------------------- |
| OpenAI | `OPENAI_API_KEY` |
| Anthropic | `ANTHROPIC_API_KEY` |
| MiniMax (Global) | `MINIMAX_API_KEY` |
| MiniMax (China) | `MINIMAX_CN_API_KEY` |
| Kimi / Moonshot | `KIMI_API_KEY` |
| OpenRouter | `OPENROUTER_API_KEY` |
| Custom OpenAI-compatible endpoint | Configure in config.yaml |

## Main Interface

- **Employee Panel**: Lists all digital employees and supports adding, editing, and deletion
- **Chat Interface**: Provides real-time streaming conversations with the selected employee, with tool execution progress shown inline
- **Approval Workflow**: Displays confirmation prompts for sensitive operations such as terminal commands and file writes
- **Session Management**: Supports browsing conversation history, search, archiving, and export
- **File Browser**: Provides workspace file management with preview and editing support
- **Skills & Memory**: Displays and manages the skills and long-term memory accumulated by each employee
- **Scheduled Tasks**: Supports creation and monitoring of background cron jobs

## Example: Configure a Digital Employee on K3 Pico-ITX

The following steps apply to a K3 Pico-ITX development board running Bianbu LXQt.

### Step 1: Verify the Installation

If this is your first time using AgentForce, complete the APT installation steps in [Installation](#installation). If AgentForce is already installed, check the backend service status directly:

```bash
systemctl status bianbu-agentforce.service --no-pager
ss -ltn 'sport = :8881 or sport = :8787'
```

Confirm that the backend is running and that the frontend proxy is listening on port 8881 before opening the management page. If only port 8787 is listening, check whether the frontend proxy has started.

### Step 2: Open AgentForce

Once installation is complete, open a browser and navigate to:

```text
http://127.0.0.1:8881/#/onboarding
```

The guided installation wizard launches automatically.
![AgentForce Installation Wizard](../../../static/agentforce/agentforce-onboarding.png)

### Step 3: Install the Agent Package

The wizard automatically detects the agent runtime environment. If it is not yet installed, click **Install** and enter the sudo password to authorize installation of the `hermes-agent` package.

Wait for the installation to finish. This usually takes approximately 1–3 minutes, and real-time logs are displayed on the page.
![Install Agent Package](../../../static/agentforce/agentforce-install-agent.png)
![Installation Progress](../../../static/agentforce/agentforce-install-progress.png)

### Step 4: Configure the Model

Enter the API details for your LLM provider. The following example shows the configuration fields:

| Field | Value |
| ----- | ----- |
| API Key | `sk-cp-vkEj751v_1aM***********************************` |
| Base URL | `https://api.minimax.com/v1` |
| Model Name | `MiniMax-M2.7` |

> Enter the API key supplied by your selected provider. If your environment supports a trial key, follow the on-screen instructions.
![Configure Model](../../../static/agentforce/agentforce-config-model.png)

![Configure Model Confirmation](../../../static/agentforce/agentforce-config-model2.png)

### Step 5: Select and Customize a Digital Employee

Select one of the seven preset templates, or customize the name, description, and avatar to create a custom digital employee.
![Select Employee Template](../../../static/agentforce/agentforce-select-employee.png)

![Customize Digital Employee](../../../static/agentforce/agentforce-customize-employee.png)

### Step 6: Start Chatting

Once the chat page is opened, tasks can be assigned to the digital employee. The agent continues exploring solutions until the task is completed or human approval is required.
![Chat Interface](../../../static/agentforce/agentforce-chat.png)

**Approval Workflow**: When the agent needs to run a terminal command or perform another sensitive operation, an approval dialog appears. The operation can be allowed once, allowed for the session, or denied.
![Approval Dialog](../../../static/agentforce/agentforce-approval.png)

> If streaming output fails, the cause may be a frontend issue. Report it through the issue tracker.

### Example Use Cases

The following examples show how different roles can use AgentForce. Adapt the prompts to your needs.

**Product Manager**

> Compare the target users, core features, and pricing of the following products. List your information sources and generate an analysis report.

**QA Engineer**

> Q: Analyze the edge cases in this code and generate test cases

**Technical Writer**

> Q: Generate API reference documentation from the following code

**Developer — Scenario 1: Research an open-source project**

> Q: Research the system architecture and principles of sherpa-onnx

**Developer — Scenario 2: Research a hardware platform**

> Describe the hardware architecture and AI instructions of the SpacemiT K3 A100 and provide programming examples.

### FAQ

**Context limit warning**

After an extended conversation, the page may display "⚠ Context approaching limit, consolidating memory." Wait 1–3 minutes for the agent to automatically compress the context, and then continue the conversation without restarting the session.

**Reporting issues**

When reporting an issue, provide the system version, application version, steps to reproduce, and error messages. Remove credentials and personal information from logs before submitting them.
