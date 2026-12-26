---
sidebar_position: 1
---

# Quick Start

This guide shows you how to install BiBit on Bianbu Desktop, set up a model, and start your first conversation.

## Install BiBit

If **BiBit** already appears in your application menu, skip this section. Otherwise, if you have enabled a Bianbu package repository that provides BiBit, open a terminal and run:

```bash
sudo apt update
sudo apt install bi-bit
```

If APT cannot find `bi-bit`, check whether the repositories for your Bianbu version provide it. If your device vendor gave you a `.deb` package that matches your system version and architecture, run the following command in the directory containing the package. Replace the example filename with the actual name. Required dependencies must already be installed or available from your enabled repositories.

```bash
sudo apt install './bi-bit_<version>_riscv64.deb'
```

## Open BiBit

1. Find and open **BiBit** in the Bianbu application menu.
2. If BiBit is running in the background, you can also right-click its system tray icon and select **Open Main Window**. If the floating icon is visible, double-click it to open the main window.
3. Check the connection status at the top of the window. Wait for **Bianbu Runtime connected**, or a connected status for your current assistant service, before continuing.

If the status stays at “Starting,” “Disconnected,” or “Connection failed,” follow [Frequently Asked Questions](faq.md).

![BiBit new chat screen](../images/chat-main-window.png)

Figure: The main window with New Chat, expert selection, and the message input box.

## Set Up Your First Model

When Bianbu Runtime is connected but no global model is selected, the main window shows an **API Key not configured** prompt. Cloud chat is unavailable, but local commands such as opening the browser still work. Click **Add model** in the prompt to open the model list. If you do not see the prompt or selected **Not now**, open **Settings → Management → Models**.

![BiBit's API Key not configured prompt with Not now and Add model buttons](../images/runtime-first-model-prompt.png)

If a model is already marked **In use**, you can start chatting. If a model has been added but none is selected, click **Use** next to the model instead of adding it again.

1. If the list is empty, click **Add Model**, choose a **Vendor**, and enter the **API Key** you obtained from that vendor. Do not share your key in chat.
2. Click **Test connection**. When the test succeeds, select a model and click **Add**.
3. Check that a model is marked **In use**.

For custom endpoints and help with connection tests, see [Models](../runtime/providers.md).

## Send Your First Question

1. Click **New Chat** in the sidebar.
2. Check the assistant name below the input box. Use the default assistant if one is available. If you see “Select an assistant,” click that area and select an available expert.
3. Enter the following in the input box:

   > Please describe in three sentences what you can help me do.

4. Press **Enter**, or click the send button at the lower right of the input box.
5. Wait for the response to finish. Then continue the conversation with a follow-up such as “Please give me an example of how you can help with everyday office tasks.”

**Expected result:** Your question and the response appear in the conversation, and the conversation appears in the sidebar. Start a new chat for a different topic to keep its context separate.

## Read and Copy Answers

| What you want to do | Action |
| --- | --- |
| Enter multiple lines | Press **Shift+Enter** to insert a line break |
| Copy an answer | Wait for the answer to finish, then click the copy button below it |
| Return to an earlier chat | Click its title in the sidebar |

## What to Do Next

| What you want to do | Guide |
| --- | --- |
| Select experts, use temporary skills, or organize conversations | [Chat and Conversation Management](chat.md) |
| Attach files, ask about screenshots, search local files, or read references | [Files and Reference Materials](files.md) |
| Send messages from the tray or floating icon | [Quick Chat](quick-chat.md) |
| Install, update, or upload capabilities | [Agent Hub](agent-hub.md) |
| Manage memory settings, clear saved memories, or export memory data | [Memory](memory.md) |
| Change appearance, desktop integration, shortcuts, or plugins, or handle approvals | [Settings and Permissions](settings.md) |
| Manage Runtime experts, model services, capabilities, or security, or view status | [Runtime Management and Monitoring](../runtime/index.md) |

Available features may vary by version or device. Follow the interface on your device. For help, start with [Frequently Asked Questions](faq.md).

[Documentation Home](index.md)
