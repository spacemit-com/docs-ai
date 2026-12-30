---
sidebar_position: 2
---

# YuMeet

**YuMeet** is a locally running AI meeting assistant desktop application. Audio processing, transcription, translation, and summarization can all be performed on-device to improve meeting documentation efficiency and protect sensitive data.

It combines a speech processing pipeline (VAD / ASR / Speaker Diarization / Translation / TTS) with LLM-based summarization and supports real-time recording, offline audio import, meeting archiving, and retrieval.

## Key Features

- **Real-Time Speech Transcription**: Low-latency, on-device transcription through the integrated speech service.
- **Real-Time Machine Translation**: Produces translated output alongside the transcription stream.
- **AI Meeting Summarization**: Automatically generates a structured meeting summary using an LLM.
- **Meeting Record Management**: Filter, search, rename, and delete past meeting records.
- **Local File Management**: Save raw audio and export text summaries to local storage.
- **Flexible Deployment Options**: Runs either as a browser-based web app or as a native Tauri desktop application.

## Platform Support

| Platform & OS              | Supported          |
|----------------------------|--------------------|
| K1 Buildroot               | ❌ No   |
| K1 OpenHarmony             | ❌ No   |
| K1 Bianbu LXQt/GNOME       | ❌ No   |
| K3 Buildroot               | ❌ No   |
| K3 OpenHarmony             | ❌ No   |
| K3 Bianbu LXQt/GNOME       | ✅ Yes       |

## Technical Architecture

### Application Stack

- **Frontend Framework**: Vue 3.4+ / TypeScript 5.4 / Vite 5.4
- **Desktop Shell**: Tauri 2 (Rust)
- **Audio Processing**: Web Audio API, PCM conversion
- **Markdown Rendering**: markdown-it + DOMPurify (XSS protection)
- **Local Storage**: File System Access API
- **Visual Effects**: Motion V, OGL

### System Architecture Diagram

![](../../../static/yumeet_en-1.png)

### Workflow Overview

1. **Real-Time Transcription**: Start transcription → Audio capture → Speech service processing → Live text output.
2. **Meeting Summarization**: End meeting → Read transcription → LLM generates summary → Auto-save.
3. **History Retrieval**: Enter keyword → Match title / tag / content → Navigate to record detail.

## Installation

On first installation, `sm-sdk` automatically downloads the required model package (approximately 2 GB).

```bash
sudo apt update
sudo apt install yumeet llm-sdk sm-sdk
```

After installation, proceed directly to [Quick Start](#quick-start). You do not need to modify the source repository configuration to run the application.

## Source Code Download (Optional, for Developers Only)

On Bianbu, the `yumeet` source package can be retrieved directly via `apt`.

### 1. Configure the `apt` Source

The following configuration is provided as an example only. Preserve your system's existing distribution, component, and signing settings. Verify that the `Types` field in `/etc/apt/sources.list.d/bianbu.sources` includes both `deb` and `deb-src`:

```text
Types: deb deb-src
URIs: https://archive.spacemit.com/bianbu4/
Suites: resolute resolute-security resolute-updates resolute-backports resolute-porting resolute-customization
Components: main universe restricted multiverse
```

If only `deb` is present, add `deb-src` and then update the package index:

```bash
sudo apt update
```

### 2. Download the Source Package

Once the source is configured, download the `yumeet` source package:

```bash
mkdir -p ~/Workspace/yumeet-src
cd ~/Workspace/yumeet-src
apt source yumeet
```

After the command completes, the current directory typically contains a `.dsc` file, the original compressed archive, and the extracted source directory. You can use these files to inspect the Debian packaging files and source code.

## Quick Start

### 1. Launch the Application

Open the system application menu, search for **yumeet** or **与会**, and launch the application.

![](../../../static/yumeet_en-2.png)

### 2. Configure AI Services

When using YuMeet for the first time, we recommend checking the following service configurations:

1. **LLM Service**: Default model `Qwen3.5-2B`
2. **Voice Service (ASR)**: Default model `Qwen3-ASR-0.6B`
3. **Translation Service**: Default model `HY-MT1.5-1.8B`

![](../../../static/yumeet_en-3.png)

### 3. Configure Storage Paths

Two storage directories can be configured:

1. **Meeting Records Directory**: Stores TXT, PDF, or Markdown files generated through **Download Summary**.
2. **Meeting Audio Directory**: Stores backup audio files saved after a real-time transcription session ends.

![](../../../static/yumeet_en-4.png)

## Transcription Features

### 1. Real-Time Transcription (Microphone)

#### 1.1 Start a Meeting

Live transcription can be started from either of the following entry points:

1. Home page
2. Meeting page

![](../../../static/yumeet_en-5.png)
![](../../../static/yumeet_en-6.png)

#### 1.2 Meeting Setup

After transcription begins, the **Meeting Setup** dialog is displayed.

- **Required field**: Meeting topic
- **Tags and participant entries**: After entering a value, click the `+` icon on the left to add it

Field descriptions:

- **Meeting Topic**: Displayed as the title of the meeting record.
- **Meeting Tags**: Supports both primary and secondary tags; the primary tag is highlighted at the top of the record card.
- **Participants**: Supports registration of multiple attendees.

![](../../../static/yumeet_en-7.png)

Click **Start Recording** when done.

#### 1.3 Transcription in Progress

While recording, the interface displays:

- Live transcription and translation output
- A session timer with pause controls
- A display mode toggle to switch between views

![](../../../static/yumeet_en-8.png)
![](../../../static/yumeet_en-9.png)

#### 1.4 Generate a Meeting Summary

A summary can be generated in two ways:

1. **During recording:** Click **Start** in the **Summary** panel to generate a meeting summary manually.

   ![](../../../static/yumeet_en-10.png)

2. **After recording ends:** The meeting summary is generated automatically when recording stops.

   ![](../../../static/yumeet_en-11.png)

Default service loading behavior:

1. Clicking **Start Transcription** or **Import Audio** loads the speech recognition and translation services.
2. Clicking **Start** in the **Summary** panel or selecting **Pause → End** loads the LLM service.
3. Clicking **Download Summary** in the **Meeting Minutes** section also invokes the LLM service.

![](../../../static/yumeet_en-12.png)
![](../../../static/yumeet_en-13.png)
![](../../../static/yumeet_en-14.png)

### 2. Import Audio (Offline Transcription)

#### 2.1 Start Import

Click **Import Audio** to open the file picker.

#### 2.2 Select a File

Supported audio formats include `wav`, `mp3`, and `m4a`.

![](../../../static/yumeet_en-15.png)

#### 2.3 Processing

After the file is imported, it enters the offline transcription pipeline.

![](../../../static/yumeet_en-16.png)

> Offline transcription currently does not continuously display intermediate transcription results before the entire audio file has been processed.

#### 2.4 Transcription Result

When processing completes, a meeting summary is generated automatically.

![](../../../static/yumeet_en-17.png)

### 3. Search Within the Transcript

You can search for keywords within the current meeting session. Matching segments are highlighted.

![](../../../static/yumeet_en-18.png)

## Meeting Management

### 1. Meeting Record List

The meeting record list supports the following operations:

1. Filter by date range.
2. Filter by meeting tag.
3. Search by title or primary tag.
4. Open the detailed meeting record page.
5. Rename or delete meeting records.
6. Browse records by page.

![](../../../static/yumeet_en-19.png)
![](../../../static/yumeet_en-20.png)
![](../../../static/yumeet_en-21.png)

### 2. Detailed Meeting Record

The detail page displays the structured summary generated by the LLM from the meeting transcript.

![](../../../static/yumeet_en-22.png)

- Default collapse behavior:
  - **Original Transcript** is collapsed by default.
  - Other summary sections are expanded by default.
- The search box at the top of the page supports full-text search with highlighted matches.

![](../../../static/yumeet_en-23.png)
![](../../../static/yumeet_en-24.png)

## System and Settings

### 1. Storage Policy

YuMeet manages two types of files:

1. Original audio recordings from meetings transcribed in real time.
2. Text files exported from detailed meeting records.

![](../../../static/yumeet_en-25.png)

Notes:

- Deleting a meeting record removes only the text record. The original audio file is not affected.
- If audio retention is disabled, the original audio file is not saved after a live meeting ends.

### 2. System Status

You can view the system status and manually refresh the performance monitoring data.

![](../../../static/yumeet_en-26.png)

- **Debug Check**: Available only when developer mode is enabled. It can be used together with `Ctrl+Shift+I`.
- **Performance Monitoring**: Click the refresh button in the upper-right corner to update the displayed metrics.

### 3. Other Settings

![](../../../static/yumeet_en-27.png)

- **UI Design**: Adjust font scaling and toggle animations.
- **AI Service Connection**: Adjust ports and service addresses for LLM-SDK, SM-SDK, and the translation service.
- **License**: Upload, collapse, and view license content.
- **Settings Page Search**: Filter and display settings by keyword.
