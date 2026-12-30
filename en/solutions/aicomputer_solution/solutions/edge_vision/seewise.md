---
sidebar_position: 2
---

# Seewise

**Seewise** supports the analysis of local videos and recordings from RTSP cameras. Users can enter natural language descriptions to find matching video clips.

## Key Features

- **Intelligent Video Understanding**: Analyzes keyframes extracted from videos and generates natural language descriptions.
- **Multiple Search Modes**: Supports semantic search, keyword search, and hybrid search.
- **Flexible Video Sources**: Works with both uploaded local videos and live RTSP streams.
- **Real-Time Processing Feedback**: Displays processing progress directly in the user interface.
- **Bilingual Support**: Provides both Chinese and English interfaces, with multilingual search prompts.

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

Seewise uses a client-server architecture with three layers:

**Frontend Layer**: Provides a modern web interface for video uploads, searches, and real-time processing progress.

**Application Service Layer**: Handles video processing, retrieval, and data management.

**AI Model Layer**: Performs image analysis, text vectorization, and search result reranking.

### System Architecture Diagram

![Seewise system architecture](../../../static/seewise-1.png)

## Installation and Deployment

### Install the Debian Package

- Use APT to install Seewise from the Bianbu package repository.
  ```bash
  sudo apt update
  sudo apt install seewise-2
  ```
- If dependency issues occur, run the following command to resolve them:
  ```bash
  sudo apt-get install -f
  ```

![Install the Seewise package](../../../static/seewise-7.png)

- After installation, `seewise-2.service` is automatically created and enabled.
- Default root directory: `~/.seewise-2`

> Runtime dependencies include `llama.cpp-tools-spacemit`, `spacemit-onnxruntime`, `python3-spacemit-ort`, and others.

### Quick Start

- **Web access:**
  Open `http://<board-ip>:8084` in a browser on the same local network. Replace `<board-ip>` with the actual IP address of the development board.
- **Desktop access:**
  Search for **Seewise** or **见智** in the application menu and click the icon to open the management page.

![Open Seewise from the application menu](../../../static/seewise-2.png)

## Model Download and Parameter Configuration

### Download Models

- For production environments, use the **Settings** page in the Seewise Web UI to download models.
- Default model directories:

  - **VLM**: `~/.seewise-2/models/vlm/fastvlm-mm-0.5b-q4_1/`
  - **Embedding**: `~/.seewise-2/models/embedding/`
  - **Rerank**: `~/.seewise-2/models/rerank/`
- Choose the recommended models whenever possible.
  ![Download models in Settings](../../../static/seewise-5.png)

### Configure Parameters

- **Frame Extraction Interval**: Sets the time between consecutive frame extractions. A shorter interval increases the number of frames analyzed per unit of time.
- **Image Size**: Sets the input image size for the model. Larger images retain more detail but generally require longer inference times.
- **Retrieval Parameters**: Select the retrieval strategy and specify whether to enable reranking (Rerank).

![Configure video retrieval parameters](../../../static/seewise-6.png)

## Video Upload and RTSP Retrieval Workflow

### Local Video Upload Workflow

1. Select **Upload Video** in the frontend interface.
2. The backend saves the file to `data/videos/`.
3. FFmpeg extracts frames and generates output in `data/frames/` and `data/thumbnails/`.
4. The VLM generates frame-level semantic descriptions.
5. The embedding service generates vectors and writes them to the vector index.
6. The search function can directly retrieve processed video frames.

### RTSP Live Stream Workflow

1. Enter the RTSP address in the frontend interface and start the connection.
2. The backend uses `RTSPCapture` to record the stream and save it as an MP4 file.
3. FFmpeg then extracts frames and generates thumbnails.
4. Processing progress is pushed to the frontend in real time through WebSocket.
5. When processing is complete, frame data is written to both the database and the vector index.

![Connect to an RTSP video stream](../../../static/seewise-3.png)

### Search Workflow

1. Upload a local video or connect to an RTSP video stream.
2. Check the processing status in the lower-right corner of the video player. Keyframe previews gradually appear below the search box.
3. Wait for video processing to complete. The current version does not support searching while video processing is in progress.
4. Enter a description of the scene in the search box and press **Enter** to view matching video clips.

![Search for video clips using natural language descriptions](../../../static/seewise-4.jpg)

The application includes two built-in demo videos and their corresponding keyframe semantics for quickly demonstrating scenarios such as relevance-based search.

## Logs and Cache Management

### Log Locations

First, check the service status, service account, and working directory, then review the most recent logs.

```bash
systemctl status seewise-2.service --no-pager
systemctl show seewise-2.service -p User -p WorkingDirectory
journalctl -u seewise-2.service -n 80 --no-pager
```

In the following paths, `~` refers to the service account's home directory. Verify the data paths against the actual working directory. By default, logs are stored in `~/.seewise-2/logs/`. Depending on the version, log filenames may include port numbers. Use modification times to locate the relevant `backend`, `frontend`, `vlm`, `embedding`, or `rerank` logs.

### Cache and Data Directories

- **Video files**: `~/.seewise-2/data/videos/`
- **Extracted frames**: `~/.seewise-2/data/frames/`
- **Thumbnails**: `~/.seewise-2/data/thumbnails/`
- **SQLite database**: `~/.seewise-2/data/video_search.db`
- **Vector index**: `~/.seewise-2/data/vector_store.db`

#### Clear Thumbnails

1. Confirm that no upload, recording, or search tasks are in progress and record the original service status. If the service is running, execute `sudo systemctl stop seewise-2.service` and confirm that it has stopped.
2. Using the service account, move the thumbnails you want to clear from the verified data directory to a separate backup directory. Preserve the original videos, extracted frames, databases, and vector index.
3. If the service was previously running, execute `sudo systemctl start seewise-2.service`. Open `http://127.0.0.1:8084`, search for a known video, and check its preview. If the preview is missing, stop the service, restore the thumbnails to their original location, and restart the service.

#### Reset the Video Library

Resetting the video library affects all imported videos and their indexes. Perform this operation only when rebuilding the library is necessary. After stopping the service, back up the entire `.seewise-2/data/` directory under the service account's home directory and verify the backup. Rebuild the video library according to the maintenance procedures for your software version. Do not delete individual databases in isolation. If a rollback is required, stop the service, restore the complete dataset to its original directory, and verify ownership and permissions. After restarting the service, check the Web interface on port 8084, video playback, and search results.

## FAQ

### Q: Why does the service fail to start after installation?

A: First check `systemctl status seewise-2.service`. If the issue is dependency-related, confirm that `llama.cpp-tools-spacemit`, `spacemit-onnxruntime`, and `python3-spacemit-ort` are installed.

### Q: Why can’t the models be downloaded, or why is the model service not starting?

A: Follow the instructions in [Log Locations](#log-locations) to review the latest model service logs. Check the model directories, available disk space, and download status.

### Q: Why does the RTSP connection fail?

A: Verify the RTSP URL, network connectivity, and camera status. If RTSP recording fails, review the backend log and confirm that the required port is not already in use.

### Q: Why does video upload fail, or why is processing slow?

A: Each video file must not exceed 500 MB. Check the available space on the partitions containing `.seewise-2/data/videos/` and `.seewise-2/data/frames/` under the service account's home directory. Longer videos or processing multiple files simultaneously will increase processing time.

### Q: Why are the search results inaccurate?

A: Try switching between semantic, keyword, and hybrid retrieval modes, or enable reranking (Rerank). If you have confirmed that the model weights are corrupted, download the model again and restart the model service.

### Q: How do I clear the cache and start over?

A: First determine whether the issue involves missing or incorrect previews or requires rebuilding the index. Follow the instructions in [Clear Thumbnails](#clear-thumbnails) or [Reset the Video Library](#reset-the-video-library), as appropriate. Avoid deleting the original videos.

### Q: How do I troubleshoot a vector dimension mismatch when a search fails?

A: Check the latest backend logs for a vector dimension mismatch error, such as:

```text
File "app/routes/search.py", line 49, in search
File "app/services/search_service.py", line 272, in hybrid_search
File "app/services/search_service.py", line 43, in semantic_search
File "app/services/vector_store.py", line 119, in query
ValueError: shapes (1024,) and (768,) not aligned: 1024 (dim 0) != 768 (dim 0)
```

Switch back to the embedding model used to build the index, then retry the search. If you need to change the embedding model, back up the data first and rebuild the index using the new model.