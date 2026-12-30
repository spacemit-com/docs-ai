---
sidebar_position: 1
---

# Zenow

**Zenow** is a desktop knowledge assistant that supports local model management, multi-turn conversations, and knowledge base queries. Knowledge base data is stored in a local SQLite database on the device, and both retrieval and model inference are performed locally.

## Key Features

- **Local processing**: Document retrieval and Q&A inference are performed on the device. An internet connection is required for the initial model download.
- **Multi-model management**: Manage LLM, Embed, and Rerank models, loading and invoking them on demand.
- **Asynchronous model loading**: LLM, Embed, and Rerank models can load independently without blocking each other; only one LLM runs at a time.
- **Knowledge base Q&A**: Perform intelligent Q&A over your local documents.
- **Multi-turn conversations**: Answer follow-up questions using the context of the current conversation.

## Platform Support

| Platform & OS              | Acceleration Supported |
|----------------------------|------------------------|
| K1 Buildroot               | ❌ No        |
| K1 OpenHarmony             | ❌ No        |
| K1 Bianbu LXQt/GNOME       | ❌ No        |
| K3 Buildroot               | ❌ No        |
| K3 OpenHarmony             | ❌ No        |
| K3 Bianbu LXQt/GNOME       | ✅ Yes            |

## Technical Architecture

### Core Technology Stack

Zenow coordinates local services to handle conversations and knowledge base Q&A:

- **Frontend**
  - Electron — Cross-platform desktop application framework
  - React + TypeScript — User interface
  - Vite — Build tooling

- **Knowledge base orchestration**
  - `kb-sdk` — Python local service responsible for document processing, retrieval, and knowledge base Q&A orchestration
- **Model service**
  - The local model service manages model directories, downloads and loads models, and provides inference APIs.
- **Local data**
  - SQLite — Stores knowledge base and retrieval data, accessed jointly by Zenow and `kb-sdk`

### System Architecture Diagram

The following diagram uses `spacemit-ai-gateway` as an example to illustrate the relationship between the model service and other components. Service implementations may vary between versions. During installation, refer to the dependencies declared by the `zenow` package in the current software repository.

![Zenow local service architecture](../../../static/zenow_architecture.svg)

### Workflow

1. **Standard chat**: Zenow sends requests to the local model service, and the language model returns responses in streaming mode.
2. **Knowledge base Q&A**: By default, `kb-sdk` combines vector retrieval and BM25 keyword retrieval to find relevant passages, reranks the results, assembles the prompt, and calls the local language model to generate an answer.
3. **Data and models**: Knowledge base data is stored in a local SQLite database, and model files are managed by the local model service.

## Installation

Run the following commands in a terminal to install Zenow and its dependencies:

```bash
sudo apt update
sudo apt install zenow
```

## Quick Start

### 1. Launch the Application

Open the application menu in the lower-left corner, search for **zenow** or **知了**, and click the application to launch it.

![Launch Zenow from the application menu](../../../static/zenow_1_en.jpg)

> **Tip:** To create a desktop shortcut, right-click the application icon, select **Add to Desktop**, and follow the system prompts to mark the shortcut as trusted.

### 2. Download Models

An internet connection is required for the initial model download. For standard conversations, you only need to start a large language model (LLM). For full knowledge base Q&A functionality, we recommend also preparing an embedding model (Embed) and a reranking model (Rerank).

1. Click the **Settings** icon in the left sidebar.
2. Locate the desired model in the model list.
3. Click the model name to begin downloading.

![Select models to download in Settings](../../../static/zenow_2_en.jpg)

You can download multiple models simultaneously:

![View download progress for multiple models](../../../static/zenow_3_en.jpg)

### 3. Start a Model

Once the download is complete, click the model name again to start it:

- **Red indicator**: The model has not started.
- **Yellow indicator**: The model is starting.
- **Green indicator**: The model is ready.

![View model loading status](../../../static/zenow_4_en.jpg)

Models of different types can be loaded in parallel. Only one language model can run at a time. When switching language models, wait until the current model has finished loading. When you close Zenow, the application unloads the models it started.

> **Model selection:** Standard conversations require only a language model. For full knowledge base Q&A functionality, we recommend starting one instance of each of the following model types:
> - **Language model (LLM)**: Generates conversational responses.
> - **Embed model**: Converts text into vector representations.
> - **Rerank model**: Ranks retrieval results.

## Features

### Intelligent Chat

#### Start a New Conversation

1. Click **Chat** in the left sidebar.
2. Confirm that the language model's status indicator is green.
3. Enter a question in the input box and press Enter or click the send button.

![](../../../static/zenow_13_en.jpg)

Zenow retains the context of the current conversation and displays the token generation speed during streaming output.

![](../../../static/zenow_19_en.jpg)

### Knowledge Base Management

#### Pre-loaded Knowledge Base

After selecting the preloaded SpacemiT knowledge base, you can ask questions about its technical documentation, such as "What is the computing performance of the K3?"

![Pre-loaded knowledge base](../../../static/zenow_27_en.png)

#### Create a Knowledge Base

1. Click **Knowledge Base** in the left sidebar.
2. Click the **Create Knowledge Base** button.
3. Enter a name and description for the knowledge base.
4. Optionally, select a custom avatar.
![Create knowledge base](../../../static/zenow_20_en.jpg)

#### Import Documents

1. Open an existing knowledge base.
2. Click **Add Material**.
3. Select the files or folder to upload. Hold **Ctrl** to select multiple files.
4. Wait for document parsing and vectorization to complete.
   If you leave the page before vectorization is complete, select **Continue Vectorization** in the dialog box.

![](../../../static/zenow_5_en.jpg)
![](../../../static/zenow_7_en.jpg)
![](../../../static/zenow_8_en.jpg)
![](../../../static/zenow_11_en.jpg)
![](../../../static/zenow_12_en.jpg)

#### Chat with a Knowledge Base

1. Start a new conversation or open an existing conversation.
2. Type `@` in the input box and select a knowledge base from the list.
3. Enter your question and press Enter. Zenow generates an answer based on the content of the selected knowledge base.

![](../../../static/zenow_14_en.jpg)
![](../../../static/zenow_15_en.jpg)
![](../../../static/zenow_16_en.jpg)

## Advanced Settings

### Conversation Parameters

![Chat parameters](../../../static/zenow_24_en.png)

You can adjust the language model's generation parameters on the Settings page:

**LLM Client Parameters**

- **`temperature` (Temperature)**: Controls output randomness. Default: `0.7`. Range: `0.0–2.0`. Higher values produce more varied responses.
- **`repeat_penalty` (Repetition Penalty)**: Reduces repetitive output. Default: `1.1`.
- **`max_tokens` (Maximum Generated Tokens)**: Maximum number of tokens per response. Default: `2048`.

**Conversation System Prompt (`conversation_system_prompt`)**

- Defines the AI's role, behavior, and response style.
- Applies to standard chat mode (when no knowledge base is selected).

### RAG Parameters

![RAG parameters](../../../static/zenow_25_en.png)

Knowledge base Q&A uses a two-stage retrieval and weighted fusion strategy. The following parameters can be configured:

**LLM Client Parameters (RAG Mode)**

- **`temperature` (Temperature)**: Defaults to `0` to reduce randomness in generated responses.
- **`repeat_penalty` (Repetition Penalty)**: Default: `1.1`.
- **`max_tokens` (Maximum Generated Tokens)**: Default: `512`.

**Retrieval Parameters (`retrieval`)**

- **`top_k` (Final Result Count)**
  - Number of document chunks returned to the LLM after weighted fusion.
  - Default: `5`.
  - Range: `1–20`.
  - Affects context length and generation quality.

- **`initial_k` (Initial Retrieval Count)**
  - Number of candidate documents retrieved in the first-stage Embed vector search.
  - Default: `20`.
  - Range: `5–100`.
  - Higher values improve recall but increase computational cost.

- **`min_similarity` (Minimum Similarity Threshold)**
  - Similarity threshold below which results are filtered out.
  - Default: `-1` (no filtering).
  - Range: `-1.0` to `1.0`.

**Fusion Weight Parameters**

- **`embed_weight` (Embedding Weight)**
  - Weight of the Embed vector similarity score in the fusion formula.
  - Default: `0.4`.
  - Range: `0.0–1.0`.
  - Controls the importance of semantic similarity.

- **`bm25_weight` (Keyword Weight)**
  - Weight of the BM25 keyword matching score in the fusion formula.
  - Default: `0.2`.
  - Range: `0.0–1.0`.
  - Controls the importance of exact keyword matching.

- **`rerank_weight` (Reranking Weight)**
  - Weight of the Rerank model score in the fusion formula.
  - Default: `0.4`.
  - Range: `0.0–1.0`.
  - Controls the importance of deep semantic understanding.

> 💡 **Weight note**: The three weights should sum to `1.0`. The system normalizes them automatically. Setting a weight to `0` disables the corresponding retriever.

**Toggle Parameters**

- **`bm25_enable` (Enable BM25)**: Enables BM25 keyword retrieval. Default: `true`.
- **`rerank_enable` (Enable Rerank)**: Enables reranking by the Rerank model. Default: `true`.

**Retrieval Pipeline**

1. **Stage 1 — Embed initial filtering**
   - Performs vector similarity search using the Embed model.
   - Retrieves `initial_k` candidate document chunks.

2. **Stage 2 — Weighted fusion**
   - **Embed score**: Semantic relevance based on cosine similarity.
   - **BM25 score**: Performs keyword matching using preprocessed jieba tokenization results (if enabled).
   - **Rerank score**: Deep semantic understanding via the Rerank model (if enabled).
   - **Fusion formula**: `final_score = embed_weight × embed_score + bm25_weight × bm25_score + rerank_weight × rerank_score`

3. **Stage 3 — Final output**
   - Results are sorted by fusion score.
   - Results below `min_similarity` are filtered out.
   - The top `top_k` results are passed to the LLM.
   - Injected into the `{context}` placeholder in the RAG system prompt.

> 💡 **Performance optimization tips:**
> - BM25 uses preprocessed tokenization results stored in the database, eliminating the need for real-time tokenization.
> - Adjust the weights and toggles to balance recall and precision.

**RAG System Prompt Template (`rag_system_prompt_template`)**

- Used in knowledge base Q&A mode.
- Must contain the `{context}` placeholder.
- Takes effect when a knowledge base is selected via `@`.
- `{context}` is replaced with the retrieved document content at query time.

## Troubleshooting

### Model download fails

- Check that the network connection is active.
- Verify that sufficient disk space is available.
- Try initiating the download again.

### Model fails to start (red indicator)

- Check that sufficient memory is available. At least 32 GB of RAM is recommended for running a 30B model. Actual memory requirements depend on the model's quantization method and context length.

### Knowledge base Q&A quality is poor

- Ensure that LLM, Embed, and Rerank models are all running.
- Adjust the retrieval-augmented generation (RAG) parameters.
- Verify that the uploaded documents contain content relevant to the queries.

### How to improve response speed

- Use a smaller model (e.g., 2B instead of 30B).
- Reduce the context window size.