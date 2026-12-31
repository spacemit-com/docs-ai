---
sidebar_position: 2
---

# llama.cpp

SpacemiT llama.cpp 支持在 RISC-V 设备上运行 GGUF 模型。多模态应用可以配合 ONNX 视觉编码器处理图像。编译参数、硬件加速与多模态实现见[计算软件栈](../../compute_stack/ai_compute_stack/llama.cpp.md)。

## 版本说明与代码下载

| 版本 | 发布说明 |
| --- | --- |
| [0.2.6](https://github.com/spacemit-com/llama.cpp/releases/tag/v0.2.6) | 发布 `ggml-spacemit` 后端的基准结果，构建号为 `12644`。其中 K3 测试使用 Pico-ITX 和 Bianbu 4.0.1。 |
| [0.2.5](https://github.com/spacemit-com/llama.cpp/releases/tag/v0.2.5) | 修复 OpenHarmony 上因缺少 `_ZTIDF16_` 符号导致的库加载失败。 |

[版本说明与发布包](https://github.com/spacemit-com/llama.cpp/releases) · [源代码](https://github.com/spacemit-com/llama.cpp)

## 核心模型性能数据

下表及后文的完整数据来自 [AI Infra 2026-12-15 发布包](https://archive.spacemit.com/spacemit-ai/ai-infra/ai-infra-20261215.tar.gz) 的 LLAMA 看板（提交 `a9963c43`），共 64 条 K3 测试记录。发布包中的 `llama.cpp-tools-spacemit` 版本为 `0.2.6+20261215`。该批次与上方 GitHub 发布说明中的基准使用不同构建。

下表选取 4 个语言模型，均以 8 线程运行 `llama-server`。`pp1k` 和 `pp10k` 分别表示输入 1,024 和 10,240 个 token 时的预填充吞吐量。`tg512@1k` 和 `tg512@10k` 表示在相应提示长度下生成 512 个 token 的吞吐量。

| 模型 | 线程 | pp1k (t/s) | tg512@1k (t/s) | pp10k (t/s) | tg512@10k (t/s) |
| --- | --- | --- | --- | --- | --- |
| qwen2.5-0.5b-instruct-q4_0 | 8 | 1133.7 | 46.64 | 222.91 | 17.61 |
| Qwen3-0.6B-Q4_0 | 8 | 1212.46 | 34.64 | 254.97 | 13.01 |
| deepseek-r1-distill-qwen-1.5b-q4_0 | 8 | 334.76 | 20.46 | 122.29 | 10.18 |
| qwen2.5-7b-instruct-q4_0 | 8 | 127.21 | 5.49 | 55.97 | 4.01 |

## 项目 Model Zoo 支持的模型性能数据

下表按实际测试的模型变体列出结果。图文生成使用 768×768 图片和 19 个文本 token，语音识别的输入时长均为 2.32 秒。部署前请在 [AI SDK 模型库](../service_stack/model-zoo.md) 核对模型变体和依赖。

| 报告中的模型 | 任务 | 线程 | 输入或输出 | 耗时 (s) | 关键指标 |
| --- | --- | --- | --- | --- | --- |
| Qwen3.5-0.8B-Q4_1 | 图文生成 | 8 | 768×768，输出 64 个 token | 4.01 | TTFT 1.92 s，生成 30.12 t/s |
| Qwen3.5-2B-Q4_1 | 图文生成 | 8 | 768×768，输出 64 个 token | 8.059 | TTFT 3.89 s，生成 15.1 t/s |
| Qwen3.5-4B-Q4_1 | 图文生成 | 8 | 768×768，输出 64 个 token | 14.271 | TTFT 5.81 s，生成 7.45 t/s |
| Qwen3-ASR-0.6B-Q4_0-IMAT | 语音识别 | 8 | 输入 2.32 s | 0.388 | RTF 0.167 |
| Qwen3-ASR-0.6B-Q8_0 | 语音识别 | 8 | 输入 2.32 s | 0.508 | RTF 0.218 |
| Qwen3-TTS-12Hz-0.6B-Base | 语音合成 | 4 | 输出 3.2 s | 2.64 | RTF 0.825 |

## 完整性能数据

pp 表示预填充吞吐，tg 表示生成吞吐，单位为 token/s。TTFT 为服务端首个 token 的等待时间。实时率 RTF 为处理耗时除以音频时长，识别按输入时长计算，合成按输出时长计算。评测条件和复测方法见 [AI Benchmark](../toolchain/ai-benchmark.md)，引擎级基准见 [ModelZoo](../../compute_stack/ai_compute_stack/modelzoo.md)。

表格按模型类型分组，组内按模型名称排序。破折号表示报告未提供有效数值。例如，`glm-edge-1.5b-chat-q4_0` 只有 1k 提示下的结果，比较 10k 提示下的吞吐量时应跳过该项。

`耗时 (s)` 的计时范围随任务和工具而变化。LLM、VLM、ASR、VL Embed 和 VL Rerank 使用 `llama-server`，TTS 使用 `llama-tts`，Embed、Rerank 和 Intent 使用 `llama-bench`。这些结果不包含应用经 AI Gateway 调用时的全部开销。

- LLM：输入规模见 `pp1k` / `pp10k`，生成规模见 `tg512@1k` / `tg512@10k`。
- VLM：输入为图片和文本提示，输出为生成文本。`分辨率`、`vision_tokens`、`text_tokens` 和 `output_tokens` 分别说明图片尺寸、图片 token、提示文本 token 和生成 token 数。
- ASR：输入为音频，输出为识别文本。`耗时 (s)` 从提交音频开始计，到识别文本完整返回为止。`音频长度 (s)` 是输入音频时长，token 列记录本次任务的音频、文本和输出 token 数。
- TTS：输入为固定文本“今天天气不错，我们一起去公园散步吧。”和参考音色 WAV，输出为合成语音 WAV。`耗时 (s)` 是从开始合成到 WAV 完成的时间；`audio_s` 是生成语音的时长，`frames` 是生成帧数，`rtf` 为耗时除以生成语音时长。
- Embed、Rerank 和 Intent 的 `pp512` 表示 512 个输入 token 的编码吞吐量。VL Embed 和 VL Rerank 的输入规模见 `vision_tokens` 和 `text_tokens`。

### LLM（32 个模型）

<table>
  <thead>
    <tr>
      <th>模型</th>
      <th>threads</th>
      <th>pp1k (t/s)</th>
      <th>tg512@1k (t/s)</th>
      <th>pp10k (t/s)</th>
      <th>tg512@10k (t/s)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>deepseek-r1-distill-qwen-1.5b-q4_0</td>
      <td>8</td>
      <td>334.76</td>
      <td>20.46</td>
      <td>122.29</td>
      <td>10.18</td>
    </tr>
    <tr>
      <td>Gemma4-E2B-IT-Q4_0</td>
      <td>8</td>
      <td>106.17</td>
      <td>13.31</td>
      <td>48.55</td>
      <td>11.24</td>
    </tr>
    <tr>
      <td>glm-edge-1.5b-chat-q4_0</td>
      <td>8</td>
      <td>450.4</td>
      <td>22.13</td>
      <td>—</td>
      <td>—</td>
    </tr>
    <tr>
      <td>HY-MT1.5-1.8B-Q4_K_M</td>
      <td>8</td>
      <td>314.96</td>
      <td>15.71</td>
      <td>112.59</td>
      <td>8.89</td>
    </tr>
    <tr>
      <td>LFM2-24B-A2B-Q4_0</td>
      <td>8</td>
      <td>149.22</td>
      <td>15.19</td>
      <td>106.69</td>
      <td>11.97</td>
    </tr>
    <tr>
      <td>LFM2.5-1.2B-Instruct-Q4_0</td>
      <td>8</td>
      <td>656.69</td>
      <td>29.89</td>
      <td>305.99</td>
      <td>22.33</td>
    </tr>
    <tr>
      <td>LFM2.5-2.6B-Q4_0</td>
      <td>8</td>
      <td>300.95</td>
      <td>13.98</td>
      <td>177.57</td>
      <td>11.54</td>
    </tr>
    <tr>
      <td>LFM2.5-230M-Q4_0</td>
      <td>8</td>
      <td>2469.43</td>
      <td>111.74</td>
      <td>778.63</td>
      <td>56.46</td>
    </tr>
    <tr>
      <td>MiniCPM5-15B-A2.5B-Q4_K_M</td>
      <td>8</td>
      <td>104.16</td>
      <td>9.77</td>
      <td>49.23</td>
      <td>3.8</td>
    </tr>
    <tr>
      <td>MiniCPM5-1B-Q4_0</td>
      <td>8</td>
      <td>541.53</td>
      <td>33.72</td>
      <td>150.44</td>
      <td>19.35</td>
    </tr>
    <tr>
      <td>MiniCPM5-2B-Q4_0</td>
      <td>8</td>
      <td>304.13</td>
      <td>15.12</td>
      <td>88.46</td>
      <td>9.55</td>
    </tr>
    <tr>
      <td>qwen2.5-0.5b-instruct-q4_0</td>
      <td>8</td>
      <td>1133.7</td>
      <td>46.64</td>
      <td>222.91</td>
      <td>17.61</td>
    </tr>
    <tr>
      <td>qwen2.5-1.5b-instruct-q4_0</td>
      <td>8</td>
      <td>334.75</td>
      <td>20.51</td>
      <td>122.38</td>
      <td>10.18</td>
    </tr>
    <tr>
      <td>qwen2.5-3b-instruct-q4_0</td>
      <td>8</td>
      <td>249.97</td>
      <td>11.74</td>
      <td>92.28</td>
      <td>8.44</td>
    </tr>
    <tr>
      <td>qwen2.5-7b-instruct-q4_0</td>
      <td>8</td>
      <td>127.21</td>
      <td>5.49</td>
      <td>55.97</td>
      <td>4.01</td>
    </tr>
    <tr>
      <td>Qwen3-0.6B-Q4_0</td>
      <td>8</td>
      <td>1212.46</td>
      <td>34.64</td>
      <td>254.97</td>
      <td>13.01</td>
    </tr>
    <tr>
      <td>Qwen3-0.6B-Q4_1</td>
      <td>8</td>
      <td>708.28</td>
      <td>32.13</td>
      <td>157.28</td>
      <td>9.29</td>
    </tr>
    <tr>
      <td>Qwen3-0.6B-Q4_K_M</td>
      <td>8</td>
      <td>673.97</td>
      <td>31.02</td>
      <td>155.22</td>
      <td>9.03</td>
    </tr>
    <tr>
      <td>Qwen3-1.7B-Q8_0</td>
      <td>8</td>
      <td>249.87</td>
      <td>11.58</td>
      <td>111.71</td>
      <td>6.69</td>
    </tr>
    <tr>
      <td>Qwen3-30B-A3B-Instruct-2507-Q4_0</td>
      <td>8</td>
      <td>109.34</td>
      <td>10.1</td>
      <td>38.4</td>
      <td>5.43</td>
    </tr>
    <tr>
      <td>Qwen3-30B-A3B-Q4_0</td>
      <td>8</td>
      <td>112.19</td>
      <td>10.09</td>
      <td>38.55</td>
      <td>5.43</td>
    </tr>
    <tr>
      <td>Qwen3-4B-Q4_K_M</td>
      <td>8</td>
      <td>142.31</td>
      <td>7.43</td>
      <td>50.5</td>
      <td>4.18</td>
    </tr>
    <tr>
      <td>Qwen3-8B-Q4_0</td>
      <td>8</td>
      <td>117.66</td>
      <td>4.91</td>
      <td>46.41</td>
      <td>3.28</td>
    </tr>
    <tr>
      <td>Qwen3-8B-Q4_K_M</td>
      <td>8</td>
      <td>85.71</td>
      <td>4.24</td>
      <td>40.77</td>
      <td>2.95</td>
    </tr>
    <tr>
      <td>Qwen3.5-0.8B-Q4_0</td>
      <td>8</td>
      <td>1185.27</td>
      <td>35</td>
      <td>765.19</td>
      <td>28.3</td>
    </tr>
    <tr>
      <td>Qwen3.5-2B-Q4_0</td>
      <td>8</td>
      <td>663.48</td>
      <td>15.64</td>
      <td>528.49</td>
      <td>13.63</td>
    </tr>
    <tr>
      <td>Qwen3.5-35B-A3B-Q4_0</td>
      <td>8</td>
      <td>159.78</td>
      <td>7.49</td>
      <td>137.32</td>
      <td>5.42</td>
    </tr>
    <tr>
      <td>Qwen3.5-4B-Q4_0</td>
      <td>8</td>
      <td>260.95</td>
      <td>7.58</td>
      <td>205.15</td>
      <td>6.23</td>
    </tr>
    <tr>
      <td>Qwen3.6-35B-A3B-Q4_0</td>
      <td>8</td>
      <td>161.12</td>
      <td>9.04</td>
      <td>139.27</td>
      <td>6.16</td>
    </tr>
    <tr>
      <td>Qwen4-35B-A3B-Q4_0</td>
      <td>8</td>
      <td>87.68</td>
      <td>7.02</td>
      <td>54.51</td>
      <td>5.61</td>
    </tr>
    <tr>
      <td>SmallThinker-4B-A0.6B-Instruct.Q4_0</td>
      <td>8</td>
      <td>350.91</td>
      <td>22.11</td>
      <td>114.14</td>
      <td>9.23</td>
    </tr>
    <tr>
      <td>Spark-X2.6-4B-Q4_0</td>
      <td>8</td>
      <td>135.74</td>
      <td>8.06</td>
      <td>77.01</td>
      <td>6.8</td>
    </tr>
  </tbody>
</table>


### VLM（13 个模型）

<table>
  <thead>
    <tr>
      <th>模型</th>
      <th>耗时 (s)</th>
      <th>threads</th>
      <th>分辨率</th>
      <th>preprocess_ms</th>
      <th>encoder_ms</th>
      <th>pp (t/s)</th>
      <th>tg (t/s)</th>
      <th>服务端 TTFT (s)</th>
      <th>vision_tokens</th>
      <th>text_tokens</th>
      <th>output_tokens</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Gemma4-E2B-IT-Q4_0</td>
      <td>8.049</td>
      <td>8</td>
      <td>224×224</td>
      <td>31.06</td>
      <td>1111.23</td>
      <td>110.16</td>
      <td>13.59</td>
      <td>3.41</td>
      <td>225</td>
      <td>25</td>
      <td>64</td>
    </tr>
    <tr>
      <td>LFM2.5-VL-1.6B-Q4_0</td>
      <td>3.578</td>
      <td>8</td>
      <td>256×256</td>
      <td>34.31</td>
      <td>967.14</td>
      <td>523.96</td>
      <td>30.8</td>
      <td>1.53</td>
      <td>256</td>
      <td>22</td>
      <td>64</td>
    </tr>
    <tr>
      <td>LFM2.5-VL-450M-Q4_0</td>
      <td>1.223</td>
      <td>8</td>
      <td>256×256</td>
      <td>37.59</td>
      <td>281.89</td>
      <td>1486.72</td>
      <td>88.03</td>
      <td>0.51</td>
      <td>256</td>
      <td>22</td>
      <td>64</td>
    </tr>
    <tr>
      <td>MiniCPM-OCR-1.0-Q4_0</td>
      <td>2.669</td>
      <td>8</td>
      <td>448×448</td>
      <td>15.46</td>
      <td>939.06</td>
      <td>397.1</td>
      <td>79.11</td>
      <td>1.65</td>
      <td>252</td>
      <td>22</td>
      <td>82</td>
    </tr>
    <tr>
      <td>MiniCPM-V-4.6-Q4_1</td>
      <td>5.763</td>
      <td>8</td>
      <td>448×448</td>
      <td>97.48</td>
      <td>2434.82</td>
      <td>317.74</td>
      <td>29.64</td>
      <td>3.64</td>
      <td>320</td>
      <td>31</td>
      <td>64</td>
    </tr>
    <tr>
      <td>OvisOCR2-Q4_0</td>
      <td>2.441</td>
      <td>8</td>
      <td>768×768</td>
      <td>7.96</td>
      <td>89.98</td>
      <td>305.34</td>
      <td>41.22</td>
      <td>0.4</td>
      <td>76</td>
      <td>17</td>
      <td>85</td>
    </tr>
    <tr>
      <td>PaddleOCR-VL-1.6-Q4_K_M</td>
      <td>2.356</td>
      <td>8</td>
      <td>1001×1001</td>
      <td>11.78</td>
      <td>833.03</td>
      <td>829.65</td>
      <td>65.87</td>
      <td>1.07</td>
      <td>168</td>
      <td>15</td>
      <td>86</td>
    </tr>
    <tr>
      <td>Qwen3.5-0.8B-Q4_1</td>
      <td>4.01</td>
      <td>8</td>
      <td>768×768</td>
      <td>54.13</td>
      <td>745.31</td>
      <td>449.81</td>
      <td>30.12</td>
      <td>1.92</td>
      <td>484</td>
      <td>19</td>
      <td>64</td>
    </tr>
    <tr>
      <td>Qwen3.5-2B-Q4_1</td>
      <td>8.059</td>
      <td>8</td>
      <td>768×768</td>
      <td>50.88</td>
      <td>1944.48</td>
      <td>266.04</td>
      <td>15.1</td>
      <td>3.89</td>
      <td>484</td>
      <td>19</td>
      <td>64</td>
    </tr>
    <tr>
      <td>Qwen3.5-4B-Q4_1</td>
      <td>14.271</td>
      <td>8</td>
      <td>768×768</td>
      <td>50.19</td>
      <td>1945.58</td>
      <td>131.76</td>
      <td>7.45</td>
      <td>5.81</td>
      <td>484</td>
      <td>19</td>
      <td>64</td>
    </tr>
    <tr>
      <td>Qwen3.6-35B-A3B-Q4_0</td>
      <td>13.612</td>
      <td>8</td>
      <td>768×768</td>
      <td>50.59</td>
      <td>2806.6</td>
      <td>126.25</td>
      <td>9.31</td>
      <td>6.84</td>
      <td>484</td>
      <td>19</td>
      <td>64</td>
    </tr>
    <tr>
      <td>Qwen3VL-4B-Instruct-Q4_K_M</td>
      <td>14.013</td>
      <td>8</td>
      <td>768×768</td>
      <td>50.39</td>
      <td>2047.55</td>
      <td>124.37</td>
      <td>7.99</td>
      <td>6.13</td>
      <td>484</td>
      <td>17</td>
      <td>64</td>
    </tr>
    <tr>
      <td>SmolVLM-256M-Instruct-Q8_0</td>
      <td>0.859</td>
      <td>8</td>
      <td>512×512</td>
      <td>68.66</td>
      <td>275.01</td>
      <td>886.38</td>
      <td>51.27</td>
      <td>0.53</td>
      <td>128</td>
      <td>34</td>
      <td>18</td>
    </tr>
  </tbody>
</table>


### ASR（5 个模型）

<table>
  <thead>
    <tr>
      <th>模型</th>
      <th>耗时 (s)</th>
      <th>threads</th>
      <th>音频长度 (s)</th>
      <th>preprocess_ms</th>
      <th>encoder_ms</th>
      <th>pp (t/s)</th>
      <th>tg (t/s)</th>
      <th>服务端 TTFT (s)</th>
      <th>audio_tokens</th>
      <th>text_tokens</th>
      <th>output_tokens</th>
      <th>rtf</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Fun-ASR-Nano-2512-Q4_K_M</td>
      <td>0.404</td>
      <td>8</td>
      <td>2.32</td>
      <td>7.6</td>
      <td>89.2</td>
      <td>367.11</td>
      <td>43.76</td>
      <td>0.24</td>
      <td>39</td>
      <td>15</td>
      <td>8</td>
      <td>0.174</td>
    </tr>
    <tr>
      <td>Gemma4-ASR-E2B-Q4_0</td>
      <td>0.866</td>
      <td>8</td>
      <td>2.32</td>
      <td>1.39</td>
      <td>187.53</td>
      <td>293.16</td>
      <td>16.75</td>
      <td>0.45</td>
      <td>58</td>
      <td>18</td>
      <td>8</td>
      <td>0.373</td>
    </tr>
    <tr>
      <td>Qwen3-ASR-0.6B-Q4_0-IMAT</td>
      <td>0.388</td>
      <td>8</td>
      <td>2.32</td>
      <td>1.42</td>
      <td>63.84</td>
      <td>435.33</td>
      <td>51.19</td>
      <td>0.17</td>
      <td>30</td>
      <td>17</td>
      <td>12</td>
      <td>0.167</td>
    </tr>
    <tr>
      <td>Qwen3-ASR-0.6B-Q8_0</td>
      <td>0.508</td>
      <td>8</td>
      <td>2.32</td>
      <td>1.56</td>
      <td>62.16</td>
      <td>356.68</td>
      <td>35.27</td>
      <td>0.2</td>
      <td>30</td>
      <td>17</td>
      <td>12</td>
      <td>0.218</td>
    </tr>
    <tr>
      <td>Qwen3-ASR-1.7B-Q8_0</td>
      <td>1.087</td>
      <td>8</td>
      <td>2.32</td>
      <td>1.54</td>
      <td>81.97</td>
      <td>150.57</td>
      <td>13.02</td>
      <td>0.4</td>
      <td>30</td>
      <td>17</td>
      <td>10</td>
      <td>0.468</td>
    </tr>
  </tbody>
</table>


### TTS（2 个模型）

<table>
  <thead>
    <tr>
      <th>模型</th>
      <th>耗时 (s)</th>
      <th>threads</th>
      <th>fps (frames/s)</th>
      <th>rtf</th>
      <th>audio_s (s)</th>
      <th>frames</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Fun-CosyVoice3-0.5B-2512</td>
      <td>2.476</td>
      <td>4</td>
      <td>31.5</td>
      <td>0.794</td>
      <td>3.12</td>
      <td>78</td>
    </tr>
    <tr>
      <td>Qwen3-TTS-12Hz-0.6B-Base</td>
      <td>2.64</td>
      <td>4</td>
      <td>17.78</td>
      <td>0.825</td>
      <td>3.2</td>
      <td>40</td>
    </tr>
  </tbody>
</table>


### Embed（7 个模型）

<table>
  <thead>
    <tr>
      <th>模型</th>
      <th>threads</th>
      <th>pp512 (t/s)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Bge-Small-En-V1.5-Q4_K_M</td>
      <td>8</td>
      <td>8873.09</td>
    </tr>
    <tr>
      <td>Bge-Small-Zh-V1.5-Q4_K_M</td>
      <td>8</td>
      <td>27971.32</td>
    </tr>
    <tr>
      <td>Jina-Embeddings-V5-Text-Small-Retrieval-Q4_K_M</td>
      <td>8</td>
      <td>1728.41</td>
    </tr>
    <tr>
      <td>Nomic-Embed-Text-V2-Moe-Q4_0</td>
      <td>8</td>
      <td>3885.78</td>
    </tr>
    <tr>
      <td>piccolo-large-zh-v2-q4_0</td>
      <td>8</td>
      <td>1487.64</td>
    </tr>
    <tr>
      <td>Qwen3-Embedding-0.6B-Q4_0</td>
      <td>8</td>
      <td>1639.62</td>
    </tr>
    <tr>
      <td>Qwen3-Embedding-0.6B-Q8_0</td>
      <td>8</td>
      <td>1742.5</td>
    </tr>
  </tbody>
</table>


### Rerank（2 个模型）

<table>
  <thead>
    <tr>
      <th>模型</th>
      <th>threads</th>
      <th>pp512 (t/s)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Bge-Reranker-V2-M3-Q4_0</td>
      <td>8</td>
      <td>1493.25</td>
    </tr>
    <tr>
      <td>Qwen3-Reranker-0.6B-Q4_0</td>
      <td>8</td>
      <td>1650.09</td>
    </tr>
  </tbody>
</table>


### Intent（1 个模型）

<table>
  <thead>
    <tr>
      <th>模型</th>
      <th>threads</th>
      <th>pp512 (t/s)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Kev-0.8B-Q8_0</td>
      <td>8</td>
      <td>407.03</td>
    </tr>
  </tbody>
</table>


### VL Embed（1 个模型）

<table>
  <thead>
    <tr>
      <th>模型</th>
      <th>耗时 (s)</th>
      <th>threads</th>
      <th>pp (t/s)</th>
      <th>preprocess_ms</th>
      <th>encoder_ms</th>
      <th>vision_tokens</th>
      <th>text_tokens</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Qwen3-VL-Embedding-2B-Q4_0</td>
      <td>1.557</td>
      <td>8</td>
      <td>445.38</td>
      <td>58.07</td>
      <td>890.65</td>
      <td>256</td>
      <td>3</td>
    </tr>
  </tbody>
</table>


### VL Rerank（1 个模型）

<table>
  <thead>
    <tr>
      <th>模型</th>
      <th>耗时 (s)</th>
      <th>threads</th>
      <th>pp (t/s)</th>
      <th>preprocess_ms</th>
      <th>encoder_ms</th>
      <th>vision_tokens</th>
      <th>text_tokens</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Qwen3-VL-Reranker-2B-Q4_0</td>
      <td>2.419</td>
      <td>8</td>
      <td>420.1</td>
      <td>60.87</td>
      <td>894.39</td>
      <td>256</td>
      <td>349</td>
    </tr>
  </tbody>
</table>

## 获取与安装

Bianbu 用户可按[软件栈总览](../overview.md)安装系统工具包。复测性能数据时，请核对 [AI Benchmark](../toolchain/ai-benchmark.md) 中的发布批次。以下独立安装示例使用 0.2.5 的 RISC-V 64 位预编译包，在解压目录的上一级运行版本检查。

```bash
wget https://github.com/spacemit-com/llama.cpp/releases/download/v0.2.5/spacemit-llama.cpp.riscv64.0.2.5.tar.gz
tar -xf spacemit-llama.cpp.riscv64.0.2.5.tar.gz
(
  llama_dir="$PWD/spacemit-llama.cpp.riscv64.0.2.5"
  export LD_LIBRARY_PATH="$llama_dir/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  "$llama_dir/bin/llama-server" --version
)
```

上述库路径只在括号内生效。启动独立服务时，在同一命令块中将 `--version` 换成模型参数。按[模型库说明](../service_stack/model-zoo.md)准备 GGUF 文件，多模态任务还需按模型要求准备配套编码器，使用与所下载版本一致的启动参数。独立启动与 API 调用示例见 [llama.cpp 使用指南](../../compute_stack/ai_compute_stack/llama.cpp.md)。
