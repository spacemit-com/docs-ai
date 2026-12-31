---
sidebar_position: 1
---

# ONNX Runtime

SpacemiT ONNX Runtime 通过 SpacemiT 执行提供程序（EP）加速 ONNX 模型推理。本页列出版本要点、K3 实测数据和预编译包的获取方式。EP 配置、算子支持和编译方法见[计算软件栈](../../compute_stack/ai_compute_stack/onnxruntime.md)。

## 版本说明与代码下载

| 发布项 | 版本与说明 |
| --- | --- |
| [预编译包 2.0.9](https://github.com/spacemit-com/onnxruntime/releases/tag/2.0.9) | 修复 3×3 卷积尾块越界、部分卷积的中间缓冲区分配不足、opset 12 及以下的 Split 不等长拆分错误，以及未配置日志时的 EP 初始化崩溃。 |
| [Python wheel](https://git.spacemit.com/api/v4/projects/33/packages/pypi/simple/onnxruntime/) | `1.32.0+spacemit.a0` 提供适用于 Linux riscv64 的 CPython 3.12、3.13 和 3.14 安装包。 |

预编译包、EP 和 Python wheel 的版本号含义不同。例如，2.0.9 预编译包包含 `libonnxruntime.so.1.24.2+spacemit.a2` 和 `libspacemit_ep.so.2.0.9`。

[版本说明与发布包](https://github.com/spacemit-com/onnxruntime/releases) · [ONNX Runtime 源代码](https://github.com/spacemit-com/onnxruntime) · [SpacemiT EP 源代码](https://github.com/spacemit-com/spacemit-ep)

## 核心模型性能数据

数据来自 [AI Infra 2026-12-15 发布包](https://archive.spacemit.com/spacemit-ai/ai-infra/ai-infra-20261215.tar.gz) 的 EP 测试报告（提交 `4c0a10be`）。该批次提供的 ONNX Runtime 系统包版本为 `2.0.8+20261215`。

[4 线程](#4-线程)在 K3 Com260 上测试，[8 线程](#8-线程)在 K3 Pico-ITX 上测试。两组各覆盖 121 个模型，各有 117 条有效推理计时。下表并列展示两组结果。若要判断增加线程的收益，请在同一块板上固定其他条件复测。

| 模型 | 数据类型 | 输入规格 | 4 线程推理 (ms) | 8 线程推理 (ms) | 8 线程吞吐 |
| --- | --- | --- | --- | --- | --- |
| arcface_mobilefacenet_cut.q | INT8 静态 | 1×3×112×112 | 2.8981 | 2.1887 | 456.89 FPS |
| yolov8n.q | INT8 静态 | 1×3×640×640 | 14.0696 | 10.1112 | 98.90 FPS |
| resnet50.q | INT8 静态 | 1×3×224×224 | 7.3513 | 5.4645 | 183.00 FPS |
| genderage.q | INT8 静态 | 1×3×96×96 | 0.5315 | 0.5486 | 1822.82 FPS |

## 项目 Model Zoo 支持的模型性能数据

下表列出视觉、语音和文本分类中的代表模型。SenseVoice Optimized 与 SenseVoice 是两项独立记录，后者缺少有效计时。部署前请在 [AI SDK 模型库](../service_stack/model-zoo.md) 核对模型变体和依赖。

| 模型 | 数据类型 | 输入规格 | 4 线程推理 (ms) | 8 线程推理 (ms) | 8 线程吞吐 |
| --- | --- | --- | --- | --- | --- |
| mobilenet_v3_small.fp16 | FP16 | 1×3×224×224 | 3.0801 | 2.7686 | 361.19 FPS |
| SenseVoice Optimized | INT8 静态 | 1×100×560（4 个） | 167.9832 | 172.9706 | 5.78 次/秒 |
| ctc-epoch-20-avg-1-chunk-16-left-128.q | INT8 静态 | 1×45×80（99 个） | 98.1087 | 97.6418 | 10.24 次/秒 |
| kokoro-v1.1-zh.q | INT8 静态 | 1×40（3 个） | 4835.5494 | 4164.4512 | 0.24 次/秒 |
| matcha-icefall-zh-baker · model-steps-3.q | INT8 静态 | 1×48（4 个） | 579.1148 | 559.556 | 1.79 次/秒 |
| vocos-16khz-univ.q | INT8 静态 | 1×80×200 | 11.8961 | 10.1505 | 98.52 次/秒 |
| Laya 多语言 | INT8 静态 | 2×96（5 个） | 297.7464 | 259.19 | 7.72 题/秒 |

## 完整性能数据

加载与推理分别计时。吞吐量按任务以帧、调用次数、图片对数或题数每秒表示。报告采用 3 轮测试的中位数。评测条件和复测方法见 [AI Benchmark](../toolchain/ai-benchmark.md)，引擎级基准见 [ModelZoo](../../compute_stack/ai_compute_stack/modelzoo.md)。

表格按模型类型分组，组内按模型名称排序。破折号表示报告未提供有效数值。各项指标的单位见表头。

输入规格中，`1×100×560（4 个）` 表示第一个输入张量的形状为 `1×100×560`，模型共有 4 个输入张量。吞吐量按每次推理处理的样本数除以推理耗时（秒）计算，不计入加载时间。

两组中均无有效计时的 4 项为 SenseVoice、两个 LightGlue FP16 变体和 `yoloe26n_vpe_sim.fp16`。这些记录不能按零耗时或零吞吐参与比较。

### 4 线程

K3 Com260，共 121 条记录，其中 117 条提供了有效推理计时。

**视觉** · 109 个模型

<table>
  <thead>
    <tr>
      <th>模型</th>
      <th>数据类型</th>
      <th>输入规格</th>
      <th>加载 (ms)</th>
      <th>推理 (ms)</th>
      <th>吞吐</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>2d106det</td>
      <td>FP32</td>
      <td>1×3×192×192</td>
      <td>78.5</td>
      <td>6.6113</td>
      <td>151.26 FPS</td>
    </tr>
    <tr>
      <td>adaface_ir101_webface12m_merged.dynq</td>
      <td>INT8 动态</td>
      <td>1×3×112×112</td>
      <td>289.1</td>
      <td>120.846</td>
      <td>8.27 FPS</td>
    </tr>
    <tr>
      <td>arcface_mobilefacenet_cut.q</td>
      <td>INT8 静态</td>
      <td>1×3×112×112</td>
      <td>270.9</td>
      <td>2.8981</td>
      <td>345.05 FPS</td>
    </tr>
    <tr>
      <td>avtrack_deit_depth4.q</td>
      <td>INT8 静态</td>
      <td>1×3×128×128（2 个）</td>
      <td>308.8</td>
      <td>6.7838</td>
      <td>147.41 次/秒</td>
    </tr>
    <tr>
      <td>avtrack_deit_depth6.q</td>
      <td>INT8 静态</td>
      <td>1×3×128×128（2 个）</td>
      <td>400.8</td>
      <td>9.4974</td>
      <td>105.29 次/秒</td>
    </tr>
    <tr>
      <td>BANet 2D Small</td>
      <td>INT8 静态</td>
      <td>2×3×512×640</td>
      <td>2510.2</td>
      <td>118.6215</td>
      <td>8.43 对/秒</td>
    </tr>
    <tr>
      <td>clip_text</td>
      <td>FP32</td>
      <td>4×77</td>
      <td>1767.9</td>
      <td>248.2538</td>
      <td>4.03 次/秒</td>
    </tr>
    <tr>
      <td>cosplace_resnet50_512.q</td>
      <td>INT8 静态</td>
      <td>1×3×512×512</td>
      <td>517.9</td>
      <td>32.1918</td>
      <td>31.06 FPS</td>
    </tr>
    <tr>
      <td>deimv2m.fp16</td>
      <td>FP16</td>
      <td>1×3×640×640（2 个）</td>
      <td>1368.5</td>
      <td>252.466</td>
      <td>3.96 FPS</td>
    </tr>
    <tr>
      <td>deimv2n.fp16</td>
      <td>FP16</td>
      <td>1×3×640×640（2 个）</td>
      <td>574.5</td>
      <td>38.839</td>
      <td>25.75 FPS</td>
    </tr>
    <tr>
      <td>deimv2s.fp16</td>
      <td>FP16</td>
      <td>1×3×640×640（2 个）</td>
      <td>1306.4</td>
      <td>188.5717</td>
      <td>5.30 FPS</td>
    </tr>
    <tr>
      <td>det_10g.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>512.9</td>
      <td>28.0543</td>
      <td>35.65 FPS</td>
    </tr>
    <tr>
      <td>det_10g_fixed.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>273.0</td>
      <td>20.3107</td>
      <td>49.24 FPS</td>
    </tr>
    <tr>
      <td>efficientnet_v1_b0.fp16</td>
      <td>FP16</td>
      <td>1×3×224×224</td>
      <td>111.8</td>
      <td>11.8797</td>
      <td>84.18 FPS</td>
    </tr>
    <tr>
      <td>efficientnet_v1_b0.q</td>
      <td>INT8 静态</td>
      <td>1×3×224×224</td>
      <td>585.2</td>
      <td>9.0387</td>
      <td>110.64 FPS</td>
    </tr>
    <tr>
      <td>efficientnet_v1_b1.fp16</td>
      <td>FP16</td>
      <td>1×3×224×224</td>
      <td>148.5</td>
      <td>17.1817</td>
      <td>58.20 FPS</td>
    </tr>
    <tr>
      <td>efficientnet_v1_b1.q</td>
      <td>INT8 静态</td>
      <td>1×3×224×224</td>
      <td>794.6</td>
      <td>13.6034</td>
      <td>73.51 FPS</td>
    </tr>
    <tr>
      <td>efficientnet_v2_s.fp16</td>
      <td>FP16</td>
      <td>1×3×224×224</td>
      <td>238.8</td>
      <td>25.9584</td>
      <td>38.52 FPS</td>
    </tr>
    <tr>
      <td>efficientnet_v2_s.q</td>
      <td>INT8 静态</td>
      <td>1×3×224×224</td>
      <td>1409.2</td>
      <td>12.4675</td>
      <td>80.21 FPS</td>
    </tr>
    <tr>
      <td>emotion_lstm_affwild2_final.q</td>
      <td>INT8 静态</td>
      <td>1×10×512</td>
      <td>40.8</td>
      <td>9.2577</td>
      <td>108.02 次/秒</td>
    </tr>
    <tr>
      <td>emotion_resnet50_features.dynq</td>
      <td>INT8 动态</td>
      <td>1×3×224×224</td>
      <td>118.3</td>
      <td>58.667</td>
      <td>17.05 FPS</td>
    </tr>
    <tr>
      <td>emotion_resnet50_final.q</td>
      <td>INT8 静态</td>
      <td>1×3×224×224</td>
      <td>263.2</td>
      <td>7.2232</td>
      <td>138.44 FPS</td>
    </tr>
    <tr>
      <td>genderage.q</td>
      <td>INT8 静态</td>
      <td>1×3×96×96</td>
      <td>128.9</td>
      <td>0.5315</td>
      <td>1881.47 FPS</td>
    </tr>
    <tr>
      <td>image_encoder.fp16</td>
      <td>FP16</td>
      <td>1×3×256×256</td>
      <td>604.1</td>
      <td>71.7231</td>
      <td>13.94 FPS</td>
    </tr>
    <tr>
      <td>lightglue_for_superpoint_512_depth1.fp16</td>
      <td>FP16</td>
      <td>2×512×2（2 个）</td>
      <td>—</td>
      <td>—</td>
      <td>—</td>
    </tr>
    <tr>
      <td>lightglue_for_superpoint_512_depth9.fp16</td>
      <td>FP16</td>
      <td>2×512×2（2 个）</td>
      <td>—</td>
      <td>—</td>
      <td>—</td>
    </tr>
    <tr>
      <td>mixformer_v2.q</td>
      <td>INT8 静态</td>
      <td>1×3×112×112（3 个）</td>
      <td>427.0</td>
      <td>19.1442</td>
      <td>52.24 次/秒</td>
    </tr>
    <tr>
      <td>mobileclip.q</td>
      <td>INT8 静态</td>
      <td>1×77</td>
      <td>840.9</td>
      <td>23.6917</td>
      <td>42.21 次/秒</td>
    </tr>
    <tr>
      <td>mobilenet_v1.q</td>
      <td>INT8 静态</td>
      <td>1×3×224×224</td>
      <td>138.9</td>
      <td>2.0965</td>
      <td>476.99 FPS</td>
    </tr>
    <tr>
      <td>mobilenet_v2.q</td>
      <td>INT8 静态</td>
      <td>1×3×224×224</td>
      <td>225.5</td>
      <td>2.3553</td>
      <td>424.57 FPS</td>
    </tr>
    <tr>
      <td>mobilenet_v3_large.fp16</td>
      <td>FP16</td>
      <td>1×3×224×224</td>
      <td>93.5</td>
      <td>5.7967</td>
      <td>172.51 FPS</td>
    </tr>
    <tr>
      <td>mobilenet_v3_small.fp16</td>
      <td>FP16</td>
      <td>1×3×224×224</td>
      <td>80.4</td>
      <td>3.0801</td>
      <td>324.66 FPS</td>
    </tr>
    <tr>
      <td>mobilesam_decoder_sim.dynq</td>
      <td>INT8 动态</td>
      <td>1×256×28×28（5 个）</td>
      <td>316.3</td>
      <td>18.6684</td>
      <td>53.57 次/秒</td>
    </tr>
    <tr>
      <td>mobilesam_encoder_tiny_sim.fp16</td>
      <td>FP16</td>
      <td>1×3×448×448</td>
      <td>160.4</td>
      <td>60.0042</td>
      <td>16.67 FPS</td>
    </tr>
    <tr>
      <td>mobileseg_mobilenetv2_cityscapes_1024x512.q</td>
      <td>INT8 静态</td>
      <td>1×3×512×1024</td>
      <td>627.3</td>
      <td>26.8974</td>
      <td>37.18 FPS</td>
    </tr>
    <tr>
      <td>nanotrack_backbone1</td>
      <td>FP32</td>
      <td>1×3×127×127</td>
      <td>60.5</td>
      <td>2.9118</td>
      <td>343.43 FPS</td>
    </tr>
    <tr>
      <td>nanotrack_backbone2.q</td>
      <td>INT8 静态</td>
      <td>1×3×255×255</td>
      <td>126.1</td>
      <td>2.3099</td>
      <td>432.92 FPS</td>
    </tr>
    <tr>
      <td>nanotrack_head.q</td>
      <td>INT8 静态</td>
      <td>1×96×8×8（2 个）</td>
      <td>125.8</td>
      <td>0.4176</td>
      <td>2394.64 次/秒</td>
    </tr>
    <tr>
      <td>ocsort_yoloxs_sim.fp32</td>
      <td>FP32</td>
      <td>1×3×608×1088</td>
      <td>156.8</td>
      <td>497.6131</td>
      <td>2.01 FPS</td>
    </tr>
    <tr>
      <td>PP-OCRv6_small_det_640x640.fp16</td>
      <td>FP16</td>
      <td>1×3×640×640</td>
      <td>93.1</td>
      <td>65.496</td>
      <td>15.27 FPS</td>
    </tr>
    <tr>
      <td>PP-OCRv6_small_rec_48x320.dynq</td>
      <td>INT8 动态</td>
      <td>1×3×48×320</td>
      <td>119.2</td>
      <td>16.2277</td>
      <td>61.62 FPS</td>
    </tr>
    <tr>
      <td>PP-OCRv6_tiny_det_640x640.fp16</td>
      <td>FP16</td>
      <td>1×3×640×640</td>
      <td>83.9</td>
      <td>33.5612</td>
      <td>29.80 FPS</td>
    </tr>
    <tr>
      <td>PP-OCRv6_tiny_rec_48x320.dynq</td>
      <td>INT8 动态</td>
      <td>1×3×48×320</td>
      <td>64.8</td>
      <td>4.3594</td>
      <td>229.39 FPS</td>
    </tr>
    <tr>
      <td>pp_liteseg.q</td>
      <td>INT8 静态</td>
      <td>1×3×512×1024</td>
      <td>719.8</td>
      <td>154.4309</td>
      <td>6.48 FPS</td>
    </tr>
    <tr>
      <td>resnet18.q</td>
      <td>INT8 静态</td>
      <td>1×3×224×224</td>
      <td>107.6</td>
      <td>3.0017</td>
      <td>333.14 FPS</td>
    </tr>
    <tr>
      <td>resnet50.b4.q</td>
      <td>INT8 静态</td>
      <td>4×3×224×224</td>
      <td>210.6</td>
      <td>23.1689</td>
      <td>172.65 图/秒</td>
    </tr>
    <tr>
      <td>resnet50.fp16</td>
      <td>FP16</td>
      <td>1×3×224×224</td>
      <td>150.3</td>
      <td>14.794</td>
      <td>67.59 FPS</td>
    </tr>
    <tr>
      <td>resnet50.q</td>
      <td>INT8 静态</td>
      <td>1×3×224×224</td>
      <td>258.9</td>
      <td>7.3513</td>
      <td>136.03 FPS</td>
    </tr>
    <tr>
      <td>rfdetr-medium.fp16</td>
      <td>FP16</td>
      <td>1×3×576×576</td>
      <td>777.2</td>
      <td>133.3807</td>
      <td>7.50 FPS</td>
    </tr>
    <tr>
      <td>rfdetr-nano.fp16</td>
      <td>FP16</td>
      <td>1×3×384×384</td>
      <td>657.7</td>
      <td>48.8772</td>
      <td>20.46 FPS</td>
    </tr>
    <tr>
      <td>rfdetr-small.fp16</td>
      <td>FP16</td>
      <td>1×3×512×512</td>
      <td>715.3</td>
      <td>86.7667</td>
      <td>11.53 FPS</td>
    </tr>
    <tr>
      <td>rtdetr_r18.fp16</td>
      <td>FP16</td>
      <td>1×3×640×640（2 个）</td>
      <td>531.9</td>
      <td>78.8675</td>
      <td>12.68 FPS</td>
    </tr>
    <tr>
      <td>rtdetrv2_s.fp16</td>
      <td>FP16</td>
      <td>1×3×640×640（2 个）</td>
      <td>513.6</td>
      <td>79.3641</td>
      <td>12.60 FPS</td>
    </tr>
    <tr>
      <td>rtmpose_m.fp16</td>
      <td>FP16</td>
      <td>1×3×256×192</td>
      <td>246.7</td>
      <td>12.3374</td>
      <td>81.05 FPS</td>
    </tr>
    <tr>
      <td>rtmpose_s.fp16</td>
      <td>FP16</td>
      <td>1×3×256×192</td>
      <td>164.4</td>
      <td>7.086</td>
      <td>141.12 FPS</td>
    </tr>
    <tr>
      <td>siglip2_text_encoder.dynq</td>
      <td>INT8 动态</td>
      <td>1×64</td>
      <td>4660.3</td>
      <td>38.4899</td>
      <td>25.98 次/秒</td>
    </tr>
    <tr>
      <td>siglip2_vision_encoder_fp16_proj.dynq</td>
      <td>INT8 动态</td>
      <td>1×3×224×224</td>
      <td>990.2</td>
      <td>69.8554</td>
      <td>14.32 FPS</td>
    </tr>
    <tr>
      <td>stgcn.dynq</td>
      <td>INT8 动态</td>
      <td>1×3×30×14（2 个）</td>
      <td>207.4</td>
      <td>55.22</td>
      <td>18.11 次/秒</td>
    </tr>
    <tr>
      <td>stgcn.fp32</td>
      <td>FP32</td>
      <td>1×3×30×14（2 个）</td>
      <td>210.5</td>
      <td>374.9583</td>
      <td>2.67 次/秒</td>
    </tr>
    <tr>
      <td>superpoint_512x512_top512_batch1</td>
      <td>FP32</td>
      <td>1×1×512×512</td>
      <td>70.0</td>
      <td>553.7266</td>
      <td>1.81 FPS</td>
    </tr>
    <tr>
      <td>superpoint_512x512_top512_batch1.q</td>
      <td>INT8 静态</td>
      <td>1×1×512×512</td>
      <td>116.0</td>
      <td>35.337</td>
      <td>28.30 FPS</td>
    </tr>
    <tr>
      <td>text_encoder</td>
      <td>FP32</td>
      <td>1×77</td>
      <td>2187.4</td>
      <td>157.7542</td>
      <td>6.34 次/秒</td>
    </tr>
    <tr>
      <td>vit_b_16.fp16</td>
      <td>FP16</td>
      <td>1×3×224×224</td>
      <td>390.7</td>
      <td>46.1521</td>
      <td>21.67 FPS</td>
    </tr>
    <tr>
      <td>vit_b_16.q</td>
      <td>INT8 静态</td>
      <td>1×3×224×224</td>
      <td>617.4</td>
      <td>33.8725</td>
      <td>29.52 FPS</td>
    </tr>
    <tr>
      <td>w600k_r50.q</td>
      <td>INT8 静态</td>
      <td>1×3×112×112</td>
      <td>468.3</td>
      <td>16.0292</td>
      <td>62.39 FPS</td>
    </tr>
    <tr>
      <td>yolo11m.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>1123.0</td>
      <td>61.0085</td>
      <td>16.39 FPS</td>
    </tr>
    <tr>
      <td>yolo11n.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>780.6</td>
      <td>15.6459</td>
      <td>63.91 FPS</td>
    </tr>
    <tr>
      <td>yolo11s.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>796.0</td>
      <td>26.944</td>
      <td>37.11 FPS</td>
    </tr>
    <tr>
      <td>yolo12m.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>1530.8</td>
      <td>107.9036</td>
      <td>9.27 FPS</td>
    </tr>
    <tr>
      <td>yolo12n.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>1353.5</td>
      <td>31.8668</td>
      <td>31.38 FPS</td>
    </tr>
    <tr>
      <td>yolo12s.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>1365.4</td>
      <td>56.4434</td>
      <td>17.72 FPS</td>
    </tr>
    <tr>
      <td>yolo26m-depth.fp16</td>
      <td>FP16</td>
      <td>1×3×768×768</td>
      <td>362.1</td>
      <td>149.9383</td>
      <td>6.67 FPS</td>
    </tr>
    <tr>
      <td>yolo26m-seg.fp16</td>
      <td>FP16</td>
      <td>1×3×640×640</td>
      <td>432.5</td>
      <td>135.6237</td>
      <td>7.37 FPS</td>
    </tr>
    <tr>
      <td>yolo26m-sem.fp16</td>
      <td>FP16</td>
      <td>1×3×512×1024</td>
      <td>139.1</td>
      <td>122.4969</td>
      <td>8.16 FPS</td>
    </tr>
    <tr>
      <td>yolo26m.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>2209.8</td>
      <td>72.0573</td>
      <td>13.88 FPS</td>
    </tr>
    <tr>
      <td>yolo26n-depth.fp16</td>
      <td>FP16</td>
      <td>1×3×768×768</td>
      <td>253.9</td>
      <td>56.2354</td>
      <td>17.78 FPS</td>
    </tr>
    <tr>
      <td>yolo26n-seg.fp16</td>
      <td>FP16</td>
      <td>1×3×640×640</td>
      <td>305.0</td>
      <td>27.4208</td>
      <td>36.47 FPS</td>
    </tr>
    <tr>
      <td>yolo26n-sem.fp16</td>
      <td>FP16</td>
      <td>1×3×512×1024</td>
      <td>93.4</td>
      <td>46.2331</td>
      <td>21.63 FPS</td>
    </tr>
    <tr>
      <td>yolo26n.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>1843.9</td>
      <td>20.9367</td>
      <td>47.76 FPS</td>
    </tr>
    <tr>
      <td>yolo26s-depth.fp16</td>
      <td>FP16</td>
      <td>1×3×768×768</td>
      <td>290.1</td>
      <td>82.2036</td>
      <td>12.16 FPS</td>
    </tr>
    <tr>
      <td>yolo26s-seg.fp16</td>
      <td>FP16</td>
      <td>1×3×640×640</td>
      <td>341.3</td>
      <td>54.5761</td>
      <td>18.32 FPS</td>
    </tr>
    <tr>
      <td>yolo26s-sem.fp16</td>
      <td>FP16</td>
      <td>1×3×512×1024</td>
      <td>107.4</td>
      <td>65.0104</td>
      <td>15.38 FPS</td>
    </tr>
    <tr>
      <td>yolo26s.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>1925.9</td>
      <td>34.2574</td>
      <td>29.19 FPS</td>
    </tr>
    <tr>
      <td>yoloe-v8s-seg.dynq</td>
      <td>INT8 动态</td>
      <td>1×3×640×640（2 个）</td>
      <td>267.6</td>
      <td>606.6079</td>
      <td>1.65 FPS</td>
    </tr>
    <tr>
      <td>yoloe26n_text_sim.fp16</td>
      <td>FP16</td>
      <td>1×77</td>
      <td>697.1</td>
      <td>15.3364</td>
      <td>65.20 次/秒</td>
    </tr>
    <tr>
      <td>yoloe26n_vp_det_sim.fp16</td>
      <td>FP16</td>
      <td>1×3×640×640（2 个）</td>
      <td>159.1</td>
      <td>27.5506</td>
      <td>36.30 FPS</td>
    </tr>
    <tr>
      <td>yoloe26n_vpe_sim.fp16</td>
      <td>FP16</td>
      <td>—</td>
      <td>—</td>
      <td>—</td>
      <td>—</td>
    </tr>
    <tr>
      <td>yolop-288-512-sim.q</td>
      <td>INT8 静态</td>
      <td>1×3×288×512</td>
      <td>1176.2</td>
      <td>67.7056</td>
      <td>14.77 FPS</td>
    </tr>
    <tr>
      <td>yolopv2_288x512_sim.q</td>
      <td>INT8 静态</td>
      <td>1×3×288×512</td>
      <td>1317.6</td>
      <td>63.1532</td>
      <td>15.83 FPS</td>
    </tr>
    <tr>
      <td>yolov5_gesture.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>410.9</td>
      <td>20.6009</td>
      <td>48.54 FPS</td>
    </tr>
    <tr>
      <td>yolov5n-face_cut.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>781.5</td>
      <td>23.0719</td>
      <td>43.34 FPS</td>
    </tr>
    <tr>
      <td>yolov5n.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>626.3</td>
      <td>14.5653</td>
      <td>68.66 FPS</td>
    </tr>
    <tr>
      <td>yolov5s.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>636.7</td>
      <td>24.2083</td>
      <td>41.31 FPS</td>
    </tr>
    <tr>
      <td>yolov8_fire.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>506.6</td>
      <td>24.1966</td>
      <td>41.33 FPS</td>
    </tr>
    <tr>
      <td>yolov8m-pose.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>883.6</td>
      <td>51.0304</td>
      <td>19.60 FPS</td>
    </tr>
    <tr>
      <td>yolov8m-seg.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>897.3</td>
      <td>59.0153</td>
      <td>16.94 FPS</td>
    </tr>
    <tr>
      <td>yolov8m.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>787.2</td>
      <td>48.6478</td>
      <td>20.56 FPS</td>
    </tr>
    <tr>
      <td>yolov8m_no_dfl.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>774.7</td>
      <td>47.7015</td>
      <td>20.96 FPS</td>
    </tr>
    <tr>
      <td>yolov8n-pose.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>635.0</td>
      <td>15.5926</td>
      <td>64.13 FPS</td>
    </tr>
    <tr>
      <td>yolov8n-seg.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>646.8</td>
      <td>16.615</td>
      <td>60.19 FPS</td>
    </tr>
    <tr>
      <td>yolov8n.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>543.0</td>
      <td>14.0696</td>
      <td>71.08 FPS</td>
    </tr>
    <tr>
      <td>yolov8n_no_dfl.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>533.7</td>
      <td>12.7707</td>
      <td>78.30 FPS</td>
    </tr>
    <tr>
      <td>yolov8s-pose.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>642.2</td>
      <td>27.2614</td>
      <td>36.68 FPS</td>
    </tr>
    <tr>
      <td>yolov8s-seg.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>652.3</td>
      <td>30.5863</td>
      <td>32.69 FPS</td>
    </tr>
    <tr>
      <td>yolov8s-worldv2.dynq</td>
      <td>INT8 动态</td>
      <td>1×3×640×640（2 个）</td>
      <td>299.6</td>
      <td>557.8269</td>
      <td>1.79 FPS</td>
    </tr>
    <tr>
      <td>yolov8s.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>549.6</td>
      <td>25.0844</td>
      <td>39.87 FPS</td>
    </tr>
    <tr>
      <td>yolov8s_no_dfl.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>539.7</td>
      <td>23.9148</td>
      <td>41.82 FPS</td>
    </tr>
    <tr>
      <td>yolov8x.fp16</td>
      <td>FP16</td>
      <td>1×3×960×960</td>
      <td>358.5</td>
      <td>466.9399</td>
      <td>2.14 FPS</td>
    </tr>
    <tr>
      <td>yolov8x.q</td>
      <td>INT8 静态</td>
      <td>1×3×960×960</td>
      <td>1072.0</td>
      <td>260.6134</td>
      <td>3.84 FPS</td>
    </tr>
  </tbody>
</table>


**语音识别** · 3 个模型

<table>
  <thead>
    <tr>
      <th>模型</th>
      <th>数据类型</th>
      <th>输入规格</th>
      <th>加载 (ms)</th>
      <th>推理 (ms)</th>
      <th>吞吐</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ctc-epoch-20-avg-1-chunk-16-left-128.q</td>
      <td>INT8 静态</td>
      <td>1×45×80（99 个）</td>
      <td>13918.8</td>
      <td>98.1087</td>
      <td>10.19 次/秒</td>
    </tr>
    <tr>
      <td>SenseVoice</td>
      <td>INT8 动态</td>
      <td>—</td>
      <td>—</td>
      <td>—</td>
      <td>—</td>
    </tr>
    <tr>
      <td>SenseVoice Optimized</td>
      <td>INT8 静态</td>
      <td>1×100×560（4 个）</td>
      <td>6045.7</td>
      <td>167.9832</td>
      <td>5.95 次/秒</td>
    </tr>
  </tbody>
</table>


**语音合成** · 7 个模型

<table>
  <thead>
    <tr>
      <th>模型</th>
      <th>数据类型</th>
      <th>输入规格</th>
      <th>加载 (ms)</th>
      <th>推理 (ms)</th>
      <th>吞吐</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>kokoro-v1.0-en.q</td>
      <td>INT8 静态</td>
      <td>1×40（3 个）</td>
      <td>3577.6</td>
      <td>5674.3869</td>
      <td>0.18 次/秒</td>
    </tr>
    <tr>
      <td>kokoro-v1.1-zh.q</td>
      <td>INT8 静态</td>
      <td>1×40（3 个）</td>
      <td>4465.9</td>
      <td>4835.5494</td>
      <td>0.21 次/秒</td>
    </tr>
    <tr>
      <td>matcha-icefall-en_US-ljspeech · model-steps-3.q</td>
      <td>INT8 静态</td>
      <td>1×48（4 个）</td>
      <td>3568.3</td>
      <td>235.306</td>
      <td>4.25 次/秒</td>
    </tr>
    <tr>
      <td>matcha-icefall-zh-baker · model-steps-3.q</td>
      <td>INT8 静态</td>
      <td>1×48（4 个）</td>
      <td>3574.4</td>
      <td>579.1148</td>
      <td>1.73 次/秒</td>
    </tr>
    <tr>
      <td>matcha-icefall-zh-en · model-steps-3.q</td>
      <td>INT8 静态</td>
      <td>1×48（4 个）</td>
      <td>3576.1</td>
      <td>615.0739</td>
      <td>1.63 次/秒</td>
    </tr>
    <tr>
      <td>vocos-16khz-univ.q</td>
      <td>INT8 静态</td>
      <td>1×80×200</td>
      <td>124.1</td>
      <td>11.8961</td>
      <td>84.06 次/秒</td>
    </tr>
    <tr>
      <td>vocos-22khz-univ.q</td>
      <td>INT8 静态</td>
      <td>1×80×200</td>
      <td>124.0</td>
      <td>11.9937</td>
      <td>83.38 次/秒</td>
    </tr>
  </tbody>
</table>


**交付用例** · 2 个模型

<table>
  <thead>
    <tr>
      <th>模型</th>
      <th>数据类型</th>
      <th>输入规格</th>
      <th>加载 (ms)</th>
      <th>推理 (ms)</th>
      <th>吞吐</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>LAS2-M</td>
      <td>FP16</td>
      <td>1×3×288×384（2 个）</td>
      <td>428.0</td>
      <td>38.4232</td>
      <td>26.03 对/秒</td>
    </tr>
    <tr>
      <td>Laya 多语言</td>
      <td>INT8 静态</td>
      <td>2×96（5 个）</td>
      <td>2877.1</td>
      <td>297.7464</td>
      <td>6.72 题/秒</td>
    </tr>
  </tbody>
</table>


### 8 线程

K3 Pico-ITX，共 121 条记录，其中 117 条提供了有效推理计时。

**视觉** · 109 个模型

<table>
  <thead>
    <tr>
      <th>模型</th>
      <th>数据类型</th>
      <th>输入规格</th>
      <th>加载 (ms)</th>
      <th>推理 (ms)</th>
      <th>吞吐</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>2d106det</td>
      <td>FP32</td>
      <td>1×3×192×192</td>
      <td>86.8</td>
      <td>4.8065</td>
      <td>208.05 FPS</td>
    </tr>
    <tr>
      <td>adaface_ir101_webface12m_merged.dynq</td>
      <td>INT8 动态</td>
      <td>1×3×112×112</td>
      <td>318.7</td>
      <td>89.3864</td>
      <td>11.19 FPS</td>
    </tr>
    <tr>
      <td>arcface_mobilefacenet_cut.q</td>
      <td>INT8 静态</td>
      <td>1×3×112×112</td>
      <td>295.9</td>
      <td>2.1887</td>
      <td>456.89 FPS</td>
    </tr>
    <tr>
      <td>avtrack_deit_depth4.q</td>
      <td>INT8 静态</td>
      <td>1×3×128×128（2 个）</td>
      <td>341.6</td>
      <td>4.8625</td>
      <td>205.66 次/秒</td>
    </tr>
    <tr>
      <td>avtrack_deit_depth6.q</td>
      <td>INT8 静态</td>
      <td>1×3×128×128（2 个）</td>
      <td>442.0</td>
      <td>6.6769</td>
      <td>149.77 次/秒</td>
    </tr>
    <tr>
      <td>BANet 2D Small</td>
      <td>INT8 静态</td>
      <td>2×3×512×640</td>
      <td>2729.7</td>
      <td>77.5444</td>
      <td>12.90 对/秒</td>
    </tr>
    <tr>
      <td>clip_text</td>
      <td>FP32</td>
      <td>4×77</td>
      <td>2018.8</td>
      <td>178.8555</td>
      <td>5.59 次/秒</td>
    </tr>
    <tr>
      <td>cosplace_resnet50_512.q</td>
      <td>INT8 静态</td>
      <td>1×3×512×512</td>
      <td>569.3</td>
      <td>22.1777</td>
      <td>45.09 FPS</td>
    </tr>
    <tr>
      <td>deimv2m.fp16</td>
      <td>FP16</td>
      <td>1×3×640×640（2 个）</td>
      <td>1521.2</td>
      <td>198.9919</td>
      <td>5.03 FPS</td>
    </tr>
    <tr>
      <td>deimv2n.fp16</td>
      <td>FP16</td>
      <td>1×3×640×640（2 个）</td>
      <td>635.6</td>
      <td>30.477</td>
      <td>32.81 FPS</td>
    </tr>
    <tr>
      <td>deimv2s.fp16</td>
      <td>FP16</td>
      <td>1×3×640×640（2 个）</td>
      <td>1452.4</td>
      <td>148.988</td>
      <td>6.71 FPS</td>
    </tr>
    <tr>
      <td>det_10g.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>566.7</td>
      <td>21.5412</td>
      <td>46.42 FPS</td>
    </tr>
    <tr>
      <td>det_10g_fixed.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>300.1</td>
      <td>12.9465</td>
      <td>77.24 FPS</td>
    </tr>
    <tr>
      <td>efficientnet_v1_b0.fp16</td>
      <td>FP16</td>
      <td>1×3×224×224</td>
      <td>122.7</td>
      <td>9.7578</td>
      <td>102.48 FPS</td>
    </tr>
    <tr>
      <td>efficientnet_v1_b0.q</td>
      <td>INT8 静态</td>
      <td>1×3×224×224</td>
      <td>639.9</td>
      <td>7.7368</td>
      <td>129.25 FPS</td>
    </tr>
    <tr>
      <td>efficientnet_v1_b1.fp16</td>
      <td>FP16</td>
      <td>1×3×224×224</td>
      <td>164.1</td>
      <td>13.9434</td>
      <td>71.72 FPS</td>
    </tr>
    <tr>
      <td>efficientnet_v1_b1.q</td>
      <td>INT8 静态</td>
      <td>1×3×224×224</td>
      <td>863.5</td>
      <td>11.2056</td>
      <td>89.24 FPS</td>
    </tr>
    <tr>
      <td>efficientnet_v2_s.fp16</td>
      <td>FP16</td>
      <td>1×3×224×224</td>
      <td>262.9</td>
      <td>18.5983</td>
      <td>53.77 FPS</td>
    </tr>
    <tr>
      <td>efficientnet_v2_s.q</td>
      <td>INT8 静态</td>
      <td>1×3×224×224</td>
      <td>1525.5</td>
      <td>11.299</td>
      <td>88.50 FPS</td>
    </tr>
    <tr>
      <td>emotion_lstm_affwild2_final.q</td>
      <td>INT8 静态</td>
      <td>1×10×512</td>
      <td>44.1</td>
      <td>6.4874</td>
      <td>154.14 次/秒</td>
    </tr>
    <tr>
      <td>emotion_resnet50_features.dynq</td>
      <td>INT8 动态</td>
      <td>1×3×224×224</td>
      <td>129.3</td>
      <td>41.5344</td>
      <td>24.08 FPS</td>
    </tr>
    <tr>
      <td>emotion_resnet50_final.q</td>
      <td>INT8 静态</td>
      <td>1×3×224×224</td>
      <td>289.1</td>
      <td>5.4024</td>
      <td>185.10 FPS</td>
    </tr>
    <tr>
      <td>genderage.q</td>
      <td>INT8 静态</td>
      <td>1×3×96×96</td>
      <td>140.9</td>
      <td>0.5486</td>
      <td>1822.82 FPS</td>
    </tr>
    <tr>
      <td>image_encoder.fp16</td>
      <td>FP16</td>
      <td>1×3×256×256</td>
      <td>682.1</td>
      <td>49.6875</td>
      <td>20.13 FPS</td>
    </tr>
    <tr>
      <td>lightglue_for_superpoint_512_depth1.fp16</td>
      <td>FP16</td>
      <td>2×512×2（2 个）</td>
      <td>—</td>
      <td>—</td>
      <td>—</td>
    </tr>
    <tr>
      <td>lightglue_for_superpoint_512_depth9.fp16</td>
      <td>FP16</td>
      <td>2×512×2（2 个）</td>
      <td>—</td>
      <td>—</td>
      <td>—</td>
    </tr>
    <tr>
      <td>mixformer_v2.q</td>
      <td>INT8 静态</td>
      <td>1×3×112×112（3 个）</td>
      <td>475.1</td>
      <td>11.1365</td>
      <td>89.79 次/秒</td>
    </tr>
    <tr>
      <td>mobileclip.q</td>
      <td>INT8 静态</td>
      <td>1×77</td>
      <td>967.1</td>
      <td>19.0334</td>
      <td>52.54 次/秒</td>
    </tr>
    <tr>
      <td>mobilenet_v1.q</td>
      <td>INT8 静态</td>
      <td>1×3×224×224</td>
      <td>151.8</td>
      <td>1.6057</td>
      <td>622.78 FPS</td>
    </tr>
    <tr>
      <td>mobilenet_v2.q</td>
      <td>INT8 静态</td>
      <td>1×3×224×224</td>
      <td>246.0</td>
      <td>1.8699</td>
      <td>534.79 FPS</td>
    </tr>
    <tr>
      <td>mobilenet_v3_large.fp16</td>
      <td>FP16</td>
      <td>1×3×224×224</td>
      <td>102.8</td>
      <td>4.6166</td>
      <td>216.61 FPS</td>
    </tr>
    <tr>
      <td>mobilenet_v3_small.fp16</td>
      <td>FP16</td>
      <td>1×3×224×224</td>
      <td>88.3</td>
      <td>2.7686</td>
      <td>361.19 FPS</td>
    </tr>
    <tr>
      <td>mobilesam_decoder_sim.dynq</td>
      <td>INT8 动态</td>
      <td>1×256×28×28（5 个）</td>
      <td>349.0</td>
      <td>16.1035</td>
      <td>62.10 次/秒</td>
    </tr>
    <tr>
      <td>mobilesam_encoder_tiny_sim.fp16</td>
      <td>FP16</td>
      <td>1×3×448×448</td>
      <td>178.5</td>
      <td>39.4239</td>
      <td>25.37 FPS</td>
    </tr>
    <tr>
      <td>mobileseg_mobilenetv2_cityscapes_1024x512.q</td>
      <td>INT8 静态</td>
      <td>1×3×512×1024</td>
      <td>687.1</td>
      <td>15.8981</td>
      <td>62.90 FPS</td>
    </tr>
    <tr>
      <td>nanotrack_backbone1</td>
      <td>FP32</td>
      <td>1×3×127×127</td>
      <td>66.4</td>
      <td>1.9871</td>
      <td>503.25 FPS</td>
    </tr>
    <tr>
      <td>nanotrack_backbone2.q</td>
      <td>INT8 静态</td>
      <td>1×3×255×255</td>
      <td>136.5</td>
      <td>1.6563</td>
      <td>603.76 FPS</td>
    </tr>
    <tr>
      <td>nanotrack_head.q</td>
      <td>INT8 静态</td>
      <td>1×96×8×8（2 个）</td>
      <td>132.0</td>
      <td>0.4144</td>
      <td>2413.13 次/秒</td>
    </tr>
    <tr>
      <td>ocsort_yoloxs_sim.fp32</td>
      <td>FP32</td>
      <td>1×3×608×1088</td>
      <td>172.6</td>
      <td>327.4922</td>
      <td>3.05 FPS</td>
    </tr>
    <tr>
      <td>PP-OCRv6_small_det_640x640.fp16</td>
      <td>FP16</td>
      <td>1×3×640×640</td>
      <td>102.1</td>
      <td>44.5417</td>
      <td>22.45 FPS</td>
    </tr>
    <tr>
      <td>PP-OCRv6_small_rec_48x320.dynq</td>
      <td>INT8 动态</td>
      <td>1×3×48×320</td>
      <td>131.0</td>
      <td>12.0681</td>
      <td>82.86 FPS</td>
    </tr>
    <tr>
      <td>PP-OCRv6_tiny_det_640x640.fp16</td>
      <td>FP16</td>
      <td>1×3×640×640</td>
      <td>91.9</td>
      <td>25.8725</td>
      <td>38.65 FPS</td>
    </tr>
    <tr>
      <td>PP-OCRv6_tiny_rec_48x320.dynq</td>
      <td>INT8 动态</td>
      <td>1×3×48×320</td>
      <td>70.6</td>
      <td>3.054</td>
      <td>327.44 FPS</td>
    </tr>
    <tr>
      <td>pp_liteseg.q</td>
      <td>INT8 静态</td>
      <td>1×3×512×1024</td>
      <td>794.3</td>
      <td>122.7581</td>
      <td>8.15 FPS</td>
    </tr>
    <tr>
      <td>resnet18.q</td>
      <td>INT8 静态</td>
      <td>1×3×224×224</td>
      <td>118.3</td>
      <td>2.2268</td>
      <td>449.07 FPS</td>
    </tr>
    <tr>
      <td>resnet50.b4.q</td>
      <td>INT8 静态</td>
      <td>4×3×224×224</td>
      <td>232.8</td>
      <td>15.0482</td>
      <td>265.81 图/秒</td>
    </tr>
    <tr>
      <td>resnet50.fp16</td>
      <td>FP16</td>
      <td>1×3×224×224</td>
      <td>168.7</td>
      <td>12.0204</td>
      <td>83.19 FPS</td>
    </tr>
    <tr>
      <td>resnet50.q</td>
      <td>INT8 静态</td>
      <td>1×3×224×224</td>
      <td>286.2</td>
      <td>5.4645</td>
      <td>183.00 FPS</td>
    </tr>
    <tr>
      <td>rfdetr-medium.fp16</td>
      <td>FP16</td>
      <td>1×3×576×576</td>
      <td>864.9</td>
      <td>91.2361</td>
      <td>10.96 FPS</td>
    </tr>
    <tr>
      <td>rfdetr-nano.fp16</td>
      <td>FP16</td>
      <td>1×3×384×384</td>
      <td>731.8</td>
      <td>34.3156</td>
      <td>29.14 FPS</td>
    </tr>
    <tr>
      <td>rfdetr-small.fp16</td>
      <td>FP16</td>
      <td>1×3×512×512</td>
      <td>797.8</td>
      <td>56.7743</td>
      <td>17.61 FPS</td>
    </tr>
    <tr>
      <td>rtdetr_r18.fp16</td>
      <td>FP16</td>
      <td>1×3×640×640（2 个）</td>
      <td>595.0</td>
      <td>55.1402</td>
      <td>18.14 FPS</td>
    </tr>
    <tr>
      <td>rtdetrv2_s.fp16</td>
      <td>FP16</td>
      <td>1×3×640×640（2 个）</td>
      <td>570.9</td>
      <td>56.0562</td>
      <td>17.84 FPS</td>
    </tr>
    <tr>
      <td>rtmpose_m.fp16</td>
      <td>FP16</td>
      <td>1×3×256×192</td>
      <td>272.9</td>
      <td>10.4211</td>
      <td>95.96 FPS</td>
    </tr>
    <tr>
      <td>rtmpose_s.fp16</td>
      <td>FP16</td>
      <td>1×3×256×192</td>
      <td>181.9</td>
      <td>5.8506</td>
      <td>170.92 FPS</td>
    </tr>
    <tr>
      <td>siglip2_text_encoder.dynq</td>
      <td>INT8 动态</td>
      <td>1×64</td>
      <td>5269.7</td>
      <td>35.4767</td>
      <td>28.19 次/秒</td>
    </tr>
    <tr>
      <td>siglip2_vision_encoder_fp16_proj.dynq</td>
      <td>INT8 动态</td>
      <td>1×3×224×224</td>
      <td>1138.4</td>
      <td>56.5424</td>
      <td>17.69 FPS</td>
    </tr>
    <tr>
      <td>stgcn.dynq</td>
      <td>INT8 动态</td>
      <td>1×3×30×14（2 个）</td>
      <td>230.8</td>
      <td>51.2507</td>
      <td>19.51 次/秒</td>
    </tr>
    <tr>
      <td>stgcn.fp32</td>
      <td>FP32</td>
      <td>1×3×30×14（2 个）</td>
      <td>231.9</td>
      <td>411.8631</td>
      <td>2.43 次/秒</td>
    </tr>
    <tr>
      <td>superpoint_512x512_top512_batch1</td>
      <td>FP32</td>
      <td>1×1×512×512</td>
      <td>77.8</td>
      <td>364.5834</td>
      <td>2.74 FPS</td>
    </tr>
    <tr>
      <td>superpoint_512x512_top512_batch1.q</td>
      <td>INT8 静态</td>
      <td>1×1×512×512</td>
      <td>127.3</td>
      <td>25.6731</td>
      <td>38.95 FPS</td>
    </tr>
    <tr>
      <td>text_encoder</td>
      <td>FP32</td>
      <td>1×77</td>
      <td>2492.4</td>
      <td>118.0248</td>
      <td>8.47 次/秒</td>
    </tr>
    <tr>
      <td>vit_b_16.fp16</td>
      <td>FP16</td>
      <td>1×3×224×224</td>
      <td>448.3</td>
      <td>35.7181</td>
      <td>28.00 FPS</td>
    </tr>
    <tr>
      <td>vit_b_16.q</td>
      <td>INT8 静态</td>
      <td>1×3×224×224</td>
      <td>678.3</td>
      <td>23.234</td>
      <td>43.04 FPS</td>
    </tr>
    <tr>
      <td>w600k_r50.q</td>
      <td>INT8 静态</td>
      <td>1×3×112×112</td>
      <td>513.6</td>
      <td>11.5322</td>
      <td>86.71 FPS</td>
    </tr>
    <tr>
      <td>yolo11m.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>1222.9</td>
      <td>40.339</td>
      <td>24.79 FPS</td>
    </tr>
    <tr>
      <td>yolo11n.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>856.3</td>
      <td>11.1354</td>
      <td>89.80 FPS</td>
    </tr>
    <tr>
      <td>yolo11s.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>874.2</td>
      <td>18.6977</td>
      <td>53.48 FPS</td>
    </tr>
    <tr>
      <td>yolo12m.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>1665.0</td>
      <td>70.2222</td>
      <td>14.24 FPS</td>
    </tr>
    <tr>
      <td>yolo12n.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>1480.1</td>
      <td>22.1981</td>
      <td>45.05 FPS</td>
    </tr>
    <tr>
      <td>yolo12s.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>1501.3</td>
      <td>37.2073</td>
      <td>26.88 FPS</td>
    </tr>
    <tr>
      <td>yolo26m-depth.fp16</td>
      <td>FP16</td>
      <td>1×3×768×768</td>
      <td>407.5</td>
      <td>115.94</td>
      <td>8.63 FPS</td>
    </tr>
    <tr>
      <td>yolo26m-seg.fp16</td>
      <td>FP16</td>
      <td>1×3×640×640</td>
      <td>480.4</td>
      <td>99.8796</td>
      <td>10.01 FPS</td>
    </tr>
    <tr>
      <td>yolo26m-sem.fp16</td>
      <td>FP16</td>
      <td>1×3×512×1024</td>
      <td>155.1</td>
      <td>96.2011</td>
      <td>10.39 FPS</td>
    </tr>
    <tr>
      <td>yolo26m.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>2423.1</td>
      <td>49.4036</td>
      <td>20.24 FPS</td>
    </tr>
    <tr>
      <td>yolo26n-depth.fp16</td>
      <td>FP16</td>
      <td>1×3×768×768</td>
      <td>282.8</td>
      <td>40.3441</td>
      <td>24.79 FPS</td>
    </tr>
    <tr>
      <td>yolo26n-seg.fp16</td>
      <td>FP16</td>
      <td>1×3×640×640</td>
      <td>338.1</td>
      <td>20.1214</td>
      <td>49.70 FPS</td>
    </tr>
    <tr>
      <td>yolo26n-sem.fp16</td>
      <td>FP16</td>
      <td>1×3×512×1024</td>
      <td>103.1</td>
      <td>35.2883</td>
      <td>28.34 FPS</td>
    </tr>
    <tr>
      <td>yolo26n.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>2026.1</td>
      <td>15.6047</td>
      <td>64.08 FPS</td>
    </tr>
    <tr>
      <td>yolo26s-depth.fp16</td>
      <td>FP16</td>
      <td>1×3×768×768</td>
      <td>319.9</td>
      <td>58.2261</td>
      <td>17.17 FPS</td>
    </tr>
    <tr>
      <td>yolo26s-seg.fp16</td>
      <td>FP16</td>
      <td>1×3×640×640</td>
      <td>376.5</td>
      <td>39.0918</td>
      <td>25.58 FPS</td>
    </tr>
    <tr>
      <td>yolo26s-sem.fp16</td>
      <td>FP16</td>
      <td>1×3×512×1024</td>
      <td>118.5</td>
      <td>49.8083</td>
      <td>20.08 FPS</td>
    </tr>
    <tr>
      <td>yolo26s.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>2105.5</td>
      <td>24.8169</td>
      <td>40.30 FPS</td>
    </tr>
    <tr>
      <td>yoloe-v8s-seg.dynq</td>
      <td>INT8 动态</td>
      <td>1×3×640×640（2 个）</td>
      <td>299.2</td>
      <td>477.1767</td>
      <td>2.10 FPS</td>
    </tr>
    <tr>
      <td>yoloe26n_text_sim.fp16</td>
      <td>FP16</td>
      <td>1×77</td>
      <td>814.0</td>
      <td>12.6128</td>
      <td>79.28 次/秒</td>
    </tr>
    <tr>
      <td>yoloe26n_vp_det_sim.fp16</td>
      <td>FP16</td>
      <td>1×3×640×640（2 个）</td>
      <td>175.9</td>
      <td>20.0038</td>
      <td>49.99 FPS</td>
    </tr>
    <tr>
      <td>yoloe26n_vpe_sim.fp16</td>
      <td>FP16</td>
      <td>—</td>
      <td>—</td>
      <td>—</td>
      <td>—</td>
    </tr>
    <tr>
      <td>yolop-288-512-sim.q</td>
      <td>INT8 静态</td>
      <td>1×3×288×512</td>
      <td>1279.3</td>
      <td>37.6038</td>
      <td>26.59 FPS</td>
    </tr>
    <tr>
      <td>yolopv2_288x512_sim.q</td>
      <td>INT8 静态</td>
      <td>1×3×288×512</td>
      <td>1431.2</td>
      <td>38.8652</td>
      <td>25.73 FPS</td>
    </tr>
    <tr>
      <td>yolov5_gesture.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>457.3</td>
      <td>13.3798</td>
      <td>74.74 FPS</td>
    </tr>
    <tr>
      <td>yolov5n-face_cut.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>851.7</td>
      <td>17.891</td>
      <td>55.89 FPS</td>
    </tr>
    <tr>
      <td>yolov5n.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>691.1</td>
      <td>10.186</td>
      <td>98.17 FPS</td>
    </tr>
    <tr>
      <td>yolov5s.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>699.7</td>
      <td>16.5656</td>
      <td>60.37 FPS</td>
    </tr>
    <tr>
      <td>yolov8_fire.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>555.4</td>
      <td>16.53</td>
      <td>60.50 FPS</td>
    </tr>
    <tr>
      <td>yolov8m-pose.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>967.4</td>
      <td>34.8746</td>
      <td>28.67 FPS</td>
    </tr>
    <tr>
      <td>yolov8m-seg.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>986.5</td>
      <td>39.7526</td>
      <td>25.16 FPS</td>
    </tr>
    <tr>
      <td>yolov8m.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>862.9</td>
      <td>33.0445</td>
      <td>30.26 FPS</td>
    </tr>
    <tr>
      <td>yolov8m_no_dfl.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>852.8</td>
      <td>32.0549</td>
      <td>31.20 FPS</td>
    </tr>
    <tr>
      <td>yolov8n-pose.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>694.3</td>
      <td>11.2655</td>
      <td>88.77 FPS</td>
    </tr>
    <tr>
      <td>yolov8n-seg.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>705.6</td>
      <td>11.7536</td>
      <td>85.08 FPS</td>
    </tr>
    <tr>
      <td>yolov8n.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>595.1</td>
      <td>10.1112</td>
      <td>98.90 FPS</td>
    </tr>
    <tr>
      <td>yolov8n_no_dfl.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>584.8</td>
      <td>8.8482</td>
      <td>113.02 FPS</td>
    </tr>
    <tr>
      <td>yolov8s-pose.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>699.6</td>
      <td>18.8981</td>
      <td>52.92 FPS</td>
    </tr>
    <tr>
      <td>yolov8s-seg.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>717.4</td>
      <td>20.9103</td>
      <td>47.82 FPS</td>
    </tr>
    <tr>
      <td>yolov8s-worldv2.dynq</td>
      <td>INT8 动态</td>
      <td>1×3×640×640（2 个）</td>
      <td>335.2</td>
      <td>464.6273</td>
      <td>2.15 FPS</td>
    </tr>
    <tr>
      <td>yolov8s.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>602.3</td>
      <td>17.3293</td>
      <td>57.71 FPS</td>
    </tr>
    <tr>
      <td>yolov8s_no_dfl.q</td>
      <td>INT8 静态</td>
      <td>1×3×640×640</td>
      <td>593.3</td>
      <td>16.1365</td>
      <td>61.97 FPS</td>
    </tr>
    <tr>
      <td>yolov8x.fp16</td>
      <td>FP16</td>
      <td>1×3×960×960</td>
      <td>404.0</td>
      <td>279.9748</td>
      <td>3.57 FPS</td>
    </tr>
    <tr>
      <td>yolov8x.q</td>
      <td>INT8 静态</td>
      <td>1×3×960×960</td>
      <td>1173.9</td>
      <td>166.2525</td>
      <td>6.01 FPS</td>
    </tr>
  </tbody>
</table>


**语音识别** · 3 个模型

<table>
  <thead>
    <tr>
      <th>模型</th>
      <th>数据类型</th>
      <th>输入规格</th>
      <th>加载 (ms)</th>
      <th>推理 (ms)</th>
      <th>吞吐</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ctc-epoch-20-avg-1-chunk-16-left-128.q</td>
      <td>INT8 静态</td>
      <td>1×45×80（99 个）</td>
      <td>15557.0</td>
      <td>97.6418</td>
      <td>10.24 次/秒</td>
    </tr>
    <tr>
      <td>SenseVoice</td>
      <td>INT8 动态</td>
      <td>—</td>
      <td>—</td>
      <td>—</td>
      <td>—</td>
    </tr>
    <tr>
      <td>SenseVoice Optimized</td>
      <td>INT8 静态</td>
      <td>1×100×560（4 个）</td>
      <td>6715.1</td>
      <td>172.9706</td>
      <td>5.78 次/秒</td>
    </tr>
  </tbody>
</table>


**语音合成** · 7 个模型

<table>
  <thead>
    <tr>
      <th>模型</th>
      <th>数据类型</th>
      <th>输入规格</th>
      <th>加载 (ms)</th>
      <th>推理 (ms)</th>
      <th>吞吐</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>kokoro-v1.0-en.q</td>
      <td>INT8 静态</td>
      <td>1×40（3 个）</td>
      <td>3951.9</td>
      <td>4872.731</td>
      <td>0.21 次/秒</td>
    </tr>
    <tr>
      <td>kokoro-v1.1-zh.q</td>
      <td>INT8 静态</td>
      <td>1×40（3 个）</td>
      <td>4955.7</td>
      <td>4164.4512</td>
      <td>0.24 次/秒</td>
    </tr>
    <tr>
      <td>matcha-icefall-en_US-ljspeech · model-steps-3.q</td>
      <td>INT8 静态</td>
      <td>1×48（4 个）</td>
      <td>3979.7</td>
      <td>234.4978</td>
      <td>4.26 次/秒</td>
    </tr>
    <tr>
      <td>matcha-icefall-zh-baker · model-steps-3.q</td>
      <td>INT8 静态</td>
      <td>1×48（4 个）</td>
      <td>3982.4</td>
      <td>559.556</td>
      <td>1.79 次/秒</td>
    </tr>
    <tr>
      <td>matcha-icefall-zh-en · model-steps-3.q</td>
      <td>INT8 静态</td>
      <td>1×48（4 个）</td>
      <td>3971.4</td>
      <td>608.9446</td>
      <td>1.64 次/秒</td>
    </tr>
    <tr>
      <td>vocos-16khz-univ.q</td>
      <td>INT8 静态</td>
      <td>1×80×200</td>
      <td>137.1</td>
      <td>10.1505</td>
      <td>98.52 次/秒</td>
    </tr>
    <tr>
      <td>vocos-22khz-univ.q</td>
      <td>INT8 静态</td>
      <td>1×80×200</td>
      <td>137.7</td>
      <td>10.2597</td>
      <td>97.47 次/秒</td>
    </tr>
  </tbody>
</table>


**交付用例** · 2 个模型

<table>
  <thead>
    <tr>
      <th>模型</th>
      <th>数据类型</th>
      <th>输入规格</th>
      <th>加载 (ms)</th>
      <th>推理 (ms)</th>
      <th>吞吐</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>LAS2-M</td>
      <td>FP16</td>
      <td>1×3×288×384（2 个）</td>
      <td>470.1</td>
      <td>24.3001</td>
      <td>41.15 对/秒</td>
    </tr>
    <tr>
      <td>Laya 多语言</td>
      <td>INT8 静态</td>
      <td>2×96（5 个）</td>
      <td>3204.2</td>
      <td>259.19</td>
      <td>7.72 题/秒</td>
    </tr>
  </tbody>
</table>

## 获取与安装

Bianbu 用户可先按[软件栈总览](../overview.md#预装组件与版本发布时维护)检查系统包。复测本页数据时，优先核对 [AI Benchmark](../toolchain/ai-benchmark.md) 中的发布批次和测试配置。

如需单独使用 C/C++ 预编译包，以下以 RISC-V 64 位 Linux（glibc）上的 2.0.9 为例。在同一目录下载并解压，使用包内的库运行测试工具。

```bash
wget https://github.com/spacemit-com/onnxruntime/releases/download/2.0.9/spacemit-ort.riscv64.2.0.9.tar.gz
tar -xf spacemit-ort.riscv64.2.0.9.tar.gz
(
  ort_dir="$PWD/spacemit-ort.riscv64.2.0.9"
  export LD_LIBRARY_PATH="$ort_dir/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  "$ort_dir/bin/onnxruntime_perf_test" -h
)
```

如需单独使用 Python wheel，请选择上表支持的 Python 版本，确保已安装 `venv` 且包源可提供所需依赖。以下命令在独立虚拟环境中安装并列出可用的执行提供程序。

```bash
python3 -m venv .venv-ort
.venv-ort/bin/python -m pip install --index-url https://git.spacemit.com/api/v4/projects/33/packages/pypi/simple 'onnxruntime==1.32.0+spacemit.a0'
.venv-ort/bin/python -c "import onnxruntime as ort; print(ort.__version__, ort.get_available_providers())"
```
