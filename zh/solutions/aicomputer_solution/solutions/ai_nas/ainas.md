---
title: AI NAS 开发指南
sidebar_position: 1
---

# AI NAS 开发指南

**NAS**（Network Attached Storage，网络附加存储）通过网络提供文件共享、备份等服务。**AI NAS** 在此基础上增加了本地推理能力，可在设备上完成图像识别、视频分析、智能检索和多模态问答等任务。

## 核心能力

- **图像智能**：图片自动分类与标注、人脸识别与相册聚合、以图搜图、EXIF 元数据提取。
- **视频智能**：视频内容分析与场景切割、智能剪辑与摘要生成、实时视频流目标检测与告警。
- **文档智能**：OCR 文字识别、PDF/Office 文档解析、语义向量化与全文检索。
- **本地问答**：大语言模型部署、检索增强生成（RAG）、知识库管理、多轮对话与上下文记忆。
- **模型管理**：本地模型下载、版本切换、量化格式支持、CPU 推理后端配置。

## 平台支持情况

| 平台 & 系统          | 是否支持 |
| -------------------- | -------- |
| K1 Buildroot         | ✅ 支持 |
| K1 OpenHarmony       | ❌ 不支持 |
| K1 Bianbu LXQt/GNOME | ✅ 支持 |
| K3 Buildroot         | ✅ 支持 |
| K3 OpenHarmony       | ❌ 不支持 |
| K3 Bianbu LXQt/GNOME | ✅ 支持   |

## 技术架构

### 系统架构图

![系统架构图](../../../static/ainas-arch.png)

## 开发环境

| 开发环境 | 适用场景 | 核心优势 |
| --------- | --------- | --------- |
| Buildroot | 嵌入式固件、最小化系统镜像、轻量产品 | 镜像小、启动快、可控性高 |
| Debian | 功能验证、应用生态、高配产品 | APT/OMV/Docker 生态完整，开发便捷 |

### Buildroot 开发环境

基于 Buildroot 构建的 Linux SDK 适配 SpacemiT K 系列芯片，可用于开发驱动程序和应用。SDK 包含 OpenSBI、引导加载程序（U-Boot/UEFI）、Linux 内核、根文件系统和示例程序。

#### K1 Buildroot

[K1 Buildroot 开发资料](https://www.spacemit.com/community/document/info?lang=zh&nodepath=software/SDK/buildroot/k1_buildroot)

[K1 Buildroot 源码下载](https://www.spacemit.com/community/resources-download/SDK/K1/Buildroot)

#### K3 Buildroot

[K3 Buildroot 开发资料](https://www.spacemit.com/community/document/info?lang=zh&nodepath=software/SDK/buildroot/k3_buildroot)

[K3 Buildroot 源码下载](https://www.spacemit.com/community/resources-download/SDK/K3/Buildroot)

### Debian 开发环境

本节使用 Bianbu OS 搭建开发环境。Bianbu 基于 Ubuntu 社区源码构建，针对 RISC-V 架构进行了优化，提供以下三种系统镜像：

- **GNOME 桌面版本**：原生桌面版，预装 GNOME Shell 桌面环境、Chromium、LibreOffice、MPV 等应用。
- **LXQt 桌面版本**：采用轻量级 LXQt 桌面环境，适用于系统资源有限的设备。
- **Minimal 版本**：提供命令行界面的最小系统。

本节的 NAS 方案基于 Bianbu Minimal 版本开发。K1 使用的 Bianbu 2.0 基于 Ubuntu 24.04 构建，K3 使用的 Bianbu 4.0 基于 Ubuntu 26.04 构建。

Bianbu 和 Buildroot 开发环境共用板级支持包（BSP）的源码。

#### K1 Bianbu 镜像

[K1 Bianbu Minimal 镜像](https://spacemit.com/community/resources-download/Images%20Collects/K1/Bianbu)

#### K3 Bianbu 镜像

[K3 Bianbu Minimal 镜像](https://spacemit.com/community/resources-download/Images%20Collects/K3/Bianbu)

#### 定制镜像的根文件系统（RootFS）

[制作 Bianbu 根文件系统](https://spacemit.com/community/document/info?lang=zh&nodepath=software/SDK/bianbu/system_integration)

## 多媒体功能开发

SpacemiT 平台通过 V4L2 接口提供 VPU 硬件视频编解码能力。

- **解码格式**：H.264 / HEVC / VP8 / VP9 / MJPEG / MPEG-4
- **编码格式**：H.264 / HEVC / VP8 / VP9 / MJPEG

### FFmpeg 用户使用指南

[FFmpeg 用户使用指南](https://www.spacemit.com/community/document/info?lang=zh&nodepath=software/SDK/buildroot/k3_buildroot/media/ffmpeg_user_guide.md)

### GStreamer 用户使用指南

[GStreamer 用户使用指南](https://www.spacemit.com/community/document/info?lang=zh&nodepath=software/SDK/buildroot/k3_buildroot/media/gstreamer_user_guide.md)

## AI 功能开发

### AI 开发环境

#### Buildroot AI 开发环境

Buildroot 发布版本已集成 llama.cpp 和 spacemit-onnxruntime。

#### Bianbu AI 开发环境

安装 llama.cpp

```bash
sudo apt update
sudo apt install llama.cpp-tools-spacemit
```

安装 spacemit-onnxruntime

```bash
sudo apt-get update
sudo apt-get install -y spacemit-onnxruntime libopencv-dev python3-spacemit-ort python3-pillow python3-matplotlib python3-opencv
```

在板端 Python 中，先导入 `spacemit_ort` 注册执行后端，再检查可用列表。若仅显示 CPU，请先核对 Python 环境和软件包版本。实际模型的执行情况还需检查会话和推理日志。

```bash
python3 -c 'import onnxruntime as ort; import spacemit_ort; print(ort.get_available_providers())'
```

### AI 功能

开发者可参考 SpacemiT 的 [AI SDK 文档](https://www.spacemit.com/community/document/info?lang=zh&nodepath=ai/application_tools/ai-sdk.md)，实现以下 AI 功能。

#### 智能媒体库

- **图片识别**：分类、目标检测、人脸检测、人脸特征、情绪识别、姿态识别。
- **视频分析**：抽帧、目标检测、多目标跟踪、关键帧摘要。
- **相册能力**：人物聚类、场景标签、重复图片识别、自然语言检索。
- **媒体问答**：VLM 根据图片生成描述，支持“这张图里有什么”“找出有猫的照片”等查询。

#### 私有知识库与 RAG

- **文档接入**：PDF、TXT、Markdown、Office 文档、图片 OCR 后文本。
- **知识库组织**：按共享目录、用户、项目或标签创建知识库。
- **检索增强问答**：LLM SDK 的 `/api/chat` 接口支持传入 `kb_ids`，可对指定知识库进行 RAG 问答。
- **知识库管理**：LLM SDK 提供知识库创建、文件上传、向量化、进度查询、chunk 调试、删除等 API。
- **资产服务**：LLM SDK 的 Assets 接口可代理 MinIO 静态文件，并支持 Range 请求，适合文档、音频、图片预览。

#### 语音与会议中心

- **ASR**：音频文件转写，适合会议录音、家庭语音备忘、视频字幕生成。
- **TTS**：文本转语音，用于语音播报、无屏设备交互。
- **VAD**：语音活动检测，减少静音片段处理。
- **说话人分离与声纹识别**：说话人分离用于区分会议中不同发言人的语音片段，声纹识别可用于识别家庭成员。

#### 本地 AI 助理

- **本地聊天**：LLM SDK、llama-server 或 Ollama 提供 OpenAI 兼容或 REST API。
- **模型管理**：下载、取消下载、启动、停止、切换当前模型、查询服务状态。
- **会话管理**：创建会话、消息历史、重命名会话、删除会话。
- **多模态问答**：VLM 支持图像描述、视觉问答、多轮图文对话。
- **Agent 扩展**：将 NAS 的文件搜索、相册检索、备份任务、下载任务、系统诊断封装为工具。

## 存储方案设计

### 磁盘识别与设备模型

建议开发中不要直接持久化 `/dev/sda`、`/dev/nvme0n1`：

- 磁盘唯一标识：优先 WWN/serial，兼容 USB 桥接芯片缺失 serial 的情况。
- 分区标识：使用 PARTUUID。
- 文件系统标识：使用 UUID/LABEL。
- Web UI 展示：型号、序列号、容量、接口、温度、SMART 状态、所在阵列。

### RAID 选择

| 模式 | 最少盘数 | 容量 | 冗余 | 适用场景 |
| --- | ---: | --- | --- | --- |
| Single | 1 | 1 盘 | 无 | 入门、外置盘 |
| JBOD/Linear | 2 | 总和 | 无 | 容量优先，不建议存重要数据 |
| RAID0 | 2 | 总和 | 无 | 临时高速缓存 |
| RAID1 | 2 | 1 盘 | 1 盘 | 家用双盘 NAS 首选 |
| RAID5 | 3 | N-1 | 1 盘 | 多盘容量与冗余平衡 |
| RAID6 | 4 | N-2 | 2 盘 | 大容量盘、重建时间长的场景 |
| RAID10 | 4 | N/2 | 每组 1 盘 | 性能与恢复速度优先 |

建议：

- 新建 MD RAID 使用整块裸盘或标准 GPT 分区，保持所有成员盘容量一致。
- RAID 元数据使用 1.2，特殊启动分区场景再评估 1.0。
- RAID5/6 重建期间必须限制后台任务并提示性能下降。
- USB 连接的数据盘不建议组成生产 RAID。

### 文件系统选择

| 文件系统 | 优势 | 风险/限制 | 推荐用途 |
| --- | --- | --- | --- |
| ext4 | 稳定、恢复工具成熟、资源占用低 | 快照能力弱 | 默认通用数据盘 |
| xfs | 大文件与并发性能好 | 缩容困难 | 视频、备份、大文件 |
| btrfs | COW、快照、校验、压缩 | 运维复杂度高，RAID5/6 慎用 | 快照/轻量数据保护 |
| zfs | 数据完整性强、快照强 | 内核模块和内存要求高 | Debian 高配/插件路线 |

### 共享目录与权限

权限策略：

- Linux 层使用用户/组和 POSIX ACL。
- SMB 层启用 `vfs objects = acl_xattr recycle streams_xattr`。
- NFS 依赖 UID/GID 映射，不作为互联网暴露服务。
- 家目录共享单独启用，避免和公共共享混用。

### SMART 与健康监控

监控项：

- SMART overall-health。
- 温度、通电时间、重映射扇区、待映射扇区、不可校正错误。
- NVMe media errors、percentage used、critical warning。
- RAID 状态：clean/degraded/recovering/resync。
- 文件系统只读、挂载失败、I/O error。

告警分级：

- P0：阵列降级、双盘错误、文件系统只读。
- P1：SMART failed、坏扇区增长、温度过高。
- P2：容量超过 85%、单服务异常、备份失败。

## 网络方案设计

### 基础网络

- 默认 DHCP，Web UI 支持静态 IP。
- 支持 IPv4/IPv6 双栈，IPv6 默认不暴露管理接口到公网。
- mDNS 主机名：`nas-dev.local`。
- Windows 发现：wsdd2，减少 SMB1/NetBIOS 依赖。
- MTU 默认 1500，2.5G/10G 内网可选 Jumbo Frame，但必须全链路一致。

### 高级网络

- Bonding：active-backup 用于可靠性，802.3ad 需要交换机 LACP。
- VLAN：企业/实验室多网段隔离。
- 防火墙：默认只开放 Web、SSH、SMB、NFS、rsync、Docker 映射端口。
- 服务绑定：管理服务可限制监听 LAN 口，不监听 WAN/热点口。

### 性能调优

检查项：

```bash
ethtool eth0
ethtool -k eth0
ip -s link show eth0
ss -tulpn
```

可评估项：

- TCP 拥塞控制：`bbr` 或 `cubic`。
- 网卡 offload：GRO/GSO/TSO/RSS。
- Samba 参数：`server multi channel support`、`aio read/write size`、`socket options` 慎用。
- IRQ 绑核与 RPS/XPS：高吞吐平台再做。

## 性能测试

### AI 性能

- Vision：单帧推理耗时、FPS、CPU/TCM 占用、模型加载时间。
- ASR：RTF、转写准确率抽检、长音频稳定性。
- TTS：首包延迟、合成速度、音频质量抽检。
- LLM：prefill tokens/s、decode tokens/s、首 token 延迟、上下文长度、并发数。
- RAG：文档解析速度、向量化速度、召回准确性、问答延迟。
- 系统影响：SMB/NFS 吞吐下降比例、磁盘队列、温度、内存峰值。

### 存储基础测试

| ID | 用例 | 步骤 | 期望 |
| --- | --- | --- | --- |
| ST-001 | 磁盘识别 | 插入 SATA/NVMe/USB 盘，执行 `lsblk -J`, `blkid` | 型号、容量、序列号、接口正确 |
| ST-002 | 分区格式化 | GPT 新建分区，格式化 ext4/xfs/btrfs | 成功挂载到 `/srv/poolX` |
| ST-003 | UUID 挂载 | 重启 3 次，交换插盘顺序 | 挂载路径稳定 |
| ST-004 | 热插拔 | USB 盘插拔 20 次 | 无 kernel panic，UI 状态刷新 |
| ST-005 | 文件系统满盘 | 写入至 95%/100% | 告警触发，服务不崩溃 |
| ST-006 | 掉电恢复 | 写入中断电，重启 fsck/mount | 数据盘可恢复或明确进入维护态 |

### RAID 测试

| ID | 用例 | 步骤 | 期望 |
| --- | --- | --- | --- |
| RD-001 | RAID1 创建 | 两盘创建 RAID1，格式化挂载 | `/proc/mdstat` clean |
| RD-002 | RAID5 创建 | 三盘创建 RAID5 | 同步完成后状态 clean |
| RD-003 | 降级读写 | RAID1/5 拔一盘，继续 SMB 写入 | 服务可用，告警 P0 |
| RD-004 | 替换重建 | 插入新盘执行 recover | 重建完成，数据校验通过 |
| RD-005 | 重启组装 | RAID 创建后重启 | mdadm 自动 assemble |
| RD-006 | 异盘导入 | 其他 Linux 创建阵列后迁入 | 能识别并挂载，UI 提示导入 |

常用命令：

```bash
cat /proc/mdstat
mdadm --detail /dev/md0
mdadm --examine /dev/sdX
```

### SMART 测试

| ID | 用例 | 步骤 | 期望 |
| --- | --- | --- | --- |
| SM-001 | SMART 读取 | `smartctl -a /dev/sdX` | 能解析健康状态和温度 |
| SM-002 | 短测 | `smartctl -t short /dev/sdX` | 任务可启动，结果可查询 |
| SM-003 | NVMe 健康 | `smartctl -a /dev/nvme0` | critical warning 等字段正确 |
| SM-004 | 告警模拟 | 使用测试盘或 mock 输出坏扇区 | UI/邮件/日志告警 |

### 本地 I/O 性能测试

NAS 存储性能测试建议按“块设备、文件系统、协议共享”三层拆开。块设备测试用于判断盘和控制器上限；文件系统测试用于验证 ext4/xfs/btrfs、RAID、缓存和挂载参数；SMB/NFS 测试用于验证最终用户体验。

以下命令使用 Bash。按测试项目检查工具，在对应主机上按需安装。`fio` 用于文件 I/O，`smartmontools` 提供 `smartctl`，`mdadm` 用于软件 RAID，`iperf3` 和 `ethtool` 用于网络测试，`smbclient` 和 `nfs-common` 用于共享访问。iozone、vdbench 和 netperf 需另行确认当前架构的可用版本。

```bash
command -v fio smartctl mdadm iperf3 ethtool smbclient mount.nfs
lsblk -o NAME,TYPE,SIZE,MODEL,TRAN,MOUNTPOINT,FSTYPE
df -hT
```

例如，仅做 fio 和 iperf3 测试时，可执行 `sudo apt install fio iperf3`。测试盘应独立于系统盘和业务数据。根据上面的设备列表输入整盘名称（如 `sdb`，不含 `/dev/`），再输入已挂载的测试卷路径（如 `/srv/pool1`）。

```bash
read -r -p '整盘名称：' dev
read -r -p '测试卷挂载点：' pool
lsblk -o NAME,SIZE,FSTYPE,MOUNTPOINTS "/dev/${dev:?}"
cat "/sys/block/$dev/queue/scheduler"
findmnt --mountpoint "${pool:?}"
df -hT "$pool"
```

核对设备、文件系统、挂载点和剩余空间后再继续。挂载失败或目标不符时停止。按每个作业的文件大小和并发数预留空间，例如 16 个 2 GiB 作业合计需要 32 GiB，另需为已有文件与报告留出空间。

```bash
unset test_dir
if [ -b "/dev/${dev:?}" ] && [ ! "${pool:?}" -ef / ] &&
   ! lsblk -nr -o MOUNTPOINTS "/dev/$dev" | grep -Fxq / &&
   lsblk -nr -o MAJ:MIN "/dev/$dev" | grep -Fxq "$(findmnt -nr -o MAJ:MIN --mountpoint "$pool")" &&
   mountpoint -q "$pool" && [ -w "$pool" ]; then
  test_dir=$(mktemp -d -- "$pool/nas-test.XXXXXXXX") &&
    printf '本次测试目录：%s\n' "$test_dir"
fi
```

该示例适用于 lsblk 可识别的独立测试盘及其挂载卷。若未输出新目录，请停止测试并检查挂载点和写权限。下文在同一终端使用 `$test_dir`，不要重复使用已有数据目录。每次重新挂载或切换终端后，重新执行检查。

记录项：

- 设备信息：磁盘型号、接口、文件系统、RAID 级别、挂载参数。
- 系统状态：CPU、内存、温度、I/O wait、RAID rebuild 状态。
- 性能指标：吞吐、IOPS、平均延迟、P95/P99/P99.9 延迟。
- 测试参数：块大小、队列深度、并发数、文件大小、direct I/O、运行时间。

#### dd 基础顺序读写

使用 `dd` 可快速检查文件系统的顺序读写性能。需要评估随机访问、并发吞吐或延迟分布时，请使用 fio、iozone 或 vdbench。

文件系统顺序写：

```bash
dd if=/dev/zero of="${test_dir:?}/dd_write.bin" bs=1M count=8192 \
  conv=fdatasync status=progress
```

文件系统顺序读（可能命中页缓存，不代表冷读性能）：

```bash
dd if="${test_dir:?}/dd_write.bin" of=/dev/null bs=4M status=progress
```

direct I/O 读写：

```bash
dd if=/dev/zero of="${test_dir:?}/dd_direct.bin" bs=1M count=8192 \
  oflag=direct status=progress

dd if="${test_dir:?}/dd_direct.bin" of=/dev/null bs=4M \
  iflag=direct status=progress
```

块设备只读参考测试：

```bash
dd if="/dev/${dev:?}" of=/dev/null bs=16M count=256 iflag=direct status=progress
```

注意：

- 不要对有数据的块设备执行 `of=/dev/sdX` 写入测试，除非明确是可销毁测试盘。
- 某些文件系统或设备对 `iflag=direct`/`oflag=direct` 支持不完整，不支持时请记录限制并单独报告缓冲读写结果，不要清空整机页缓存。
- 确认测试结束且无需保留数据后，仅清理本次创建的 `dd_write.bin` 和 `dd_direct.bin`。

#### fio 综合 I/O 测试

以下示例使用异步引擎 `libaio`。先执行 `fio --enghelp` 确认支持该引擎。随机读作业首次执行时可能创建测试文件。

顺序写：

```bash
fio --ioengine=libaio --name=seqwrite --filename=seq.bin --directory="${test_dir:?}" --rw=write --bs=1M \
  --size=8G --numjobs=1 --iodepth=16 --direct=1 --time_based=0 \
  --group_reporting --output-format=json --output=seqwrite.json
```

顺序读（先完成上一条顺序写，读取同一个 `seq.bin`）：

```bash
fio --ioengine=libaio --name=seqread --filename=seq.bin --readonly --allow_file_create=0 --directory="${test_dir:?}" --rw=read --bs=1M \
  --size=8G --numjobs=1 --iodepth=16 --direct=1 \
  --group_reporting --output-format=json --output=seqread.json
```

4K 随机读：

```bash
fio --ioengine=libaio --name=randread --directory="${test_dir:?}" --rw=randread --bs=4k \
  --size=4G --numjobs=4 --iodepth=32 --direct=1 --runtime=300 \
  --time_based --group_reporting --output-format=json \
  --output=randread.json
```

4K 随机写：

```bash
fio --ioengine=libaio --name=randwrite --directory="${test_dir:?}" --rw=randwrite --bs=4k \
  --size=4G --numjobs=4 --iodepth=32 --direct=1 --runtime=300 \
  --time_based --group_reporting --output-format=json \
  --output=randwrite.json
```

4K 随机混合读写：

```bash
fio --ioengine=libaio --name=randrw --directory="${test_dir:?}" --rw=randrw --rwmixread=70 \
  --bs=4k --size=4G --numjobs=4 --iodepth=32 --direct=1 \
  --runtime=300 --time_based --group_reporting --output-format=json \
  --output=randrw.json
```

多文件多客户端模拟：

```bash
fio --ioengine=libaio --name=multiuser --directory="${test_dir:?}" --rw=randrw --rwmixread=80 \
  --bs=64k --size=2G --numjobs=16 --iodepth=8 --direct=1 \
  --runtime=600 --time_based --group_reporting \
  --output-format=json --output=multiuser.json
```

延迟优先测试：

```bash
fio --ioengine=libaio --name=latency --directory="${test_dir:?}" --rw=randread --bs=4k \
  --size=4G --numjobs=1 --iodepth=1 --direct=1 --runtime=300 \
  --time_based --group_reporting --output-format=json \
  --output=latency.json
```

块设备测试示例：

```bash
# 只读测试可直接使用块设备
fio --ioengine=libaio --name=devread --filename="/dev/${dev:?}" --rw=read --bs=1M \
  --iodepth=32 --direct=1 --runtime=120 --time_based \
  --group_reporting --readonly --output-format=json --output=devread.json
```

注意：

- 对块设备做写入测试会破坏数据，必须只用于空盘或专用测试盘。
- 示例使用直接 I/O。测试缓冲 I/O 时，请注明数据集大小和缓存状态。
- 建议保留 JSON 输出，后续可自动提取 `bw_bytes`、`iops`、`lat_ns.percentile`。

#### iozone 文件系统测试

iozone 适合做文件系统矩阵测试，覆盖 write/rewrite/read/reread/random read/random write，并能生成二维结果表。

自动模式：

```bash
iozone -a -i 0 -i 1 -i 2 -s 8G -r 4k -r 64k -r 1M \
  -f "${test_dir:?}/iozone.test" \
  -Rb "${test_dir:?}/iozone_result.xls"
```

direct I/O 模式：

```bash
iozone -a -I -i 0 -i 1 -i 2 -s 8G -r 4k -r 64k -r 1M \
  -f "${test_dir:?}/iozone_direct.test" \
  -Rb "${test_dir:?}/iozone_direct_result.xls"
```

多线程吞吐：

```bash
iozone -t 8 -i 0 -i 1 -i 2 -s 2G -r 1M \
  -F "${test_dir:?}/ioz1" "${test_dir:?}/ioz2" "${test_dir:?}/ioz3" "${test_dir:?}/ioz4" \
     "${test_dir:?}/ioz5" "${test_dir:?}/ioz6" "${test_dir:?}/ioz7" "${test_dir:?}/ioz8"
```

关注指标：

- 初次 write 与 rewrite 的差距，用于判断缓存和覆盖写性能。
- read 与 reread 的差距，用于判断 page cache 影响。
- random read/write 在 4K/64K 下的 IOPS 和延迟表现。

#### vdbench 企业级压力测试

vdbench 适合做长时间、可重复、可描述的存储压力测试，常用于 RAID、文件系统、NAS 协议和多工作负载混合测试。

以下为配置文件模板。将 `/dev/nvme0n1` 替换为已确认的测试盘，将 `/srv/pool1/test` 替换为上一步输出的独占目录绝对路径。配置文件不会自动读取 Shell 变量。

块设备只读配置 `vdbench_block_read.conf`：

```text
sd=sd1,lun=/dev/nvme0n1,openflags=o_direct
wd=wd1,sd=sd1,xfersize=1m,rdpct=100,seekpct=0
rd=rd1,wd=wd1,iorate=max,elapsed=300,interval=1
```

文件系统顺序写配置 `vdbench_fs_write.conf`：

```text
fsd=fsd1,anchor=/srv/pool1/test/vdbench,depth=2,width=4,files=64,size=256m
fwd=fwd1,fsd=fsd1,operation=write,xfersize=1m,fileio=sequential,fileselect=random,threads=8
rd=rd1,fwd=fwd1,fwdrate=max,elapsed=300,interval=1
```

文件系统混合读写配置 `vdbench_fs_mix.conf`：

```text
fsd=fsd1,anchor=/srv/pool1/test/vdbench,depth=2,width=8,files=128,size=128m
fwd=fwd1,fsd=fsd1,operation=read,xfersize=64k,fileio=random,fileselect=random,threads=8
fwd=fwd2,fsd=fsd1,operation=write,xfersize=64k,fileio=random,fileselect=random,threads=4
rd=rd1,fwd=(fwd1 fwd2),fwdrate=max,elapsed=1800,interval=5
```

执行：

```bash
vdbench -f vdbench_fs_mix.conf -o "${test_dir:?}/vdbench_out"
```

注意：

- vdbench 需要 Java 运行环境。
- 块设备写入同样会破坏数据，量产测试优先使用文件系统模式。
- 长稳测试建议至少 1-24 小时，配合温度、SMART、RAID、dmesg 监控。

### 网络吞吐测试

NAS 网络测试建议覆盖 TCP 吞吐、UDP 丢包/抖动、请求响应延迟、多连接并发、长时间稳定性和协议栈 CPU 占用。测试前确认链路速率、双工、MTU 和 offload 状态：

```bash
ip -br addr
read -r -p '测试网卡名（如 end0）：' iface
ip -s link show "${iface:?}"
ethtool "$iface"
ethtool -k "$iface"
ss -tulpn
```

以下网络和共享测试分别在 NAS 与客户端执行。在每个 Linux 客户端终端先输入 NAS 的实际 IPv4 地址，并用 `ip route get` 确认出口网卡。

```bash
read -r -p 'NAS IPv4 地址：' NAS_IP
ip route get "${NAS_IP:?}"
```

#### iperf3 测试方法

iperf3 适合 TCP/UDP 吞吐、反向、双向和多流测试，是 NAS 网络验收首选工具。

服务端：

```bash
iperf3 -s
```

客户端上行：

```bash
iperf3 -c "${NAS_IP:?}" -t 60 -P 4 -J > iperf_upload.json
```

客户端下行，即 NAS 到客户端：

```bash
iperf3 -c "${NAS_IP:?}" -t 60 -P 4 -R -J > iperf_download.json
```

双向同时收发：

```bash
iperf3 -c "${NAS_IP:?}" -t 60 -P 4 --bidir -J > iperf_bidir.json
```

单连接 TCP 基线：

```bash
iperf3 -c "${NAS_IP:?}" -t 60 -P 1 -J > iperf_tcp_p1.json
```

多连接 TCP：

```bash
iperf3 -c "${NAS_IP:?}" -t 60 -P 8 -J > iperf_tcp_p8.json
```

UDP 抖动/丢包：

```bash
iperf3 -c "${NAS_IP:?}" -u -b 900M -t 60 -J > iperf_udp.json
```

UDP 阶梯压测：

```bash
for rate in 100M 300M 600M 900M; do
  iperf3 -c "${NAS_IP:?}" -u -b $rate -t 60 -J > iperf_udp_${rate}.json
done
```

长时间稳定性：

```bash
iperf3 -c "${NAS_IP:?}" -t 3600 -P 4 -J > iperf_1h.json
```

MTU/Jumbo Frame 对比：

```bash
iperf3 -c "${NAS_IP:?}" -t 60 -P 4 -J > iperf_mtu1500.json
```

仅在独立测试网络中进行。先确认 NAS、客户端及交换机均使用 MTU 1500，再运行上面的基线测试。记录原配置，通过本地控制台将全链路调整到 MTU 9000 后，再执行下列测试。不要通过正在使用的 SSH 管理链路修改 MTU。测试结束后恢复原设置并验证连通性。

```bash
iperf3 -c "${NAS_IP:?}" -t 60 -P 4 -J > iperf_mtu9000.json
```

#### netperf 测试方法

netperf 适合补充 TCP/UDP 吞吐和请求响应类测试，尤其是 `TCP_RR` 可用于观察小包请求/响应延迟。

NAS 端启动服务：

```bash
netserver -D -p 12865
```

TCP 上行，即客户端到 NAS：

```bash
netperf -H "${NAS_IP:?}" -p 12865 -l 60 -t TCP_STREAM -- -m 64K
```

TCP 下行，即 NAS 到客户端：

```bash
netperf -H "${NAS_IP:?}" -p 12865 -l 60 -t TCP_MAERTS -- -m 64K
```

TCP 请求响应延迟：

```bash
netperf -H "${NAS_IP:?}" -p 12865 -l 60 -t TCP_RR -- -r 1,1
netperf -H "${NAS_IP:?}" -p 12865 -l 60 -t TCP_RR -- -r 64K,64K
```

UDP 吞吐：

```bash
netperf -H "${NAS_IP:?}" -p 12865 -l 60 -t UDP_STREAM -- -m 1472
```

多进程并发：

```bash
for i in 1 2 3 4 5 6 7 8; do
  netperf -H "${NAS_IP:?}" -p 12865 -l 60 -t TCP_STREAM -- -m 64K > netperf_$i.log &
done
wait
```

结果关注：

- `Throughput`：吞吐能力。
- `Trans/s`：请求响应事务数，适合小包 RPC/元数据场景。
- CPU 占用和软中断：`mpstat`, `top`, `/proc/interrupts`。

#### 网络测试组合建议

| 测试目标 | 工具 | 推荐命令 |
| --- | --- | --- |
| 单连接 TCP 基线 | iperf3 | `iperf3 -c "${NAS_IP:?}" -t 60 -P 1 -J` |
| 多连接吞吐 | iperf3 | `iperf3 -c "${NAS_IP:?}" -t 60 -P 4 -J` |
| 下行吞吐 | iperf3 | `iperf3 -c "${NAS_IP:?}" -R -P 4 -J` |
| 双向吞吐 | iperf3 | `iperf3 -c "${NAS_IP:?}" --bidir -P 4 -J` |
| UDP 丢包/抖动 | iperf3 | `iperf3 -c "${NAS_IP:?}" -u -b 900M -J` |
| 小包请求响应 | netperf | `netperf -H "${NAS_IP:?}" -t TCP_RR -- -r 1,1` |
| NAS 发包能力 | netperf | `netperf -H "${NAS_IP:?}" -t TCP_MAERTS` |
| 长稳 | iperf3/netperf | `-t 3600` 或 `-l 3600` |

验收建议：

- 1GbE：TCP 单向接近线速，长期测试无丢包/断流。
- 2.5GbE/10GbE：记录 CPU 软中断占用，确认瓶颈在网络、存储还是协议栈。
- Jumbo Frame：分别测试 MTU 1500/9000，只有全链路稳定才允许默认开启。
- 网络测试报告应记录：链路速率、MTU、客户端配置、交换机型号、测试方向、并发数、CPU 占用、丢包和重传。

### SMB/NFS 协议测试

**SMB（Linux 客户端）**：使用已授权的测试账户和独立测试共享。下例假设共享名为 `public`。按提示输入密码，在交互界面中执行 `ls` 查看文件，执行 `quit` 退出。

```bash
read -r -p 'SMB 用户名：' smb_user
smbclient -L "//${NAS_IP:?}" -U "${smb_user:?}"
smbclient "//$NAS_IP/public" -U "$smb_user"
```

如需验证读写，在空的测试共享中使用 `put` 上传测试文件，再用 `get` 下载到不同的本地文件名，对比两份文件。避免覆盖已有文件。

**SMB（Windows PowerShell）**：确认 Z 盘未使用，按提示输入账户和密码。

```powershell
$NasIP = Read-Host 'NAS IPv4 地址'
$SmbUser = Read-Host 'SMB 用户名'
net use Z: "\\$NasIP\public" * "/user:$SmbUser"
```

确认映射成功后，可使用 `robocopy C:\test Z:\test /E /MT:8` 将本地测试目录复制到空的测试目录。完成后执行 `net use Z: /delete` 断开本次映射。

**NFS（Linux 客户端）**：按实际配置替换导出路径。挂载失败时不要继续写入。确认测试共享至少有 4 GiB 可用空间，并检查当前账户的写权限。

```bash
nfs_dir=$(mktemp -d) &&
  sudo mount -t nfs4 "${NAS_IP:?}:/public" "$nfs_dir" &&
  findmnt --mountpoint "$nfs_dir" && df -hT "$nfs_dir"
```

```bash
if mountpoint -q "${nfs_dir:?}" && [ -w "$nfs_dir" ]; then
  nfs_file=$(mktemp "$nfs_dir/nas-write.XXXXXXXX") &&
    dd if=/dev/zero of="$nfs_file" bs=1M count=4096 conv=fdatasync
fi
```

记录结果后，核对并清理本次创建的测试文件。离开挂载目录后执行 `sudo umount "$nfs_dir"`，再用 `rmdir "$nfs_dir"` 删除空挂载点。

测试点：

- 多用户权限隔离。
- 大文件、海量小文件、中文文件名、长路径。
- macOS resource fork、Windows ACL、Linux uid/gid。
- 断网恢复、NAS 重启后客户端重连。

### 稳定性与压力

| ID | 用例 | 持续时间 | 关注点 |
| --- | ---: | ---: | --- |
| STB-001 | SMB 连续读写 | 24h | 吞吐波动、内存泄漏 |
| STB-002 | RAID 重建 + SMB 写入 | 至重建完成 | 重建速度、服务可用 |
| STB-003 | Docker 应用 + 文件共享并发 | 24h | I/O 争用、端口冲突 |
| STB-004 | 断电/重启循环 | 100 次 | 自动挂载、服务恢复 |
| STB-005 | 多客户端并发 | 8/16/32 客户端 | 连接数、锁冲突 |

## 模型移植

### inswapper移植示例

本节介绍如何在 Bianbu 4.0 的 AI SDK 中集成 InsightFace 的人脸替换模型 `inswapper_128.onnx`。

实现内容包括：

- 人脸检测：det_10g.onnx
- 人脸特征提取：w600k_r50.onnx
- 换脸生成：inswapper_128.onnx
- embedding 映射矩阵：inswapper_128.emap.bin
- XSlim INT8 量化检测/识别模型
- 使用 SpaceMITExecutionProvider 运行验证

下载 AI SDK

```bash
git clone --recurse-submodules https://github.com/spacemit-com/ai-sdk.git
```

核对 `ai-sdk/vision/examples/CMakeLists.txt`。若尚未注册该示例，在对应位置添加下列 CMake 语句，已有时不要重复添加。

```cmake
add_model_example(inswapper inswapper)
```

`inswapper` 目录结构：

```text
vision/examples/inswapper/
├── README.md
├── config/
│   ├── inswapper.yaml
│   └── inswapper_xslim_int8_spacemit.yaml
├── cpp/
│   └── inswapper.cpp
└── scripts/
    ├── download_models.sh
    ├── prepare_xslim_calib.py
    └── xslim_quantize.py
```

从克隆仓库的父目录进入项目并下载模型。下文的量化、构建和验证均在 `ai-sdk` 根目录执行。

```bash
cd ai-sdk
bash vision/examples/inswapper/scripts/download_models.sh
```

默认 FP32 配置

vision/examples/inswapper/config/inswapper.yaml

```yaml
det_model_path: ~/.cache/models/vision/inswapper/buffalo_l/det_10g.onnx
rec_model_path: ~/.cache/models/vision/inswapper/buffalo_l/w600k_r50.onnx
swap_model_path: ~/.cache/models/vision/inswapper/inswapper_128.onnx
emap_path: ~/.cache/models/vision/inswapper/inswapper_128.emap.bin
test_image: ~/.cache/assets/inswapper/t1.jpg
output_path: inswapper_result.jpg
det_size: [640, 640]
source_index: 2
target_index: -1
default_params:
  det_threshold: 0.5
  nms_threshold: 0.4
  num_threads: 4
  providers:
    - CPUExecutionProvider
```

XSlim INT8 量化

准备校准数据

```bash
python3 vision/examples/inswapper/scripts/prepare_xslim_calib.py
```

生成 XSlim JSON 配置

```bash
python3 vision/examples/inswapper/scripts/xslim_quantize.py
```

执行量化

```bash
python3 -m xslim -c models/inswapper/xslim_quant/det_10g.xslim.int8.json
python3 -m xslim -c models/inswapper/xslim_quant/w600k_r50.xslim.int8.json
```

XSlim + SpacemiT EP 配置

```yaml
# InsightFace INSwapper demo with XSlim INT8 detector/recognizer and SpaceMIT EP.
det_model_path: ~/.cache/models/vision/inswapper/xslim_quant/det_10g.xslim.int8.onnx
rec_model_path: ~/.cache/models/vision/inswapper/xslim_quant/w600k_r50.xslim.int8.onnx
swap_model_path: ~/.cache/models/vision/inswapper/inswapper_128.onnx
emap_path: ~/.cache/models/vision/inswapper/inswapper_128.emap.bin
test_image: ~/.cache/assets/inswapper/t1.jpg
output_path: inswapper_result_xslim_spacemit.jpg
det_size: [640, 640]
source_index: 2
target_index: -1
default_params:
  det_threshold: 0.5
  nms_threshold: 0.4
  num_threads: 4
  det_provider: CPUExecutionProvider
  rec_provider: SpaceMITExecutionProvider
  swap_provider: SpaceMITExecutionProvider
  providers:
    - SpaceMITExecutionProvider
```

构建

```bash
./build/build.sh package vision
```

CPU FP32验证

```bash
source build/envsetup.sh
inswapper vision/examples/inswapper/config/inswapper.yaml \
  --output ./inswapper_result.jpg
```

XSlim INT8 + SpacemiT EP 验证

```bash
source build/envsetup.sh
inswapper vision/examples/inswapper/config/inswapper_xslim_int8_spacemit.yaml \
  --output ./inswapper_result_xslim_spacemit.jpg
```

## 第三方应用移植

### Jellyfin 移植示例

Jellyfin 是开源媒体服务器，支持多用户从不同设备访问电影、音乐、图书和照片。下文以 Jellyfin v10.11.11 为例，介绍在 Bianbu 4.0 上移植 RISC-V 版本的流程。

以下为移植准备和部署检查示例。SkiaSharp 原生库的编译、前端构建、服务端发布及 systemd 单元创建取决于目标镜像。仅克隆仓库不能生成可运行服务。

创建独立工作目录，并从发布方下载目标架构的 .NET SDK。解压前请核实发行来源、架构和发布方提供的校验值。

```bash
workdir=$(mktemp -d "$HOME/jellyfin-build.XXXXXXXX") && cd "$workdir"
wget https://github.com/dkurt/dotnet_riscv/releases/download/v9.0.100/dotnet-sdk-9.0.100-linux-riscv64-gcc-ubuntu-24.04.tar.gz
```

确认压缩包无误后，解压到用户可写的工作目录。

```bash
mkdir -p "${workdir:?}/dotnet" &&
  tar -xzf dotnet-sdk-9.0.100-linux-riscv64-gcc-ubuntu-24.04.tar.gz -C "$workdir/dotnet"
export DOTNET_ROOT="$workdir/dotnet"
export PATH="$DOTNET_ROOT:$PATH"
dotnet --info
```

准备 SkiaSharp。在子 Shell 中切换到 Skia 目录，以免改变后续命令的工作目录。

```bash
git clone --depth 1 -b v3.116.1 https://github.com/mono/SkiaSharp.git
git -C SkiaSharp submodule update --init --recursive
(cd SkiaSharp/externals/skia && python3 tools/git-sync-deps)
```

[SkiaSharp 编译参考](https://github.com/mono/SkiaSharp/blob/main/documentation/dev/building-linux.md)

在同一工作目录分别克隆指定版本的前端和服务端。

```bash
git clone --branch v10.11.11 --depth 1 https://github.com/jellyfin/jellyfin-web.git
git clone --branch v10.11.11 --depth 1 https://github.com/jellyfin/jellyfin.git
git -C jellyfin-web describe --tags --exact-match
git -C jellyfin describe --tags --exact-match
```

按对应版本的构建说明生成 Web 静态文件和服务端发布产物。部署前核对 Web 目录中的 `index.html`、程序目录中的 `jellyfin.dll`、RISC-V 原生库和 .NET 运行时。先备份现有部署，使用独立的版本目录验证新产物，保留原目录以便回滚。Docker 部署直接参照下节准备构建上下文。

对于原生部署，请先安装并检查 `jellyfin.service`，确认启动命令、服务账户及程序目录指向已验证的产物。仅在单元已配置且可用时启动。

```bash
systemctl cat jellyfin.service
```

```bash
sudo systemctl start jellyfin.service
systemctl status jellyfin.service --no-pager
```

构建 Docker 镜像

目录结构

```text
/opt/jellyfin/docker/
├── Dockerfile
├── .dockerignore
├── dotnet/          # .NET 9 运行时（shared/ + host/ + dotnet 二进制）
├── bin/             # Jellyfin server 程序
└── web/             # Jellyfin web 前端
```

Dockerfile

```dockerfile
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive

# 基础运行时依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    libicu74 \
    libssl3 \
    libfontconfig1 \
    libfreetype6 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# 创建运行用户
RUN groupadd -r jellyfin && useradd -r -g jellyfin -s /bin/false jellyfin

# 复制 .NET 9 运行时（仅 shared/host，排除 sdk/packs/templates）
COPY dotnet/shared /opt/dotnet/shared
COPY dotnet/host /opt/dotnet/host
COPY dotnet/dotnet /opt/dotnet/dotnet

# 复制 Jellyfin 程序和 Web
COPY bin/ /opt/jellyfin/bin/
COPY web/ /opt/jellyfin/web/

# 创建数据目录并设置权限
RUN mkdir -p \
    /var/lib/jellyfin \
    /var/cache/jellyfin \
    /var/log/jellyfin \
    /etc/jellyfin \
    && chown -R jellyfin:jellyfin \
    /var/lib/jellyfin \
    /var/cache/jellyfin \
    /var/log/jellyfin \
    /etc/jellyfin \
    /opt/jellyfin \
    /opt/dotnet

ENV DOTNET_ROOT=/opt/dotnet
ENV DOTNET_CLI_TELEMETRY_OPTOUT=1
ENV DOTNET_NOLOGO=1
ENV ASPNETCORE_URLS=http://+:8096

EXPOSE 8096

VOLUME ["/var/lib/jellyfin", "/var/cache/jellyfin", "/var/log/jellyfin", "/etc/jellyfin"]

USER jellyfin

ENTRYPOINT ["/opt/dotnet/dotnet", "/opt/jellyfin/bin/jellyfin.dll", \
    "--datadir", "/var/lib/jellyfin", \
    "--cachedir", "/var/cache/jellyfin", \
    "--logdir", "/var/log/jellyfin", \
    "--configdir", "/etc/jellyfin", \
    "--webdir", "/opt/jellyfin/web"]
```

## 开源 NAS 系统

### OpenMediaVault

OpenMediaVault（简称 OMV）是一个基于 Debian Linux 的开源网络附加存储（NAS）系统，由 Volker Theile 开发和维护。专为家庭和小型办公环境设计的 NAS 操作系统，通过 Web 界面管理存储和网络服务。

[源码路径](https://github.com/openmediavault/openmediavault)

[Bianbu OMV 开发文档](https://gitee.com/bianbu/nas-docs)

![openmediavault 在 Bianbu 上的运行界面](../../../static/ainas-openmediavault.png)

### CasaOS

CasaOS 是由国内团队 IceWhale Technology（冰鲸科技） 开发的开源个人云系统，定位为比 OMV 更轻量、更易用的家庭云平台。

[源码路径](https://github.com/IceWhaleTech/CasaOS)

[CasaOS 开发文档](https://wiki.casaos.io/zh/contribute/development)

![CasaOS 在 Bianbu 上的运行界面](../../../static/ainas-casaos.png)

## 技术支持

- **官方文档**：<https://www.spacemit.com/community/document>
- **开发者社区**：<https://www.spacemit.com/community>
- **问题反馈**：通过社区论坛或 GitLab Issues 提交
