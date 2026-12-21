[English](README.md) | [简体中文](README.zh-CN.md)

<div align="center">

# OpenASR

**语音转文字,完全在你自己的设备上运行。**

[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![CI](https://github.com/QuintinShaw/openasr/actions/workflows/ci.yml/badge.svg)](https://github.com/QuintinShaw/openasr/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/QuintinShaw/openasr)](https://github.com/QuintinShaw/openasr/releases)
[![Downloads](https://img.shields.io/github/downloads/QuintinShaw/openasr/total)](https://github.com/QuintinShaw/openasr/releases)

[官网](https://openasr.org) · [文档](docs/DOCS_INDEX.md) · [License](LICENSE)

<img src="https://openasr.org/assets/openasr-desktop-preview-zh.gif" alt="OpenASR 桌面应用" width="720" />

<sub>v1 之前的早期阶段,正在活跃开发中。0.x 版本间的命令行参数、API 和包格式可能调整。</sub>

</div>

---

<div align="center">
<h3><a href="https://openasr.org/zh/download/">下载桌面应用</a></h3>
<p><strong>macOS</strong> (Apple Silicon) · <strong>Windows</strong> (x64, Windows 10+) · Linux 桌面版开发中</p>
</div>

不需要命令行,不需要配环境。安装应用,拖入音频文件,转写结果直接出来——默认全程本地运行。

> 本仓库是桌面应用背后的 Apache-2.0 开源核心:Rust 命令行工具 + 本地 OpenAI 兼容 HTTP API + ggml 推理引擎。桌面应用在同一个引擎之上套了原生图形界面,没有任何隐藏的网络通道。

---

## 它能做什么

- **音频转文字** — 单个文件或整个文件夹,输出纯文本、SRT/VTT 字幕,或带逐字时间戳的 JSON
- **实时听写** — 连上麦克风,边说边出字,流式部分结果实时刷新
- **系统音频捕获** — 会议、网课、播客——直接转写电脑正在播放的声音
- **说话人分离** — 自动标注"谁在说话"
- **翻译** — 转录的同时翻译成英文,一步到位
- **本地 API** — 兼容 OpenAI `/v1/audio/transcriptions`,现有 SDK 直接对接

## 为什么选 OpenASR

**隐私。** 默认本地模式下,音频留在你的设备上。远程算力仅在你显式配对并启用后可用,详见 [SECURITY.md](SECURITY.md#local-first-security-notes)。没有遥测、没有静默上传、没有静默联网回退。引擎要么给你一份真实的转写结果,要么明确告诉你哪里出了问题。

**广度。** 支持 Whisper、Qwen3-ASR、Parakeet、Cohere Transcribe、SenseVoice、FireRed、Dolphin、Moonshine、Granite Speech、Fun-ASR-Nano、MiMo-ASR、MOSS、X-ASR 等模型家族。按语言和工作负载选模型，通过同一运行时使用 CPU、Apple Metal 及可选 CUDA / Vulkan / ROCm（HIP）GPU 加速。

**开源。** 引擎代码 Apache-2.0。每个模型包的许可证以 registry 条目和 pack metadata 为准。每次模型下载都经过签名目录的完整性校验,装到本地的就是发布者打包的原件。

---

## 开发者入口

### CLI 快速上手

```bash
# 方式一: Homebrew (macOS / Linux)
brew install quintinshaw/tap/openasr

# 方式二: 一行安装脚本 (macOS / Linux)
curl -fsSL https://dl.openasr.org/install.sh | sh

# 方式三: 从 Releases 页面下载预编译二进制
# https://github.com/QuintinShaw/openasr/releases

# 优先使用已设默认模型或合适的已装模型。缺少的包会一起列出，确认后才下载。
openasr transcribe recording.wav

# 麦克风实时听写
openasr live

# SRT 字幕 + 说话人分离
openasr transcribe meeting.wav -f srt --diarize

# 把已有逐字稿对齐到音频（SRT/VTT/JSON）
openasr align recording.wav --transcript script.txt -f srt -o recording.srt
```

下载前可运行 `openasr recommend --language zh`，查看适合本机的模型和量化版本。安装模型后，运行 `openasr recommend --calibrate`，用内置录音测试可用设备和批处理并行数。详见[设备选择与批处理](docs/design/local-calibration.md)。

详细步骤见 [Quickstart](docs/QUICKSTART.md)，或运行 `openasr --help` 查看完整命令。

使用 Codex 或 Claude Code 时，可以[安装 OpenASR Skill](docs/AGENT_INTEGRATION.md#1-skill-cli-path)，然后让它转写本地录音，返回原文和对应时间。运行 `openasr skill` 可查看当前 CLI 自带的指南。

转写整目录可运行 `openasr transcribe clips/ -o transcripts/`。省略 `--jobs` 会采用本机策略，实测后也可以自行设定上限。内存限制和部分失败的处理见[文件批处理说明](docs/AGENT_INTEGRATION.md#local-file-batches)。

在 Windows x64 上，先用 `openasr backend status` 查看当前选择，再用 `openasr backend plan cuda`（或 `hip`、`vulkan`）检查设备是否匹配、还需下载多少。确认方案后才会安装。共享 DLL 仍需要对当前设备和驱动完成验证。详见 [GPU 安装说明](docs/AGENT_INTEGRATION.md#optional-windows-gpu-plugins)。

### 本地 API

```bash
openasr serve

curl http://127.0.0.1:8080/v1/audio/transcriptions \
  -F file=@audio.wav -F model=qwen3-asr-0.6b
```

转写与 OpenAI SDK 直接兼容（`base_url="http://127.0.0.1:8080/v1"`）。把已有逐字稿打轴是 OpenASR 原生命名：`POST /v1/audio/precise-timeline`（`file` + `transcript`），OpenAI 没有对应端点。离线原生请求默认串行；运维侧可设置 `--max-native-sessions-per-model N`，`N` 同时作为准入上限，并在符合条件的直连 GPU Cohere、Moonshine、Qwen、Whisper 任务中作为内部批处理宽度来源（上限 8）；CPU、调度器、adapter、实时、FireRed-AED 与 FireRed2 路径保持串行，翻译沿用离线策略。API Key 和 Agent 集成见 [Agent Integration](docs/AGENT_INTEGRATION.md)。

### Docker

每个 core release 会同步发布到
[Docker Hub](https://hub.docker.com/r/quintinshaw/openasr)(仅运行时二进制 +
model-registry 元数据;模型权重在运行时拉取到挂载在 `/data` 的卷)。镜像不含
`perf/` 下的 bench-suite 夹具与基线，容器里直接跑 `openasr bench-suite`
会找不到文件；基准请在 git 检出里跑。HTTP 服务 **不会**自动下载模型——先显式安装:

```bash
docker pull quintinshaw/openasr:latest
docker run --rm -v openasr-data:/data quintinshaw/openasr:latest pull whisper-small
docker run --rm -d --name openasr \
  -p 127.0.0.1:8080:8080 -v openasr-data:/data quintinshaw/openasr:latest \
  serve --addr 0.0.0.0:8080 --model whisper-small --tls-self-signed \
    --pairing-admin-token-file /data/pairing-admin-token
docker logs openasr
# pairing admin token: <token> (saved at /data/pairing-admin-token)

# NVIDIA GPU(需要 NVIDIA Container Toolkit; sm_75 / Turing 及以上)
docker stop openasr
docker pull quintinshaw/openasr:cuda-latest
docker run --rm -d --name openasr-cuda --gpus all \
  -p 127.0.0.1:8080:8080 -v openasr-data:/data quintinshaw/openasr:cuda-latest \
  serve --addr 0.0.0.0:8080 --model whisper-small --tls-self-signed \
    --pairing-admin-token-file /data/pairing-admin-token
```

默认命令在 `0.0.0.0:8080` 上启用 HTTPS（`--tls-self-signed`）和设备配对。配对完成前，未认证的 `/v1/*` 请求返回 401；`GET /health` 仍是存活探针。直连容器请用 `curl -k`，或钉住自签证书。

**Token。** 首次启动时，若未设置 `OPENASR_PAIRING_ADMIN_TOKEN`，服务会生成随机 token，以仅 owner 可读写的权限写入 `/data/pairing-admin-token`，并在首次生成时于 stdout 打印 `pairing admin token: … (saved at /data/…)`。之后启动复用该文件，不再打印明文。自带 token 用 `-e OPENASR_PAIRING_ADMIN_TOKEN=…`。把卷挂在 `/data`，生成的 token 和配对登记才能跨重启保留。

**客户端配对。** 桌面端把该服务加为远程，用管理员 token 批准。走 API：`POST /v1/pairing/requests` 提交设备名，再 `POST /v1/pairing/requests/{id}/approve`，请求头 `Authorization: Bearer <token>`。之后转写用签发的设备凭证，不要继续用管理员 token。

**接在会终止 TLS 的反代后面。** 覆盖命令、去掉 `--tls-self-signed`，并设置 `OPENASR_ALLOW_INSECURE_NON_LOOPBACK=1`。这个环境变量只豁免 TLS，且只该用在可信边界；设备配对仍然强制。不要在不可信网络上设置它。

```bash
docker run --rm -d --name openasr \
  -p 127.0.0.1:8080:8080 -v openasr-data:/data \
  -e OPENASR_ALLOW_INSECURE_NON_LOOPBACK=1 \
  quintinshaw/openasr:latest \
  serve --addr 0.0.0.0:8080 --model whisper-small --pairing-admin-token-file /data/pairing-admin-token
```

| 标签 | 平台 | 说明 |
| --- | --- | --- |
| `latest`、`<version>`、`sha-<short>` | `linux/amd64`、`linux/arm64` | CPU |
| `cuda-latest`、`cuda-<version>`、`cuda-sha-<short>` | `linux/amd64` | CUDA 13.2 runtime;看不到 GPU 时失败即停 |

Vulkan / ROCm / musl 变体只以 GitHub Release 压缩包形式提供(不做镜像)。本地
源码构建见 `Dockerfile` / `Dockerfile.cuda` 与 `compose.yaml`。更完整的标签、
组网与 compose 说明:
[openasr.org/docs/docker](https://openasr.org/docs/docker/)。

### 从源码构建

```bash
git clone --recurse-submodules https://github.com/QuintinShaw/openasr.git
cd openasr
cargo build --release -p openasr-cli
```

需要 Rust(`rust-toolchain.toml` 锁定版本)、CMake 和 C/C++ 工具链。完整环境搭建见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 模型

当前公开模型、支持语言与量化档位以 catalog 为准。在 [openasr.org/models](https://openasr.org/models/) 浏览，或在命令行里查看：

```bash
openasr search              # 浏览可用模型
openasr pull whisper-small    # 安装一个试试
```

性能基准数据见 [Performance](perf/PERFORMANCE.md)。

## 文档

| | |
|---|---|
| [文档索引](docs/DOCS_INDEX.md) | 所有文档的导航页 |
| [Quickstart](docs/QUICKSTART.md) | 三条命令完成第一次转写 |
| [FAQ](docs/FAQ.md) | 常见问题 |
| [已知限制](docs/KNOWN_LIMITATIONS.md) | 当前能做和暂时做不到的 |
| [路线图](docs/ROADMAP.md) | 接下来要做什么 |
| [架构](ARCHITECTURE.md) | crate 关系与转写流水线 |

## 参与贡献

欢迎贡献。分支命名、PR 清单等开发流程见 [CONTRIBUTING.md](CONTRIBUTING.md)（不需要 DCO 签名）。

## 许可证

[Apache License 2.0](LICENSE),详见 [NOTICE](NOTICE)。

ggml 推理后端为 MIT 许可。每个模型包的许可证以 registry 条目和 pack metadata 为准;可能包含 Apache-2.0、MIT、CC-BY、FunASR 或其他上游条款。这不是穷尽保证。致谢完整列表见 [ACKNOWLEDGMENTS.md](ACKNOWLEDGMENTS.md)。

## 商标与品牌

OpenASR 名称、Logo 与官方 App 图标由项目方保留。Apache-2.0 覆盖代码，不授予商标权。第三方产品可以使用 **“Powered by OpenASR”** 作为次要署名，但不得以 OpenASR 作为主产品名，也不得暗示官方授权、认证或合作。官方应用仅由项目运营方的开发者账号发布。

- [TRADEMARKS.md](TRADEMARKS.md) — 名称、标识与官方应用保留
- [BRANDING.md](BRANDING.md) — 产品标识实务清单
- [XCFRAMEWORK-DISTRIBUTION.md](XCFRAMEWORK-DISTRIBUTION.md) — 嵌入 SDK 的 iOS/macOS 应用分发说明

## 找到我们

OpenASR 还在早期，「早鸟营」微信群是离我们最近的地方——聊用法、反馈问题、第一时间拿到新版本。

<p align="center">
  <img src="https://openasr.org/assets/wechat-group.png" width="240" alt="OpenASR 早鸟营微信群二维码">
</p>

<sub>二维码每几天更新一次。如果扫码显示过期，来 [Issues](https://github.com/QuintinShaw/openasr/issues) 说一声，我们会尽快换新。</sub>
