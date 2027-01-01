# OpenASR

[English](README.md) · [使用文档](https://openasr.org/docs/) · [版本记录](https://github.com/QuintinShaw/openasr/releases)

OpenASR 在本地将语音转成文字，提供命令行工具、兼容 OpenAI 的 HTTP API 和 C 接口。

## 转写文件

macOS 和 Linux 可用 Homebrew 安装，也可从 [GitHub Releases](https://github.com/QuintinShaw/openasr/releases/latest) 下载预编译程序。

```sh
brew install quintinshaw/tap/openasr
openasr pull whisper-small
openasr transcribe recording.wav --model whisper-small --offline
```

`pull` 会下载模型。安装后即可断网转写。需要字幕时，在转写命令末尾加上 `-f srt`。

引擎已实现 16 个模型族。可下载的模型包和许可见[模型目录](https://openasr.org/models/)。实时字幕、说话人标注和 API 示例见[使用文档](https://openasr.org/docs/)。

## 开发

[构建与贡献](.github/CONTRIBUTING.md) · [架构](docs/ARCHITECTURE.md) · [安全](.github/SECURITY.md) · [Apache-2.0 许可](LICENSE) · [致谢](ACKNOWLEDGMENTS.md)
