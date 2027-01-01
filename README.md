# OpenASR

[简体中文](README.zh-CN.md) · [Documentation](https://openasr.org/docs/) · [Releases](https://github.com/QuintinShaw/openasr/releases)

OpenASR turns speech into text locally through a CLI, an OpenAI-compatible HTTP API or a C library.

## Transcribe a file

Install with Homebrew on macOS or Linux, or download a binary from [GitHub Releases](https://github.com/QuintinShaw/openasr/releases/latest).

```sh
brew install quintinshaw/tap/openasr
openasr pull whisper-small
openasr transcribe recording.wav --model whisper-small --offline
```

`pull` downloads the model. Once installed, you can transcribe without a network connection. Add `-f srt` for subtitles.

The engine implements 16 model families. See the [catalog](https://openasr.org/models/) for available packs and their licenses. For live captions, speaker labels and API examples, see the [documentation](https://openasr.org/docs/).

## Development

[Build and contribute](.github/CONTRIBUTING.md) · [Architecture](docs/ARCHITECTURE.md) · [Security](.github/SECURITY.md) · [Apache-2.0](LICENSE) · [Acknowledgments](ACKNOWLEDGMENTS.md)
