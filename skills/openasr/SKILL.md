---
name: openasr
description: Transcribes audio and video, captures live dictation, and manages local speech-to-text models with the OpenASR CLI (`openasr`) and its local OpenAI-compatible HTTP API. Use when the user asks to transcribe an audio/video file or recording, generate subtitles (SRT/VTT), capture microphone or system-audio dictation, list/install/remove ASR models, or point an OpenAI SDK client at a local transcription endpoint. Local-first -- no cloud calls, no telemetry, no silent downloads.
license: Apache-2.0
---

# OpenASR

Resolve the executable in the same shell that will transcribe the recording.
On macOS/Linux use `command -v openasr`. In PowerShell use
`(Get-Command openasr -CommandType Application).Source`. Run that executable
with `--version`, then `skill` (PowerShell: `& $exe skill` for a path stored in `$exe`). Follow the guide printed by the binary. Check
the final `[openasr:skill] end <version>` line matches its reported version;
if output was clipped, capture stdout to a file and read the remainder.

If `skill` is an unknown command, that executable predates this workflow.
List the available installations with `which -a openasr` (macOS/Linux) or
`Get-Command openasr -CommandType Application -All` (PowerShell). Probe the
candidate paths with `--version` and `skill`, even when the version numbers
match. Use the working executable's absolute path for every subsequent call.
Report the shadowed path and version. Leave the user's PATH and other
installations alone.

If no compatible CLI is available, report the detected path and version
(or that the CLI is missing) and consult [installation](references/install.md).
Resume the original task after the executable passes the guide check.
Keep audio local. Obtain consent before downloading any model or capability.
