---
name: openasr
description: Use OpenASR for local file or batch transcription, speaker diarization, subtitles, live dictation, ASR model selection, device calibration, Windows GPU plugins and local transcription API setup.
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
Keep audio local. Obtain consent before downloading a model, capability or
GPU runtime. Use the guide bundled with that executable for flags and output
fields. For a batch, device choice, calibration or a Windows plugin, read
`openasr skill devices` if listed by `openasr skill --help`. On older builds,
follow the topics they list. A Desktop version number cannot establish CLI
compatibility.

For a recording with multiple speakers, follow the diarization steps in the
executable's `openasr skill` guide. A request to distinguish speakers does
not itself approve downloads. Return the speaker-labelled result and retain
anonymous labels unless the user supplies verified identities.

For a repeat-guard warning with a source audio range, the optional
[local retry helper](scripts/retry_truncated.py) can generate alternative text
for review. From this Skill directory, use the matching PCM WAV and the same
model as the original request.

```sh
python3 scripts/retry_truncated.py original.json recording.wav \
  --model MODEL:QUANT --openasr /path/to/openasr --output-dir review
```

Keep the original transcript and verify proposed changes against the recording.
