# Cohere Transcribe 2

OpenASR uses one native GGML encoder-decoder for the two Cohere ASR v2
checkpoints. Both use a 16 kHz audio frontend and support verbatim
transcription in 14 languages. Omit `--language` to let the model choose the
language or pass a supported code such as `en` or `zh`. Auto mode produces text
without a language label.

| Upstream checkpoint | Parameters | Source revision |
| --- | --- | --- |
| [Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) | 2B | `48365bd792a8542f8a833ee468c261106a9dc80d` |
| [Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) | 450M | `5c711e69110b7a9759876fe2e1ad4d831ab7bdc8` |

## Install from the model catalog

These two model entries are currently **prerelease** (`release_public = false`):
the production signed catalog may not list them yet. Use a verified development
catalog that contains the entries, then check the exact quant before installing.
The catalog exposes `:q8` for `q8_0` (the recommended default), `:q4` for
`q4_k`, and `:fp16`. The Cohere v2 runtime requires CLI 0.2.1 or later.

For example, to install Nano Q8 and transcribe offline:

```sh
openasr show cohere-transcribe-2.0-nano --json
openasr pull cohere-transcribe-2.0-nano:q8
openasr transcribe recording.wav --model cohere-transcribe-2.0-nano:q8 --offline
```

The Full Q4_K download is 1.20 GB. Nano Q4_K uses mixed precision
and is 402 MB. Install either pack with its usual model name.

```sh
openasr pull cohere-transcribe-2.0:q4
openasr pull cohere-transcribe-2.0-nano:q4
```

If you downloaded an official pack from ModelScope, install the local file
against the same signed catalog. OpenASR checks the size and SHA-256 before
binding it to the model name.

```sh
openasr pull cohere-transcribe-2.0-nano:q4 --from ./cohere-transcribe-2.0-nano-q4_k.oasr
```

Use the standard transcription options such as `--hotword "New York"`,
`--word-timestamps=aligned` and `-f srt`. Word alignment and speaker labels
use the same capability packs as the other model families.

The installer verifies each pack and keeps it in the model store so a new CLI
process can reuse its content digest. If the entries are not present in the
catalog selected by the CLI, use the local checkpoint import flow below.

## Import a local checkpoint

Use an OpenASR build containing the `model-pack import cohere-v2` command.
The following example uses Nano. For the larger checkpoint, substitute its
model name and revision from the table. The download is a separate step and
can be skipped when the checkpoint is already present.

```sh
model=cohere-transcribe-2.0-nano
revision=5c711e69110b7a9759876fe2e1ad4d831ab7bdc8
repo="CohereLabs/$model"

hf download "$repo" config.json processor_config.json tokenizer.json model.safetensors \
  --revision "$revision" --local-dir "$model"

openasr model-pack import cohere-v2 "$model" "$model.oasr" \
  --package-id "$model" --source-name "$repo" --source-revision "$revision" \
  --license-source "https://huggingface.co/$repo/blob/$revision/README.md"

openasr transcribe recording.wav --model-pack "$model.oasr" --offline
```

Local imports use the stock conversion for each quantization tier. Use the catalog install above for the tuned Nano Q4_K pack.

The importer defaults to FP16 and also accepts `--quantization q8_0` or
`--quantization q4_k`. The checkpoint weights are available under Apache 2.0.
These local packs use the OpenASR `cohere-transcribe-v2` family. An imported
file outside the model store is hashed on first use in each process.

New imports combine the encoder and decoder projections into larger matrix
operations. To use that layout with an existing checkpoint, run the import
command again with a new output filename. Older split-projection packs remain
readable by the current runtime.

The CPU and Apple Silicon Metal runtimes support all three precision tiers.
On a 56-recording, 14-language FLEURS holdout, the downloadable Nano Q4_K
matched the normalized official FP16 output on 50 recordings using Metal.
It also reproduced the normalized official Nano output on a 69.35-second
English/Mandarin recording. On the separate 28-recording Metal benchmark,
Full Q4_K produced 266 character edits across 4,147 human-reference
characters, compared with 272 for official Full FP16.
See the [family audit](../../../../../docs/model-audits/cohere-transcribe-v2.md)
for device-specific qualification and comparison conditions.

Verbatim decoding uses the
upstream generation limit of 512 tokens per audio chunk, including the six
prompt tokens. For several recordings, pass the input paths to one
`openasr transcribe` invocation with `--output <directory>` to reuse model
weights and the local pack’s content digest across recordings. The upstream checkpoints also provide clean
transcription and word alignment. This adapter exposes verbatim text. For word timings,
OpenASR supports `--word-timestamps=aligned` with its separate forced aligner.

## Reproduce a reference transcription

Each pinned checkpoint includes its own verbatim predictions in
`tests/samples.json`. After importing either checkpoint with the commands
above, run this Mandarin recording and compare the JSON text, including
punctuation, with the prediction for the same checkpoint.

```sh
sample=cmn_hans_cn-1972__row_000562
hf download "$repo" tests/samples.json "tests/audio/$sample.wav" \
  --revision "$revision" --local-dir "$model"
openasr transcribe "$model/tests/audio/$sample.wav" --offline \
  --model-pack "$model.oasr" --language zh --format json | jq -r .text
jq -r --arg sample "$sample" \
  '.samples[] | select(.sample_id == $sample) | .outputs.verbatim.transcript' \
  "$model/tests/samples.json"
```
