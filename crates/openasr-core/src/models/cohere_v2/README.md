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

These models require a build with the Cohere v2 runtime (CLI 0.2.1 or later)
and a catalog listing the models. Check the exact quant before installing.
For example, to install Nano Q8 and transcribe offline:

```sh
openasr show cohere-transcribe-2.0-nano --json
openasr pull cohere-transcribe-2.0-nano:q8
openasr transcribe recording.wav --model cohere-transcribe-2.0-nano:q8 --offline
```

For the 2B checkpoint, use `cohere-transcribe-2.0:q8`. Both models also
offer `:fp16`. The installer verifies the pack and keeps it in the model
store so a new CLI process can reuse its content digest.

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

The importer defaults to FP16 and also accepts `--quantization q8_0`. The
checkpoint weights are available under Apache 2.0. These local packs use the
OpenASR `cohere-transcribe-v2` family. An imported file outside the model store is hashed
on first use in each process.

New imports combine the encoder and decoder projections into larger matrix
operations. To use that layout with an existing checkpoint, run the import
command again with a new output filename. Older split-projection packs remain
readable by the current runtime.

This adapter runs on CPU and on Apple Silicon using Metal. Verbatim decoding
uses the upstream generation limit of 512 tokens per audio chunk, including
the six prompt tokens. For several recordings, pass the input paths to one
`openasr transcribe` invocation with `--output <directory>` to reuse model
weights and the local pack’s content digest across recordings. The adapter
currently supports verbatim text. The upstream checkpoints also provide clean
transcription and word alignment.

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
