# Acknowledgments

OpenASR is built on a mountain of open work. This page is our thank-you to the
projects, models, and communities that make it possible. The formal,
legally-required attributions live in [NOTICE](NOTICE) — this is the human version.

## The computational core: ggml

OpenASR's entire native runtime runs on **ggml**, the tensor library behind
**llama.cpp** and **whisper.cpp**. Every model we support executes through a thin
Rust layer over a ggml fork. None of this would exist without Georgi Gerganov and
the ggml / llama.cpp / whisper.cpp communities — their work is the foundation we
stand on, and we send fixes back upstream where we can.

- ggml — <https://github.com/ggml-org/ggml>
- llama.cpp — <https://github.com/ggml-org/llama.cpp>
- whisper.cpp — <https://github.com/ggml-org/whisper.cpp>

## The models we run

OpenASR does not train models. We re-implement open model architectures on ggml
and republish redistributable `.oasr` packs. Each pack preserves its original
authors, upstream source, revision, license, and credits — both embedded in the
pack metadata and on its page in our Hugging Face catalog:
**<https://huggingface.co/OpenASR>**

Rather than restate that information here, follow the links — every model page
credits the people who built the original.

**Speech recognition**

- Whisper — <https://huggingface.co/OpenASR/whisper-small>
- Cohere Transcribe — <https://huggingface.co/OpenASR/cohere-transcribe-03-2026>
- Cohere Transcribe 2 — <https://huggingface.co/OpenASR/cohere-transcribe-2.0>
- Cohere Transcribe 2 Nano — <https://huggingface.co/OpenASR/cohere-transcribe-2.0-nano>
- Qwen3-ASR — <https://huggingface.co/OpenASR/qwen3-asr-0.6b>
- MOSS-Transcribe-Diarize (OpenMOSS) — <https://huggingface.co/OpenASR/moss-transcribe-diarize>
- Moonshine — <https://huggingface.co/OpenASR/moonshine-tiny>
- X-ASR (Zipformer) — <https://huggingface.co/OpenASR/xasr-zh-en>
- Dolphin CN-Dialect Small/Base (DataoceanAI) — <https://huggingface.co/OpenASR/dolphin-cn-dialect-small>
- Dolphin Small/Base (DataoceanAI, multilingual) --
  <https://huggingface.co/OpenASR/dolphin-small> (40 languages plus Chinese
  dialects; WeNet/ESPnet E-Branchformer, CTC + attention rescoring).
- SenseVoice (FunAudioLLM, Alibaba Group; FunASR Model License v1.1) --
  <https://huggingface.co/OpenASR/sensevoice-small>
- Parakeet-CTC (NVIDIA NeMo) and wav2vec2 / data2vec (Meta AI) run from
  user-imported packs.
- Parakeet TDT 0.6B v3 (NVIDIA, CC-BY-4.0) --
  <https://huggingface.co/OpenASR/parakeet-tdt-0.6b-v3> (25 European languages;
  FastConformer + Token-and-Duration Transducer, trained with NeMo on the
  Granary corpus; original weights:
  <https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3>).
- FireRedASR2-AED (FireRedTeam, Apache-2.0) --
  <https://huggingface.co/OpenASR/firered-aed-l-v2> (Mandarin + English
  bilingual, plus Chinese dialects; Conformer encoder + Transformer decoder
  attention-based encoder-decoder; original weights:
  <https://huggingface.co/FireRedTeam/FireRedASR2-AED>).
- FireRedASR2-LLM (FireRedTeam, Apache-2.0) --
  <https://huggingface.co/OpenASR/firered2-llm> (Mandarin + English bilingual;
  Conformer encoder + adapter + Qwen2 LLM decoder; original weights:
  <https://huggingface.co/FireRedTeam/FireRedASR2-LLM>).
- MiMo-V2.5-ASR (Xiaomi MiMo team, MIT) --
  <https://huggingface.co/OpenASR/mimo-v2.5-asr> (Mandarin Chinese, English,
  and Cantonese; 1.2B RVQ tokenizer + 8B Qwen2 decoder; original weights:
  <https://huggingface.co/XiaomiMiMo/MiMo-V2.5-ASR>).
- Fun-ASR-Nano (FunAudioLLM, Apache-2.0) --
  <https://huggingface.co/OpenASR/funasr-nano> (Mandarin + English; SAN-M/DFSMN
  encoder + adaptor + Qwen3-0.6B decoder; original weights:
  <https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512>).
- Granite Speech 4.1 2B (IBM Granite, Apache-2.0) --
  <https://huggingface.co/OpenASR/granite-speech-4.1-2b> (English, French,
  German, Spanish, Portuguese, Japanese; Conformer encoder + Q-Former + 2B
  Granite decoder; original weights:
  <https://huggingface.co/ibm-granite/granite-speech-4.1-2b>).
- Qwen3-ForcedAligner 0.6B (Alibaba Qwen team, Apache-2.0) --
  <https://huggingface.co/OpenASR/qwen3-forced-aligner-0.6b> (optional word-level
  timestamp refinement via `--word-timestamps=aligned` and `openasr align`;
  original weights: <https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B>).
- FireRedPunc (FireRedTeam, Apache-2.0) --
  <https://huggingface.co/OpenASR/firered-punc> (optional punctuation restoration
  capability pack).

**Speaker diarization**

- pyannote segmentation-3.0 (pyannote.audio, MIT) --
  <https://huggingface.co/OpenASR/pyannote-segmentation-3.0> (default
  overlap-aware speaker segmenter; source weights come from the pinned
  onnx-community mirror).
- ReDimNet2-B6 speaker embedder (PalabraAI, MIT) --
  <https://huggingface.co/OpenASR/redimnet2-b6-cn> (192-d ggml-graph embedder
  from the upstream `b6-vb2+vox2+cnc2_v0-lm.pt` checkpoint;
  <https://github.com/PalabraAI/redimnet2>). Default Voice ID / diarization
  embedder.
- WeSpeaker ResNet speaker embedder (WeNet / WeSpeaker, CC BY 4.0) --
  <https://github.com/wenet-e2e/wespeaker> (optional 256-d ggml-graph family,
  VoxCeleb English LM checkpoints `wespeaker-voxceleb-resnet{34,152,221,293}-LM`;
  paper: <https://arxiv.org/abs/2210.17016>). Loaded only on an explicit
  preference; not a silent fallback for ReDimNet2-B6.
- DiariZen Large-s80-md-v2 (BUT Speech@FIT, CC BY-NC 4.0 weights) --
  <https://huggingface.co/OpenASR/diarizen-large-s80-v2> (optional non-commercial
  segmenter in the public catalog, requiring explicit license acceptance;
  original weights: <https://huggingface.co/BUT-FIT/diarizen-wavlm-large-s80-md-v2>).
- Nemotron 3 Diarization (NVIDIA, OpenMDW-1.1) --
  <https://huggingface.co/OpenASR/nemotron-3-diarization> (optional Sortformer
  file diarizer in the public catalog).
- FireRedVAD Stream-VAD (FireRedTeam, Apache-2.0) -- the voice-activity
  detection engine, backing realtime endpointing, long-form speech slicing, and
  diarization — see [NOTICE](NOTICE).
- The BUT Speech@FIT PLDA parameters (via the pyannote community bundle) power
  diarization refinement — see [NOTICE](NOTICE) for the vendored-asset
  attributions.

## Design and implementation references

OpenASR's native runtime is written from scratch, but several components are
clean-room reimplementations whose designs we learned by studying open reference
code. We did not reuse their source; the ideas and the debugging trails deserve
credit all the same:

- **icefall / k2 (Next-gen Kaldi)** — X-ASR's Zipformer2 transducer encoder,
  joiner, and streaming decoder reimplement the icefall recipe, and our importer
  follows its checkpoint tensor naming. <https://github.com/k2-fsa/icefall>
- **WeNet** — the Dolphin family reproduces WeNet's E-Branchformer encoder
  layout, state-dict naming, and attention-rescoring decode.
  <https://github.com/wenet-e2e/wenet>
- **pyannote.audio** — our pure-Rust segmentation and speaker-embedding forward
  passes port pyannote.audio's processing pipeline (beyond the model weights
  credited above). <https://github.com/pyannote/pyannote-audio>
- **sherpa-onnx (k2-fsa)** — the diarization clustering default follows
  sherpa-onnx's average-linkage approach.
  <https://github.com/k2-fsa/sherpa-onnx>
- **torchaudio** — `torchaudio.compliance.kaldi` is the numeric parity oracle
  behind our from-scratch fbank frontends. <https://github.com/pytorch/audio>
- **CrispASR** — we studied its Qwen ASR GGUF implementation while designing our
  own Qwen family runtime. <https://github.com/CrispStrobe/CrispASR>
- **transcribe.cpp** — its convention of reserving a decode session's KV-cache
  buffer once instead of reallocating per step inspired the CPU per-token
  decode step buffer's own reuse-instead-of-reallocate-every-step pool.
  <https://github.com/handy-computer/transcribe.cpp>
- **Handy** — side-by-side comparison with Handy's push-to-talk dictation shaped
  our desktop insertion and recording-stop behavior.
  <https://github.com/cjpais/Handy>

## Inspiration

- **Ollama** — the "pull a model and it just runs" experience is what OpenASR
  aims to bring to speech recognition. <https://github.com/ollama/ollama>

## Model hosting

- **OpenASR Catalog** (`https://catalog.openasr.org`, mirrored at `catalog.openasr.cn`) serves the signed catalog index.
- **Hugging Face** hosts our published `.oasr` model packs —
  <https://huggingface.co/OpenASR>
- **hf-mirror.com** and **ModelScope** keep model downloads fast and reliable for users far from
  the Hub.

## Data

- The demo and test clip `fixtures/jfk.wav` is a public-domain excerpt of John F.
  Kennedy's 1961 inaugural address, distributed via the whisper.cpp project.
- The performance harness uses a LibriSpeech test-clean clip.

## The Rust ecosystem

OpenASR is written in Rust and leans on the wider crate ecosystem for audio I/O,
linear algebra, FFT, serialization, HTTP, and the CLI. The full dependency set and
its licenses live in the workspace `Cargo.toml` files and are gated by
`cargo deny`.

## And you

If you are reading this — trying OpenASR, filing an issue, or sending a patch —
thank you. See [CONTRIBUTING.md](CONTRIBUTING.md) to get involved.
