# OmniASR LLM encoder fixtures

This directory holds the committed numeric target for the encoder. The fixtures
contain one synthetic waveform and two golden outputs. The fixtures contain
no model weights and no private audio.

## Files

| File | Size (bytes) | SHA-256 |
| --- | ---: | --- |
| `synth_speechlike.wav` | 64044 | `a8057c2f21d22891dc66422eb2d25f510d5a51ce4cae2fa70e14206367c7cf62` |
| `golden_encoder_out.npy` | 405632 | `0276ca758568db48bff3d9355cf2f66705d8c682122478f47b74b0238e25d77f` |
| `golden_embed_audio.npy` | 1622144 | `f5dd8d94f3e926f48873678b95b701eacf2c0e0de38c6f4e0a895f601ee9c6e9` |

Total fixture size: 2091820 bytes.

The waveform is 2.0 seconds of mono PCM at 16000 Hz with 32000 frames. The
waveform was synthesized for parity work. The waveform is not a transcript
fixture.

## Golden shapes

- `golden_encoder_out.npy`: float32, shape `(1, 99, 1024)`. The tensor holds
  encoder hidden states before the projection.
- `golden_embed_audio.npy`: float32, shape `(1, 99, 4096)`. The tensor holds
  projected embeddings after the linear projection.

Both tensors are finite. The fixed frame count is 99 for the 2.0 second
fixture.

## Generation method

The method was fixed before any Rust encoder code ran:

1. Load `synth_speechlike.wav` from the committed file. The loaded shape is
   `(1, 32000)` at 16000 Hz.
2. Apply one global layer norm step over the whole waveform. This step
   matches the upstream inference pipeline preprocessing.
3. Run the upstream `embed_audio` path on CPU: feature frontend, encoder,
   and `encoder_proj`. The decoder modules were removed before the run so
   that the encoder subset fits host memory.
4. Load encoder weights from the fp32 checkpoint values. The encoder subset
   has 423 tensors: 35 frontend tensors, 386 encoder tensors, and 2
   projection tensors. No bf16 weight values were cast upward.
5. Capture the encoder hidden states at the projection input and the
   projected embeddings at the `embed_audio` output.
6. Save both tensors as float32 `.npy` files.

The fp32 goldens were generated in one process. The fp64 baseline was
generated in a separate process with the same method and dtype float64.

## Noise baseline

The fp32 against fp64 baseline was measured on 2026-12-26 on CPU for the
300M v2 encoder subset:

| Tensor | Maximum absolute difference | Minimum per-frame cosine |
| --- | ---: | ---: |
| Encoder hidden states | 0.0004969678716078008 | 0.9999999811403617 |
| Projected embeddings | 0.023744741866067898 | 0.9999999674233052 |

The projected tensor contains one element with absolute value 174.5796. The
maximum absolute difference for the projected tensor is dominated by large
magnitude elements. The per-frame cosine values show that the fp32 and fp64
results agree in direction for every frame.

## Frozen limits

The limits were frozen before Rust execution, from the baseline above and
the approved ceiling. The limits do not change after a Rust result:

- Encoder hidden states: maximum absolute difference at most 0.001 and
  minimum per-frame cosine at least 0.9999.
- Projected embeddings: maximum absolute difference at most 0.001 and
  minimum per-frame cosine at least 0.9999.

The baseline already exceeds the absolute ceiling for the projected tensor.
The cosine baseline passes the cosine limit with a wide margin for both
tensors. A Rust failure against a frozen limit is reported with evidence.
The limit is not relaxed after the Rust run.

## Loading the fixtures in tests

Default tests load only the three files in this directory. The tests need
no checkpoint, no network, and no downloaded data.
