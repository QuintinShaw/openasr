use super::{
    CpuPrefill, Qwen3AsrKvCacheCapacity, Qwen3AsrLayerKvCacheState, Qwen3AsrLlmDecodeDims,
    Qwen3AsrLlmWholeDecoderGraphExecutor, Qwen3AsrLlmWholeStepOutput, QwenReusableDecodeInputKind,
    qwen_llm_layer_weights, qwen_llm_stack_config,
};
use crate::ggml_runtime::{
    GgmlCpuGraphBackend, GgmlCpuGraphError, GgmlCpuTensor, GgmlKvElementType, GgmlRopeExtParams,
    env_var_truthy,
};
use crate::nn::decoder::{
    LlmDecoderStackInputs, build_fixed_kv_attention_mask_bits_for_query_rows,
    compose_llm_decoder_layer_stack,
};

const QWEN3_LLM_RESIDENT_PREFILL_MAX_QUERY_TOKENS: usize = 256;

const QWEN3_LLM_PREFILL_ALLOCATION_PROFILE_ENV: &str = "OPENASR_QWEN_PREFILL_ALLOCATION_PROFILE";

const QWEN3_LLM_CPU_SAFE_PREFILL_QUERY_TOKENS: usize = 8;

/// Conservative single-query width kept for backends that have not been
/// validated for multi-query host-cache prefill (legacy default). Discrete
/// GPU (CUDA/HIP/Vulkan) no longer uses this once the non-flash wide path is
/// selected — see `qwen_llm_safe_gpu_prefill_query_tokens_for_backend`.
pub(super) const QWEN3_LLM_GPU_SAFE_PREFILL_QUERY_TOKENS: usize = 1;

/// Flash VEC kernel is trusted at `n_query <= 2` on every backend (see
/// `fattn.cu` `Q->ne[1] <= 2`). Above this, discrete-GPU flash MMA/TILE must
/// not be used for long KV spans.
const QWEN3_LLM_FLASH_SAFE_PREFILL_QUERY_TOKENS: usize = 2;

const QWEN3_LLM_FLASH_SAFE_PREFILL_MAX_KV_TOKENS: usize = 32;

pub(super) const QWEN3_LLM_DISCRETE_GPU_SHORT_PREFILL_QUERY_TOKENS: usize = 8;

/// Prefill chunk for discrete-GPU backends (CUDA/HIP/Vulkan) past the 32-token
/// flash window. Chunks in this range bypass the buggy flash MMA/TILE kernel
/// (the graph swaps to the unfused `llm_naive_masked_attention` path when
/// `n_query > 2` and `n_kv > 32`), so correctness no longer bounds the width —
/// but performance still does on HIP: ggml's HIP `mul_mat` only takes the fast
/// mmvq vector kernels for `n_query <= 8` and beyond that switches to MMQ,
/// which is pathologically slow on RDNA4 Windows (measured on gfx1200: 8-token
/// chunks decode at ~3 ms/token while 16/32/64-token chunks blow up to seconds
/// per chunk). Keep the shared discrete-GPU host-cache chunk at the mmvq
/// ceiling so HIP stays fast; CUDA bulk resident prefill uses a separate
/// wider path (`run_prefill_into_reused_batched`) and is not limited by this.
pub(super) const QWEN3_LLM_DISCRETE_GPU_NONFLASH_PREFILL_QUERY_TOKENS: usize = 8;

enum QwenResidentPrefillInput<'a> {
    Hidden(&'a [f32]),
    TokenIds {
        token_ids: &'a [u32],
        audio_rows: &'a [f32],
        audio_positions_in_chunk: &'a [usize],
    },
}

impl Qwen3AsrLlmWholeDecoderGraphExecutor {
    /// The Rumble audio prefix is long even for a short utterance. Bound
    /// host-KV work between cancellation checks and keep discrete GPU mask
    /// constraints under the shared backend policy.
    pub(crate) fn rumble_prefill_width(&self, width: usize) -> usize {
        match self.runner.backend_kind() {
            GgmlCpuGraphBackend::Metal | GgmlCpuGraphBackend::Cpu => 128,
            GgmlCpuGraphBackend::Gpu => width,
        }
    }

    /// Native-GQA multi-query prefill chunk width. Root cause of the historical
    /// GPU multi-query prefill divergence: the graph is correct on CPU at every
    /// span (byte-perfect to 256x8), but the ggml CUDA/HIP flash-attn MMA/TILE
    /// kernel mis-handles the per-query causal mask + GQA when `n_kv > 32` AND
    /// `n_query > 2`. `n_query <= 2` routes to the correct VEC kernel
    /// (`fattn.cu` `Q->ne[1] <= 2`), and `n_kv <= 32` fits a single K-tile and is
    /// correct at any chunk. Discrete-GPU backends (CUDA/HIP/Vulkan) that would
    /// trip the kernel bug now run through the unfused
    /// `llm_naive_masked_attention` graph instead of the fused kernel
    /// (`llm_prefill_uses_flash_attention`), so the host-cache chunk can be
    /// wide (8). CPU/Metal keep flash at width 8 for materialized KV.
    pub(crate) fn safe_multi_query_prefill_chunk_size_for(
        &self,
        token_count: usize,
    ) -> Option<usize> {
        if !self.use_native_gqa {
            return None;
        }
        if self.runner.backend_kind() == GgmlCpuGraphBackend::Gpu {
            return Some(qwen_llm_safe_gpu_prefill_query_tokens_for_backend(
                self.runner.backend_capabilities(),
                token_count,
            ));
        }
        Some(QWEN3_LLM_CPU_SAFE_PREFILL_QUERY_TOKENS)
    }

    /// Chunk width for prefill that reads/writes the host KV cache mid-prompt
    /// (`prefill_tokens_at_offset_*`). Historically `None` on every GPU-class
    /// backend (forcing the ~50 ms/token serial host-step path). Discrete GPU
    /// backends now share the multi-query policy because wide steps are routed
    /// through the non-flash attention graph (`llm_prefill_uses_flash_attention`)
    /// and are width-safe. Callers that also decode via resident-graph reuse
    /// must still seed that arena from the same path (prefer
    /// `run_prefill_auto_last_hidden`); host-cache chunking alone does not
    /// populate the reuse arena.
    pub(crate) fn safe_host_cache_prefill_chunk_size_for(
        &self,
        token_count: usize,
    ) -> Option<usize> {
        self.safe_multi_query_prefill_chunk_size_for(token_count)
    }

    /// Decide fused-flash vs unfused attention for a prefill graph step.
    /// See `qwen_llm_prefill_uses_flash_attention_for_backend`.
    fn llm_prefill_uses_flash_attention(&self, token_count: usize, kv_span: usize) -> bool {
        qwen_llm_prefill_uses_flash_attention_for_backend(
            self.runner.backend_kind(),
            token_count,
            kv_span,
        )
    }

    /// True when prefill chunk widths must stay even on this backend.
    /// Measured on gfx1200 (Windows ROCm 7.1): odd query widths of 3/5/7 in
    /// the prefill path stall for seconds per chunk (8.2 s at width 5) while
    /// widths 1/2/4/6/8 run in ~25 ms. Callers splitting a prompt into chunks
    /// must trim an odd width > 1 down by one token
    /// (`even_prefill_chunk_len`); the final single token then rides the
    /// fast width-1 step.
    pub(crate) fn prefill_chunks_require_even_width(&self) -> bool {
        self.runner
            .backend_capabilities()
            .multi_query_prefill_width_multiple()
            > 1
    }

    /// Prompt prefill for families that keep the plain "whole prompt as one
    /// `run_prefill` call" CPU path (no HIP/GPU chunk tuning) but still want
    /// `run_step_auto`'s Metal/GPU decode-graph reuse: `run_step_auto` and
    /// bulk `run_prefill` cannot be mixed for one utterance, because the
    /// persistent resident-KV graph `run_step_auto` builds on its first call
    /// is zero-initialized and only ever gets a prompt token's real K/V by
    /// that token flowing through the SAME resident arena -- a prompt
    /// prefilled instead through the bulk host-cache `run_prefill` never
    /// touches that arena, so decode would resume attending over a KV
    /// history that was never populated for the prompt span.
    ///
    /// This seeds the resident arena via `run_prefill_into_reused_batched`
    /// (`n_seq=1`): ONE graph build plus ONE batched compute over the whole
    /// prompt, exactly like bulk `run_prefill`'s own single-shot efficiency,
    /// except its `set_rows` writes land in the persistent resident arena
    /// instead of a growing/host-cache graph. An earlier version of this
    /// method instead replayed the prompt token-by-token through
    /// `run_step_auto`: correct, but serializing what is otherwise one wide
    /// batched matmul into N narrow batch-1 matmuls (plus N Metal dispatches)
    /// measured slower than bulk prefill outright on an M1 (151 tokens: 8.4s
    /// bulk vs 14.6-19.0s serialized) -- a real loss, not merely "no gain",
    /// so it was replaced with this batched seeding instead.
    /// Returns `None` when the backend does not support graph reuse, so the
    /// caller falls back to its own bulk `run_prefill` + host-cache KV write.
    pub(crate) fn run_prefill_auto_last_hidden(
        &mut self,
        token_major_values: &[f32],
        token_count: usize,
        layer_caches: &[Qwen3AsrLayerKvCacheState],
        capacity: Qwen3AsrKvCacheCapacity,
        rope_theta: f32,
        control: &std::sync::Arc<crate::api::backend::TranscriptionControl>,
    ) -> Result<Option<Vec<f32>>, GgmlCpuGraphError> {
        self.validate_logical_cache_capacity(layer_caches, capacity)?;
        if !self.supports_graph_reuse() {
            return Ok(None);
        }
        let step = self.run_prefill_into_reused_batched(
            token_major_values,
            token_count,
            1,
            capacity.resident_positions(),
            rope_theta,
            control,
        )?;
        Ok(Some(step.hidden))
    }

    /// Device-resident counterpart to [`Self::run_prefill_auto_last_hidden`].
    /// Canonical prompt token embeddings are gathered from the pack-bound
    /// embedding tensor inside each resident prefill graph; encoder-produced
    /// audio rows replace only the declared contiguous placeholder span via
    /// `ggml_set_rows`. CPU/non-reuse backends return `None` so family wrappers
    /// retain their existing host gather + splice fallback.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_token_prefill_auto_last_hidden(
        &mut self,
        token_ids: &[u32],
        audio_rows: &[f32],
        audio_positions: &[usize],
        layer_caches: &[Qwen3AsrLayerKvCacheState],
        capacity: Qwen3AsrKvCacheCapacity,
        rope_theta: f32,
        control: &std::sync::Arc<crate::api::backend::TranscriptionControl>,
    ) -> Result<Option<Vec<f32>>, GgmlCpuGraphError> {
        self.validate_logical_cache_capacity(layer_caches, capacity)?;
        if !self.supports_device_token_embedding() {
            return Ok(None);
        }
        if token_ids.is_empty() {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "whole-decoder resident token prefill requires at least one token",
            });
        }
        if !audio_rows.len().is_multiple_of(self.dims.d_model) {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "whole-decoder resident token prefill audio row width mismatch",
            });
        }
        let audio_count = audio_rows.len() / self.dims.d_model;
        if audio_positions.len() != audio_count {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "whole-decoder resident token prefill audio position count mismatch",
            });
        }
        let mut previous = None;
        for &position in audio_positions {
            if position >= token_ids.len() || previous.is_some_and(|previous| position <= previous)
            {
                return Err(GgmlCpuGraphError::UnsupportedInputs {
                    reason: "whole-decoder resident token prefill audio positions must be sorted, unique, and in range",
                });
            }
            previous = Some(position);
        }

        let step = self.run_resident_prefill_chunks(
            QwenResidentPrefillInput::TokenIds {
                token_ids,
                audio_rows,
                audio_positions_in_chunk: audio_positions,
            },
            token_ids.len(),
            1,
            capacity.resident_positions(),
            rope_theta,
            control,
        )?;
        Ok(Some(step.hidden))
    }

    /// Materialize canonical token rows and sparse audio replacements on the
    /// selected GPU without touching the host token table. This compatibility
    /// bridge is used by the multi-request serve-batch prefill and stateless
    /// consumers that still accept a hidden-row buffer; their transformer
    /// compute remains unchanged while the embedding lookup itself is no
    /// longer Rust/CPU model math.
    pub(crate) fn materialize_token_prompt_on_device(
        &mut self,
        token_ids: &[u32],
        audio_rows: &[f32],
        audio_positions: &[usize],
    ) -> Result<Option<Vec<f32>>, GgmlCpuGraphError> {
        let Some(embedding) = self.device_token_embedding else {
            return Ok(None);
        };
        if !self.runner.backend_kind().is_gpu_class() {
            return Ok(None);
        }
        if token_ids.is_empty() {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "whole-decoder device prompt materialization requires at least one token",
            });
        }
        if token_ids
            .iter()
            .any(|&token_id| token_id as usize >= embedding.vocab_size)
        {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "whole-decoder device prompt token id exceeds vocabulary",
            });
        }
        if !audio_rows.len().is_multiple_of(self.dims.d_model) {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "whole-decoder device prompt audio row width mismatch",
            });
        }
        let audio_count = audio_rows.len() / self.dims.d_model;
        if audio_positions.len() != audio_count
            || audio_positions
                .iter()
                .any(|&position| position >= token_ids.len())
            || audio_positions
                .windows(2)
                .any(|window| window[0] >= window[1])
        {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "whole-decoder device prompt audio positions are invalid",
            });
        }

        let token_values = token_ids
            .iter()
            .map(|&token_id| {
                i32::try_from(token_id).map_err(|_| GgmlCpuGraphError::UnsupportedInputs {
                    reason: "whole-decoder device prompt token id exceeds i32",
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut graph = self.runner.start_graph();
        let token_tensor =
            graph.new_tensor_1d_i32(token_ids.len(), "qwen_llm_device_prompt_token_ids")?;
        graph.set_input(token_tensor)?;
        let token_rows = graph.get_rows(embedding.tensor.as_graph_tensor(), token_tensor)?;
        let mut audio_upload = None;
        let output = if audio_count == 0 {
            token_rows
        } else {
            let audio_tensor = graph.new_tensor_2d_f32(
                self.dims.d_model,
                audio_count,
                "qwen_llm_device_prompt_audio_rows",
            )?;
            let audio_indices_tensor =
                graph.new_tensor_1d_i32(audio_count, "qwen_llm_device_prompt_audio_indices")?;
            graph.set_input(audio_tensor)?;
            graph.set_input(audio_indices_tensor)?;
            let audio_indices = audio_positions
                .iter()
                .copied()
                .map(|position| {
                    i32::try_from(position).map_err(|_| GgmlCpuGraphError::UnsupportedInputs {
                        reason: "whole-decoder device prompt audio index exceeds i32",
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            audio_upload = Some((audio_tensor, audio_indices_tensor, audio_indices));
            graph.set_rows(token_rows, audio_tensor, audio_indices_tensor)?
        };
        graph.set_output(output)?;
        graph.prepare_outputs_for_upload(&[output])?;
        graph.set_i32_slice(
            token_tensor,
            &token_values,
            "qwen_llm_device_prompt_token_ids",
        )?;
        if let Some((audio_tensor, audio_indices_tensor, audio_indices)) = audio_upload {
            graph.set_f32_slice(
                audio_tensor,
                audio_rows,
                "qwen_llm_device_prompt_audio_rows",
            )?;
            graph.set_i32_slice(
                audio_indices_tensor,
                &audio_indices,
                "qwen_llm_device_prompt_audio_indices",
            )?;
        }
        let output_len = token_ids.len().checked_mul(self.dims.d_model).ok_or(
            GgmlCpuGraphError::UnsupportedInputs {
                reason: "whole-decoder device prompt output width overflow",
            },
        )?;
        graph.compute_output_f32(output, output_len).map(Some)
    }

    /// Run an entire prompt prefix as one causal multi-query LLM graph. This is
    /// the prefill counterpart to `run_step`: K/V for all prompt rows are written
    /// by one `set_rows` call per layer, guarded by a `[kv, query, 1, 1]` causal
    /// mask, then returned to the caller for the host cache that seeds the
    /// resident batched decode graph.
    pub(crate) fn run_prefill(
        &mut self,
        token_major_hidden: &[f32],
        token_count: usize,
        rope_theta: f32,
    ) -> Result<Qwen3AsrLlmWholeStepOutput, GgmlCpuGraphError> {
        self.run_prefill_with_history(
            token_major_hidden,
            token_count,
            0,
            token_count,
            &[],
            rope_theta,
        )
    }

    /// Run a complete prompt as one causal forward pass without materializing
    /// the per-layer K/V tensors for a later autoregressive decode.
    ///
    /// This is the exact execution contract needed by non-autoregressive
    /// consumers such as Qwen3-ForcedAligner: they consume the final hidden
    /// state once and never seed a decode cache. Keeping every layer's K/V as a
    /// graph output extends all of those tensors' lifetimes to the end of the
    /// graph and defeats the liveness allocator for no mathematical benefit.
    pub(crate) fn run_stateless_prefill(
        &mut self,
        token_major_hidden: &[f32],
        token_count: usize,
        rope_theta: f32,
    ) -> Result<Qwen3AsrLlmWholeStepOutput, GgmlCpuGraphError> {
        self.run_prefill_with_batched_history(
            token_major_hidden,
            token_count,
            1,
            0,
            token_count,
            &[&[]],
            rope_theta,
            false,
        )
    }

    pub(crate) fn run_prefill_chunk(
        &mut self,
        token_major_hidden: &[f32],
        token_count: usize,
        position_offset: usize,
        total_token_count: usize,
        layer_caches: &[Qwen3AsrLayerKvCacheState],
        rope_theta: f32,
    ) -> Result<Qwen3AsrLlmWholeStepOutput, GgmlCpuGraphError> {
        self.run_prefill_with_history(
            token_major_hidden,
            token_count,
            position_offset,
            total_token_count,
            layer_caches,
            rope_theta,
        )
    }

    pub(crate) fn run_prefill_batched_chunk(
        &mut self,
        sequence_major_hidden: &[f32],
        token_count: usize,
        n_seq: usize,
        position_offset: usize,
        total_token_count: usize,
        layer_caches_by_sequence: &[&[Qwen3AsrLayerKvCacheState]],
        rope_theta: f32,
    ) -> Result<Qwen3AsrLlmWholeStepOutput, GgmlCpuGraphError> {
        self.run_prefill_with_batched_history(
            sequence_major_hidden,
            token_count,
            n_seq,
            position_offset,
            total_token_count,
            layer_caches_by_sequence,
            rope_theta,
            true,
        )
    }

    pub(super) fn sequence_major_prefill_chunk(
        sequence_major_hidden: &[f32],
        token_count: usize,
        n_seq: usize,
        d_model: usize,
        position_offset: usize,
        chunk_tokens: usize,
    ) -> Result<Vec<f32>, GgmlCpuGraphError> {
        let chunk_end = position_offset.checked_add(chunk_tokens).ok_or(
            GgmlCpuGraphError::UnsupportedInputs {
                reason: "whole-decoder resident prefill chunk position overflow",
            },
        )?;
        if n_seq == 0 || chunk_tokens == 0 || chunk_end > token_count {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "whole-decoder resident prefill chunk span is invalid",
            });
        }
        let per_sequence =
            token_count
                .checked_mul(d_model)
                .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                    reason: "whole-decoder resident prefill sequence width overflow",
                })?;
        let expected =
            per_sequence
                .checked_mul(n_seq)
                .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                    reason: "whole-decoder resident prefill hidden width overflow",
                })?;
        if sequence_major_hidden.len() != expected {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "whole-decoder resident prefill hidden width mismatch",
            });
        }
        let chunk_width =
            chunk_tokens
                .checked_mul(d_model)
                .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                    reason: "whole-decoder resident prefill chunk width overflow",
                })?;
        let mut chunk = Vec::with_capacity(chunk_width.checked_mul(n_seq).ok_or(
            GgmlCpuGraphError::UnsupportedInputs {
                reason: "whole-decoder resident prefill chunk allocation overflow",
            },
        )?);
        for sequence_index in 0..n_seq {
            let sequence_start = sequence_index.checked_mul(per_sequence).ok_or(
                GgmlCpuGraphError::UnsupportedInputs {
                    reason: "whole-decoder resident prefill sequence offset overflow",
                },
            )?;
            let token_start = position_offset.checked_mul(d_model).ok_or(
                GgmlCpuGraphError::UnsupportedInputs {
                    reason: "whole-decoder resident prefill token offset overflow",
                },
            )?;
            let start = sequence_start.checked_add(token_start).ok_or(
                GgmlCpuGraphError::UnsupportedInputs {
                    reason: "whole-decoder resident prefill chunk start overflow",
                },
            )?;
            let end =
                start
                    .checked_add(chunk_width)
                    .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                        reason: "whole-decoder resident prefill chunk end overflow",
                    })?;
            chunk.extend_from_slice(sequence_major_hidden.get(start..end).ok_or(
                GgmlCpuGraphError::UnsupportedInputs {
                    reason: "whole-decoder resident prefill chunk slice is out of bounds",
                },
            )?);
        }
        Ok(chunk)
    }

    pub(super) fn with_single_prompt_prefill(mut self) -> Self {
        self.cpu_prefill = CpuPrefill::SinglePrompt;
        self
    }

    pub(super) fn resident_prefill_width(&self, tokens: usize) -> usize {
        if self.runner.backend_kind() == GgmlCpuGraphBackend::Metal {
            // Bound the work between cancellation checks even for a long audio prefix.
            return 128;
        }
        if !self.serial_cpu_resident_kv() {
            return QWEN3_LLM_RESIDENT_PREFILL_MAX_QUERY_TOKENS;
        }
        match self.cpu_prefill {
            CpuPrefill::Chunked => 32,
            CpuPrefill::SinglePrompt => tokens.max(1),
        }
    }

    pub(crate) fn run_prefill_into_reused_batched(
        &mut self,
        sequence_major_hidden: &[f32],
        token_count: usize,
        n_seq: usize,
        max_positions: usize,
        rope_theta: f32,
        control: &std::sync::Arc<crate::api::backend::TranscriptionControl>,
    ) -> Result<Qwen3AsrLlmWholeStepOutput, GgmlCpuGraphError> {
        if token_count == 0 {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "whole-decoder resident prefill token count must be positive",
            });
        }
        self.run_resident_prefill_chunks(
            QwenResidentPrefillInput::Hidden(sequence_major_hidden),
            token_count,
            n_seq,
            max_positions,
            rope_theta,
            control,
        )
    }

    fn run_resident_prefill_chunks(
        &mut self,
        input: QwenResidentPrefillInput<'_>,
        token_count: usize,
        n_seq: usize,
        max_positions: usize,
        rope_theta: f32,
        control: &crate::api::backend::TranscriptionControl,
    ) -> Result<Qwen3AsrLlmWholeStepOutput, GgmlCpuGraphError> {
        let width = self.resident_prefill_width(token_count);
        for position_offset in (0..token_count).step_by(width) {
            // Poll at each chunk boundary, before slicing either prompt kind.
            if control.is_canceled() {
                return Err(GgmlCpuGraphError::Canceled);
            }
            let chunk_tokens = (token_count - position_offset).min(width);
            let chunk_end = position_offset + chunk_tokens;
            let chunk_hidden;
            let chunk_audio_positions;
            let chunk = match &input {
                QwenResidentPrefillInput::Hidden(hidden) => {
                    chunk_hidden = Self::sequence_major_prefill_chunk(
                        hidden,
                        token_count,
                        n_seq,
                        self.dims.d_model,
                        position_offset,
                        chunk_tokens,
                    )?;
                    QwenResidentPrefillInput::Hidden(&chunk_hidden)
                }
                QwenResidentPrefillInput::TokenIds {
                    token_ids,
                    audio_rows,
                    audio_positions_in_chunk: audio_positions,
                } => {
                    let first_audio =
                        audio_positions.partition_point(|&position| position < position_offset);
                    let end_audio =
                        audio_positions.partition_point(|&position| position < chunk_end);
                    chunk_audio_positions = audio_positions[first_audio..end_audio]
                        .iter()
                        .map(|position| position - position_offset)
                        .collect::<Vec<_>>();
                    let audio_error = |reason| GgmlCpuGraphError::UnsupportedInputs { reason };
                    let chunk_audio_rows = if first_audio < end_audio {
                        let row_start =
                            first_audio.checked_mul(self.dims.d_model).ok_or_else(|| {
                                audio_error(
                                    "whole-decoder resident token prefill audio offset overflow",
                                )
                            })?;
                        let row_end =
                            end_audio.checked_mul(self.dims.d_model).ok_or_else(|| {
                                audio_error(
                                    "whole-decoder resident token prefill audio end overflow",
                                )
                            })?;
                        audio_rows.get(row_start..row_end).ok_or_else(|| {
                            audio_error(
                                "whole-decoder resident token prefill audio slice is invalid",
                            )
                        })?
                    } else {
                        &[][..]
                    };
                    QwenResidentPrefillInput::TokenIds {
                        token_ids: &token_ids[position_offset..chunk_end],
                        audio_rows: chunk_audio_rows,
                        audio_positions_in_chunk: &chunk_audio_positions,
                    }
                }
            };
            let is_final_chunk = chunk_end == token_count;
            let step = self.run_prefill_chunk_into_reused_batched(
                chunk,
                chunk_tokens,
                n_seq,
                position_offset,
                max_positions,
                rope_theta,
                is_final_chunk,
            )?;
            if is_final_chunk {
                return Ok(step);
            }
        }
        Err(GgmlCpuGraphError::UnsupportedInputs {
            reason: match input {
                QwenResidentPrefillInput::Hidden(_) => {
                    "whole-decoder resident prefill produced no final chunk"
                }
                QwenResidentPrefillInput::TokenIds { .. } => {
                    "whole-decoder resident token prefill produced no final chunk"
                }
            },
        })
    }

    fn validate_prefill_inputs(
        &self,
        token_count: usize,
        n_seq: usize,
        position_offset: usize,
        kv_span: usize,
        host_history: Option<&[&[Qwen3AsrLayerKvCacheState]]>,
        hidden_len: Option<usize>,
    ) -> Result<(usize, usize), GgmlCpuGraphError> {
        self.require_native_gqa_for_multi_sequence(n_seq)?;
        macro_rules! invalid {
            ($detail:literal) => {
                invalid!($detail, $detail)
            };
            ($host:literal, $resident:literal) => {
                GgmlCpuGraphError::UnsupportedInputs {
                    reason: if host_history.is_some() {
                        concat!("whole-decoder prefill ", $host)
                    } else {
                        concat!("whole-decoder resident prefill ", $resident)
                    },
                }
            };
        }
        if token_count == 0 {
            return Err(invalid!("token count must be positive"));
        }
        if n_seq == 0 {
            return Err(invalid!("n_seq must be positive"));
        }
        let chunk_end = position_offset
            .checked_add(token_count)
            .ok_or(invalid!("token span overflow", "position span overflow"))?;
        if kv_span < chunk_end {
            return Err(invalid!(
                "total span smaller than query span",
                "max-position span is too small"
            ));
        }
        if let Some(history) = host_history.filter(|_| position_offset > 0) {
            if history.len() != n_seq {
                return Err(GgmlCpuGraphError::UnsupportedInputs {
                    reason: "whole-decoder prefill history sequence count mismatch",
                });
            }
            if history
                .iter()
                .any(|layers| layers.len() != self.layers.len())
            {
                return Err(GgmlCpuGraphError::UnsupportedInputs {
                    reason: "whole-decoder prefill history layer/cache count mismatch",
                });
            }
        }
        let output_tokens = token_count
            .checked_mul(n_seq)
            .ok_or(invalid!("token/sequence count overflow"))?;
        let expected_hidden = self
            .dims
            .d_model
            .checked_mul(output_tokens)
            .ok_or(invalid!("hidden width overflow"))?;
        if hidden_len.is_some_and(|len| len != expected_hidden) {
            return Err(invalid!("hidden width mismatch"));
        }
        Ok((output_tokens, expected_hidden))
    }

    fn prefill_positions(
        token_count: usize,
        n_seq: usize,
        position_offset: usize,
        resident: bool,
    ) -> Result<(Vec<i32>, Vec<usize>), GgmlCpuGraphError> {
        // The span and batch product were checked before graph preparation.
        // Cache indices and NeoX positions are the same absolute rows.
        let mut positions = Vec::with_capacity(token_count * n_seq);
        let mut mask_rows = Vec::with_capacity(token_count * n_seq);
        for _ in 0..n_seq {
            for position in position_offset..position_offset + token_count {
                mask_rows.push(position);
                positions.push(i32::try_from(position).map_err(|_| {
                    GgmlCpuGraphError::UnsupportedInputs {
                        reason: if resident {
                            "whole-decoder resident prefill cache index exceeds ggml int boundary"
                        } else {
                            "whole-decoder prefill cache index exceeds ggml int boundary"
                        },
                    }
                })?);
            }
        }
        Ok((positions, mask_rows))
    }

    const HOST_PREFILL_NAMES: [&'static str; 3] = [
        "qwen_llm_prefill_row_index",
        "qwen_llm_prefill_position",
        "qwen_llm_prefill_self_mask",
    ];

    const RESIDENT_PREFILL_NAMES: [&'static str; 3] = [
        "qwen_llm_prefill_resident_row_index",
        "qwen_llm_prefill_resident_position",
        "qwen_llm_prefill_resident_self_mask",
    ];

    fn prefill_position_inputs<'a>(
        graph: &mut crate::ggml_runtime::GgmlCpuGraphBuilder<'a>,
        [token_count, n_seq, kv_span]: [usize; 3],
        [rows, positions, mask]: [&'static str; 3],
    ) -> Result<[GgmlCpuTensor<'a>; 3], GgmlCpuGraphError> {
        Ok([
            graph.new_tensor_4d_i32(token_count, 1, n_seq, 1, rows)?,
            graph.new_tensor_1d_i32(token_count * n_seq, positions)?,
            graph.new_tensor_4d_f16(kv_span, token_count, 1, n_seq, mask)?,
        ])
    }

    fn upload_prefill_positions<'a>(
        graph: &mut crate::ggml_runtime::GgmlCpuGraphBuilder<'a>,
        [row_tensor, position_tensor, attention_mask]: [GgmlCpuTensor<'a>; 3],
        [rows, rope, mask]: [&'static str; 3],
        positions: &[i32],
        mask_rows: &[usize],
        [token_count, n_seq, kv_span]: [usize; 3],
    ) -> Result<(), GgmlCpuGraphError> {
        graph.set_i32_slice(row_tensor, positions, rows)?;
        graph.set_i32_slice(position_tensor, positions, rope)?;
        let mask_bits = build_fixed_kv_attention_mask_bits_for_query_rows(
            kv_span,
            token_count,
            n_seq,
            mask_rows,
        )?;
        graph.set_f16_bits_slice(attention_mask, &mask_bits, mask)
    }

    fn run_prefill_chunk_into_reused_batched(
        &mut self,
        input: QwenResidentPrefillInput<'_>,
        token_count: usize,
        n_seq: usize,
        position_offset: usize,
        max_positions: usize,
        rope_theta: f32,
        materialize_last_hidden: bool,
    ) -> Result<Qwen3AsrLlmWholeStepOutput, GgmlCpuGraphError> {
        let dims = self.dims;
        let hidden_len = match &input {
            QwenResidentPrefillInput::Hidden(hidden) => Some(hidden.len()),
            QwenResidentPrefillInput::TokenIds { .. } => None,
        };
        let (output_tokens, _) = self.validate_prefill_inputs(
            token_count,
            n_seq,
            position_offset,
            max_positions,
            None,
            hidden_len,
        )?;
        // Prefill writes the arena through its own graph. Prepare the decode
        // input the caller will actually submit, rather than rebuilding a
        // hidden-input graph before each token-ID prompt and discarding it
        // as soon as the first generated token arrives.
        let input_kind = match &input {
            QwenResidentPrefillInput::Hidden(_) => QwenReusableDecodeInputKind::Hidden,
            QwenResidentPrefillInput::TokenIds {
                token_ids,
                audio_rows,
                audio_positions_in_chunk,
            } => {
                if n_seq != 1 || token_ids.len() != token_count {
                    return Err(GgmlCpuGraphError::UnsupportedInputs {
                        reason: "whole-decoder token prefill requires one token-id row per token",
                    });
                }
                if audio_rows.len() % dims.d_model != 0 {
                    return Err(GgmlCpuGraphError::UnsupportedInputs {
                        reason: "whole-decoder token prefill audio row width mismatch",
                    });
                }
                let audio_count = audio_rows.len() / dims.d_model;
                if audio_positions_in_chunk.len() != audio_count
                    || audio_positions_in_chunk
                        .iter()
                        .any(|&position| position >= token_count)
                    || audio_positions_in_chunk
                        .windows(2)
                        .any(|window| window[0] >= window[1])
                {
                    return Err(GgmlCpuGraphError::UnsupportedInputs {
                        reason: "whole-decoder token prefill audio positions are invalid",
                    });
                }
                let embedding =
                    self.device_token_embedding
                        .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                            reason: "whole-decoder token prefill requires a device token embedding",
                        })?;
                if token_ids
                    .iter()
                    .any(|&token_id| token_id as usize >= embedding.vocab_size)
                {
                    return Err(GgmlCpuGraphError::UnsupportedInputs {
                        reason: "whole-decoder token prefill token id exceeds vocabulary",
                    });
                }
                QwenReusableDecodeInputKind::TokenIds
            }
        };
        let serial_cpu = self.serial_cpu_resident_kv();
        if position_offset == 0
            && self
                .reuse
                .as_mut()
                .is_some_and(|graph| graph.builder().needs_lifecycle_instrumentation())
        {
            self.reuse = None;
        }
        let reseed = position_offset == 0 && self.reuse.is_some() && n_seq == 1;
        if !self.reused_graph_matches_input(n_seq, max_positions, input_kind) {
            self.rebuild_reused_batched_graph(n_seq, max_positions, rope_theta, None, input_kind)?;
        }
        if reseed {
            // A shorter follow-up request must not inherit even masked values
            // (e.g. non-finite V rows) from a previous or canceled prompt.
            if let Err(error) = self.zero_reused_batched_slot(0, max_positions) {
                self.reuse = None;
                return Err(error);
            }
        }
        let use_flash_attention = self.llm_prefill_uses_flash_attention(token_count, max_positions);

        let (positions, mask_rows) =
            Self::prefill_positions(token_count, n_seq, position_offset, true)?;

        let mut reuse = self
            .reuse
            .take()
            .expect("reuse graph was built before resident prefill");
        let result = (|| {
            let rope = GgmlRopeExtParams::qwen_neox(dims.head_dim, max_positions, rope_theta)?;
            let build_started_at = std::time::Instant::now();
            let reference_q8 = serial_cpu && reuse.resident_kv_arena_mut().needs_reference_q8();
            let resident_kv = reuse.resident_kv_arena_mut().graph_tensors();
            let mut graph = self.runner.start_graph();
            let mut hidden_upload = None;
            let mut token_upload = None;
            let mut audio_upload = None;
            let state = match input {
                QwenResidentPrefillInput::Hidden(hidden) => {
                    let hidden_tensor = graph.new_tensor_2d_f32(
                        dims.d_model,
                        output_tokens,
                        "qwen_llm_prefill_resident_hidden",
                    )?;
                    graph.set_input(hidden_tensor)?;
                    hidden_upload = Some((hidden_tensor, hidden));
                    hidden_tensor
                }
                QwenResidentPrefillInput::TokenIds {
                    token_ids,
                    audio_rows,
                    audio_positions_in_chunk,
                } => {
                    let embedding = self
                        .device_token_embedding
                        .expect("device token embedding validated before resident token prefill");
                    let token_values = token_ids
                        .iter()
                        .map(|&token_id| {
                            i32::try_from(token_id).map_err(|_| {
                                GgmlCpuGraphError::UnsupportedInputs {
                                    reason: "whole-decoder token prefill token id exceeds i32",
                                }
                            })
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    let token_tensor = graph
                        .new_tensor_1d_i32(token_count, "qwen_llm_prefill_resident_token_ids")?;
                    graph.set_input(token_tensor)?;
                    let token_rows =
                        graph.get_rows(embedding.tensor.as_graph_tensor(), token_tensor)?;
                    token_upload = Some((token_tensor, token_values));
                    if audio_rows.is_empty() {
                        token_rows
                    } else {
                        let audio_count = audio_rows.len() / dims.d_model;
                        let audio_tensor = graph.new_tensor_2d_f32(
                            dims.d_model,
                            audio_count,
                            "qwen_llm_prefill_resident_audio_rows",
                        )?;
                        let audio_indices = audio_positions_in_chunk
                            .iter()
                            .copied()
                            .map(|index| {
                                i32::try_from(index).map_err(|_| {
                                    GgmlCpuGraphError::UnsupportedInputs {
                                        reason: "whole-decoder token prefill audio index exceeds i32",
                                    }
                                })
                            })
                            .collect::<Result<Vec<_>, _>>()?;
                        let audio_indices_tensor = graph.new_tensor_1d_i32(
                            audio_count,
                            "qwen_llm_prefill_resident_audio_indices",
                        )?;
                        graph.set_input(audio_tensor)?;
                        graph.set_input(audio_indices_tensor)?;
                        let spliced =
                            graph.set_rows(token_rows, audio_tensor, audio_indices_tensor)?;
                        audio_upload = Some((
                            audio_tensor,
                            audio_rows,
                            audio_indices_tensor,
                            audio_indices,
                        ));
                        spliced
                    }
                }
            };
            let shape = [token_count, n_seq, max_positions];
            let position_inputs =
                Self::prefill_position_inputs(&mut graph, shape, Self::RESIDENT_PREFILL_NAMES)?;
            let [row_indices_tensor, positions_tensor, attention_mask] = position_inputs;
            graph.set_input(row_indices_tensor)?;
            graph.set_input(positions_tensor)?;
            graph.set_input(attention_mask)?;

            let stack = compose_llm_decoder_layer_stack(
                &mut graph,
                self.layers.len(),
                qwen_llm_stack_config(
                    dims,
                    rope,
                    self.use_native_gqa,
                    self.rms_norm_epsilon,
                    token_count,
                    n_seq,
                    use_flash_attention,
                    self.flash_attention_precision,
                    self.kv_cache_spec,
                    !serial_cpu || reference_q8,
                ),
                LlmDecoderStackInputs {
                    state,
                    row_indices: row_indices_tensor,
                    positions: positions_tensor,
                    attention_mask: Some(attention_mask),
                    kv_span: max_positions,
                    key_history_name: "qwen_llm_prefill_resident_key_history",
                    value_history_name: "qwen_llm_prefill_resident_value_history",
                },
                Some(&resident_kv),
                |layer_index| qwen_llm_layer_weights(&self.layers[layer_index], &self.arena),
                |_step, source| source,
            )?;
            let state = stack.state;
            let (output_state, output_len) = if materialize_last_hidden && n_seq == 1 {
                let final_hidden_offset = token_count
                    .checked_sub(1)
                    .and_then(|position| position.checked_mul(dims.d_model))
                    .and_then(|offset| offset.checked_mul(std::mem::size_of::<f32>()))
                    .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                        reason: "whole-decoder resident prefill final hidden offset overflow",
                    })?;
                let final_hidden = graph.view_2d(
                    state,
                    dims.d_model,
                    1,
                    dims.d_model * std::mem::size_of::<f32>(),
                    final_hidden_offset,
                )?;
                (final_hidden, dims.d_model)
            } else {
                let completion = graph.view_1d(state, 1, 0)?;
                (completion, 1)
            };
            graph.set_output(output_state)?;
            if reference_q8 {
                let mut outputs = vec![output_state];
                for &(k, v) in &stack.kv_outputs {
                    outputs.extend([k, v]);
                }
                graph.prepare_outputs_for_upload(&outputs)?;
            } else {
                graph.prepare_outputs_for_upload(&[output_state])?;
            }
            if let Some((tensor, values)) = hidden_upload {
                graph.set_f32_slice(tensor, values, "qwen_llm_prefill_resident_hidden")?;
            }
            if let Some((tensor, values)) = token_upload {
                graph.set_i32_slice(tensor, &values, "qwen_llm_prefill_resident_token_ids")?;
            }
            if let Some((audio, values, indices, index_values)) = audio_upload {
                graph.set_f32_slice(audio, values, "qwen_llm_prefill_resident_audio_rows")?;
                graph.set_i32_slice(
                    indices,
                    &index_values,
                    "qwen_llm_prefill_resident_audio_indices",
                )?;
            }
            Self::upload_prefill_positions(
                &mut graph,
                position_inputs,
                Self::RESIDENT_PREFILL_NAMES,
                &positions,
                &mask_rows,
                shape,
            )?;
            let build_micros = build_started_at.elapsed().as_micros();
            let compute_started_at = std::time::Instant::now();
            let hidden_out = if reference_q8 {
                reuse
                    .resident_kv_arena_mut()
                    .compute_with_q8_append(
                        &mut graph,
                        (output_state, output_len),
                        &stack.kv_outputs,
                        position_offset,
                        token_count,
                    )?
                    .0
            } else {
                graph.compute_output_f32(output_state, output_len)?
            };
            let compute_micros = compute_started_at.elapsed().as_micros();
            Ok(Qwen3AsrLlmWholeStepOutput {
                hidden: hidden_out,
                fused_logits: None,
                layer_kv: Vec::new(),
                build_micros,
                compute_micros,
            })
        })();
        if result.is_err() {
            // This temporary prefill graph writes into `reuse`'s resident KV
            // arena. Its own builder is ephemeral, so fail closed and propagate
            // any incomplete result to the persistent owner before cache reuse.
            reuse.mark_poisoned_after_failed_compute();
        }
        let restore_result = reuse.builder().restore_prepared_graph_allocation();
        self.reuse = Some(reuse);
        match result {
            Ok(output) => restore_result.map(|()| output),
            Err(error) => Err(error),
        }
    }

    fn run_prefill_with_history(
        &mut self,
        token_major_hidden: &[f32],
        token_count: usize,
        position_offset: usize,
        total_token_count: usize,
        layer_caches: &[Qwen3AsrLayerKvCacheState],
        rope_theta: f32,
    ) -> Result<Qwen3AsrLlmWholeStepOutput, GgmlCpuGraphError> {
        let layer_caches_by_sequence = [layer_caches];
        self.run_prefill_with_batched_history(
            token_major_hidden,
            token_count,
            1,
            position_offset,
            total_token_count,
            &layer_caches_by_sequence,
            rope_theta,
            true,
        )
    }

    fn run_prefill_with_batched_history(
        &mut self,
        sequence_major_hidden: &[f32],
        token_count: usize,
        n_seq: usize,
        position_offset: usize,
        total_token_count: usize,
        layer_caches_by_sequence: &[&[Qwen3AsrLayerKvCacheState]],
        rope_theta: f32,
        materialize_layer_kv: bool,
    ) -> Result<Qwen3AsrLlmWholeStepOutput, GgmlCpuGraphError> {
        let dims = self.dims;
        let kv_cache_spec = self.kv_cache_spec;
        let (output_tokens, expected_hidden) = self.validate_prefill_inputs(
            token_count,
            n_seq,
            position_offset,
            total_token_count,
            Some(layer_caches_by_sequence),
            Some(sequence_major_hidden.len()),
        )?;
        let (positions, mask_rows) =
            Self::prefill_positions(token_count, n_seq, position_offset, false)?;
        let rope = GgmlRopeExtParams::qwen_neox(dims.head_dim, total_token_count, rope_theta)?;
        let use_flash_attention =
            self.llm_prefill_uses_flash_attention(token_count, total_token_count);
        let build_started_at = std::time::Instant::now();
        let plan_before_upload = !materialize_layer_kv
            || (!self.runner.uses_scheduler()
                && self.runner.backend_kind() == GgmlCpuGraphBackend::Metal);
        let mut graph = self.runner.start_graph();
        let hidden_tensor =
            graph.new_tensor_2d_f32(dims.d_model, output_tokens, "qwen_llm_prefill_hidden")?;
        let shape = [token_count, n_seq, total_token_count];
        let position_inputs =
            Self::prefill_position_inputs(&mut graph, shape, Self::HOST_PREFILL_NAMES)?;
        let [row_indices_tensor, positions_tensor, attention_mask] = position_inputs;
        graph.set_input(hidden_tensor)?;
        graph.set_input(row_indices_tensor)?;
        graph.set_input(positions_tensor)?;
        graph.set_input(attention_mask)?;

        let stack = compose_llm_decoder_layer_stack(
            &mut graph,
            self.layers.len(),
            qwen_llm_stack_config(
                dims,
                rope,
                self.use_native_gqa,
                self.rms_norm_epsilon,
                token_count,
                n_seq,
                use_flash_attention,
                self.flash_attention_precision,
                kv_cache_spec,
                materialize_layer_kv,
            ),
            LlmDecoderStackInputs {
                state: hidden_tensor,
                row_indices: row_indices_tensor,
                positions: positions_tensor,
                attention_mask: Some(attention_mask),
                kv_span: total_token_count,
                key_history_name: "qwen_llm_prefill_key_history",
                value_history_name: "qwen_llm_prefill_value_history",
            },
            None,
            |layer_index| qwen_llm_layer_weights(&self.layers[layer_index], &self.arena),
            |_step, source| source,
        )?;
        let state = stack.state;
        let kv_inputs = stack.kv_inputs;
        let kv_outputs = stack.kv_outputs;
        graph.set_output(state)?;

        let mut requested: Vec<(GgmlCpuTensor, usize)> =
            Vec::with_capacity(1 + usize::from(materialize_layer_kv) * 2 * self.layers.len());
        requested.push((state, expected_hidden));
        let layer_kv_width = dims.k_width.checked_mul(output_tokens).ok_or(
            GgmlCpuGraphError::UnsupportedInputs {
                reason: "whole-decoder prefill KV output width overflow",
            },
        )?;
        if materialize_layer_kv {
            for (k, v) in &kv_outputs {
                requested.push((*k, layer_kv_width));
                requested.push((*v, layer_kv_width));
            }
        }
        let requested_tensors = requested
            .iter()
            .map(|(tensor, _)| *tensor)
            .collect::<Vec<_>>();
        // A first upload without a plan reserves every temporary in the
        // declaration. Direct Metal can reuse this storage because
        // all history inputs and materialized K/V outputs are pinned above.
        // Stateful scheduler paths must upload first to keep fixed-span
        // history alive through the prefill/decode boundary.
        if plan_before_upload {
            graph.prepare_one_shot_outputs_for_upload(&requested_tensors)?;
        }
        if env_var_truthy(QWEN3_LLM_PREFILL_ALLOCATION_PROFILE_ENV) {
            eprintln!(
                "openasr-qwen-prefill-allocation token_count={token_count} materialize_layer_kv={materialize_layer_kv} direct_graph_bytes={:?}",
                graph.prepared_direct_graph_allocation_bytes()
            );
        }

        graph.set_f32_slice(
            hidden_tensor,
            sequence_major_hidden,
            "qwen_llm_prefill_hidden",
        )?;
        Self::upload_prefill_positions(
            &mut graph,
            position_inputs,
            Self::HOST_PREFILL_NAMES,
            &positions,
            &mask_rows,
            shape,
        )?;
        // The first prefill has no host KV prefix. F32 history tensors get an
        // explicit zero-filled staging vector in `qwen_prefill_history_inputs_for_layer`.
        // Q8_0 must do the same rather than requiring a cache that only exists
        // after the prefill output has been written. A zero q8_0 block (scale
        // and quantized payload both zero) is the exact empty-history value.
        let q8_empty_history = if matches!(kv_cache_spec.host, GgmlKvElementType::Q8_0)
            && position_offset == 0
        {
            let row_nbytes = GgmlKvElementType::Q8_0
                .row_nbytes(dims.head_dim)
                .map_err(|_| GgmlCpuGraphError::UnsupportedInputs {
                    reason: "q8_0 host prefill empty history row size invalid",
                })?;
            let history_nbytes = row_nbytes
                .checked_mul(dims.kv_heads)
                .and_then(|bytes| bytes.checked_mul(total_token_count))
                .and_then(|bytes| bytes.checked_mul(n_seq))
                .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                    reason: "q8_0 host prefill empty history size overflow",
                })?;
            Some(vec![0_u8; history_nbytes])
        } else {
            None
        };
        for (layer_index, (key_history, value_history)) in kv_inputs.into_iter().enumerate() {
            match kv_cache_spec.host {
                GgmlKvElementType::F32 => {
                    let (key_values, value_values) = qwen_prefill_history_inputs_for_layer(
                        dims,
                        total_token_count,
                        n_seq,
                        layer_index,
                        position_offset,
                        layer_caches_by_sequence,
                    )?;
                    graph.set_f32_slice(
                        key_history,
                        &key_values,
                        "qwen_llm_prefill_key_history",
                    )?;
                    graph.set_f32_slice(
                        value_history,
                        &value_values,
                        "qwen_llm_prefill_value_history",
                    )?;
                }
                GgmlKvElementType::Q8_0 => {
                    // Host q8_0 stores packed rows; upload them directly into the
                    // matching q8_0 history tensors without a full f32 staging buffer.
                    if n_seq != 1 || layer_caches_by_sequence.len() != 1 {
                        return Err(GgmlCpuGraphError::UnsupportedInputs {
                            reason: "q8_0 host prefill history upload currently supports n_seq=1",
                        });
                    }
                    if position_offset == 0 {
                        let empty_history = q8_empty_history.as_deref().ok_or(
                            GgmlCpuGraphError::UnsupportedInputs {
                                reason: "q8_0 host prefill empty history was not initialized",
                            },
                        )?;
                        graph.set_bytes_slice(
                            key_history,
                            empty_history,
                            "qwen_llm_prefill_key_history",
                        )?;
                        graph.set_bytes_slice(
                            value_history,
                            empty_history,
                            "qwen_llm_prefill_value_history",
                        )?;
                    } else {
                        let cache = layer_caches_by_sequence[0].get(layer_index).ok_or(
                            GgmlCpuGraphError::UnsupportedInputs {
                                reason: "q8_0 host prefill history layer/cache count mismatch",
                            },
                        )?;
                        cache.upload_history_prefix_to_fixed_span_graph(
                            &mut graph,
                            key_history,
                            value_history,
                            position_offset,
                            total_token_count,
                            "qwen_llm_prefill_key_history",
                            "qwen_llm_prefill_value_history",
                        )?;
                    }
                }
                GgmlKvElementType::F16 => {
                    return Err(GgmlCpuGraphError::UnsupportedInputs {
                        reason: "host prefill history upload rejects f16 storage",
                    });
                }
            }
        }

        let build_micros = build_started_at.elapsed().as_micros();
        let compute_started_at = std::time::Instant::now();
        let mut outputs = graph.compute_outputs_f32(&requested)?;
        let compute_micros = compute_started_at.elapsed().as_micros();
        let hidden_out = outputs.remove(0);
        let mut layer_kv = Vec::with_capacity(if materialize_layer_kv {
            self.layers.len()
        } else {
            0
        });
        if materialize_layer_kv {
            for _ in 0..self.layers.len() {
                let k = outputs.remove(0);
                let v = outputs.remove(0);
                layer_kv.push((k, v));
            }
        }
        Ok(Qwen3AsrLlmWholeStepOutput {
            hidden: hidden_out,
            fused_logits: None,
            layer_kv,
            build_micros,
            compute_micros,
        })
    }
}

fn qwen_prefill_history_inputs_for_layer(
    dims: Qwen3AsrLlmDecodeDims,
    kv_span: usize,
    n_seq: usize,
    layer_index: usize,
    prefix_tokens: usize,
    layer_caches_by_sequence: &[&[Qwen3AsrLayerKvCacheState]],
) -> Result<(Vec<f32>, Vec<f32>), GgmlCpuGraphError> {
    let plane_elems =
        dims.k_width
            .checked_mul(kv_span)
            .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                reason: "whole-decoder prefill history plane size overflow",
            })?;
    let total_elems =
        plane_elems
            .checked_mul(n_seq)
            .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                reason: "whole-decoder prefill history tensor size overflow",
            })?;
    let mut key_values = vec![0.0_f32; total_elems];
    let mut value_values = vec![0.0_f32; total_elems];
    if prefix_tokens == 0 {
        return Ok((key_values, value_values));
    }
    if layer_caches_by_sequence.len() != n_seq {
        return Err(GgmlCpuGraphError::UnsupportedInputs {
            reason: "whole-decoder prefill history sequence count mismatch",
        });
    }
    let prefix_per_head =
        prefix_tokens
            .checked_mul(dims.head_dim)
            .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                reason: "whole-decoder prefill history prefix size overflow",
            })?;
    let target_head_stride =
        kv_span
            .checked_mul(dims.head_dim)
            .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                reason: "whole-decoder prefill history stride overflow",
            })?;
    for (sequence_index, sequence_layers) in layer_caches_by_sequence.iter().enumerate() {
        let cache =
            sequence_layers
                .get(layer_index)
                .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                    reason: "whole-decoder prefill history layer/cache count mismatch",
                })?;
        if !matches!(cache.element_type(), GgmlKvElementType::F32) {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "whole-decoder f32 prefill history helper requires host f32 KV",
            });
        }
        let history =
            cache
                .full_history_storage()
                .map_err(|_| GgmlCpuGraphError::UnsupportedInputs {
                    reason: "whole-decoder prefill history host cache storage invalid",
                })?;
        if history.head_dim != dims.head_dim || history.kv_heads != dims.kv_heads {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "whole-decoder prefill history host cache shape mismatch",
            });
        }
        if history.written_positions < prefix_tokens {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "whole-decoder prefill history requested unwritten prefix",
            });
        }
        let keys = history
            .keys_f32
            .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                reason: "whole-decoder prefill history missing f32 keys",
            })?;
        let values = history
            .values_f32
            .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                reason: "whole-decoder prefill history missing f32 values",
            })?;
        let source_head_stride = history.max_positions.checked_mul(dims.head_dim).ok_or(
            GgmlCpuGraphError::UnsupportedInputs {
                reason: "whole-decoder prefill history source stride overflow",
            },
        )?;
        let sequence_plane = sequence_index.checked_mul(plane_elems).ok_or(
            GgmlCpuGraphError::UnsupportedInputs {
                reason: "whole-decoder prefill history sequence offset overflow",
            },
        )?;
        for kv_head in 0..dims.kv_heads {
            let source_start = kv_head.checked_mul(source_head_stride).ok_or(
                GgmlCpuGraphError::UnsupportedInputs {
                    reason: "whole-decoder prefill history source offset overflow",
                },
            )?;
            let source_end = source_start.checked_add(prefix_per_head).ok_or(
                GgmlCpuGraphError::UnsupportedInputs {
                    reason: "whole-decoder prefill history source end overflow",
                },
            )?;
            let target_start = sequence_plane
                .checked_add(kv_head.checked_mul(target_head_stride).ok_or(
                    GgmlCpuGraphError::UnsupportedInputs {
                        reason: "whole-decoder prefill history target offset overflow",
                    },
                )?)
                .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                    reason: "whole-decoder prefill history target offset overflow",
                })?;
            let target_end = target_start.checked_add(prefix_per_head).ok_or(
                GgmlCpuGraphError::UnsupportedInputs {
                    reason: "whole-decoder prefill history target end overflow",
                },
            )?;
            key_values[target_start..target_end].copy_from_slice(&keys[source_start..source_end]);
            value_values[target_start..target_end]
                .copy_from_slice(&values[source_start..source_end]);
        }
    }
    Ok((key_values, value_values))
}

/// Flash everywhere it is numerically trusted: single/double-query steps
/// (VEC kernel), short KV spans (single K-tile), and CPU/Metal at every
/// width. Discrete GPU (`GgmlCpuGraphBackend::Gpu`: CUDA/HIP/Vulkan) is
/// fail-closed: the flash MMA/TILE kernel mis-handles per-query causal
/// mask + GQA when `n_query > 2` and `n_kv > 32`, so that combination
/// always swaps to `llm_naive_masked_attention`. Do not re-enable wide
/// flash on discrete GPU without a per-backend golden that covers
/// `n_query > 2 && n_kv > 32` with native GQA.
pub(super) fn qwen_llm_prefill_uses_flash_attention_for_backend(
    backend: GgmlCpuGraphBackend,
    token_count: usize,
    kv_span: usize,
) -> bool {
    if token_count <= QWEN3_LLM_FLASH_SAFE_PREFILL_QUERY_TOKENS
        || kv_span <= QWEN3_LLM_FLASH_SAFE_PREFILL_MAX_KV_TOKENS
    {
        return true;
    }
    // Metal + CPU: flash trusted at every validated width.
    // Discrete GPU lane: non-flash for the wide multi-query / long-KV case.
    !matches!(backend, GgmlCpuGraphBackend::Gpu)
}

pub(super) fn qwen_llm_safe_gpu_prefill_query_tokens_for_backend(
    backend_capabilities: crate::ggml_runtime::GgmlBackendCapabilities,
    token_count: usize,
) -> usize {
    // Discrete GPU backends share the non-flash-backed wide host-cache chunk
    // policy. Flash MMA/TILE is fail-closed for `n_query > 2 && n_kv > 32` on
    // the whole `GgmlCpuGraphBackend::Gpu` lane (see
    // `llm_prefill_uses_flash_attention`), so CUDA/HIP/Vulkan can all use the
    // same width-safe chunk without re-entering the historical serial path.
    // Metal keeps flash at every width and is selected by backend kind, not
    // by this name helper's discrete-GPU branch.
    if backend_capabilities.is_known_discrete_gpu() {
        if token_count <= QWEN3_LLM_FLASH_SAFE_PREFILL_MAX_KV_TOKENS {
            return QWEN3_LLM_DISCRETE_GPU_SHORT_PREFILL_QUERY_TOKENS;
        }
        return QWEN3_LLM_DISCRETE_GPU_NONFLASH_PREFILL_QUERY_TOKENS;
    }
    QWEN3_LLM_GPU_SAFE_PREFILL_QUERY_TOKENS
}

/// Next chunk width for a prefill loop whose backend reports
/// `prefill_chunks_require_even_width`: an odd width > 1 is trimmed down by
/// one token so every multi-token chunk stays on the fast even-width HIP
/// kernels; the loop then finishes with a fast width-1 step.
pub(crate) fn even_prefill_chunk_len(remaining: usize, chunk_size: usize) -> usize {
    let width = remaining.min(chunk_size);
    if width > 1 && width % 2 == 1 {
        width - 1
    } else {
        width
    }
}
