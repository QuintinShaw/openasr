use super::kv_seed::{
    qwen_batched_seed_written_prefix_lengths, seed_qwen_batched_resident_kv_arena,
    seed_qwen_batched_resident_kv_slot,
};
use super::{
    Qwen3AsrKvCacheCapacity, Qwen3AsrLayerKvCacheState, Qwen3AsrLlmFusedLogitsHeadHandles,
    Qwen3AsrLlmWholeDecoderGraphExecutor, Qwen3AsrLlmWholeStepOutput,
    Qwen3AsrLlmWholeStepTop1Output, QwenReusableDecodeInput, QwenReusableDecodeInputKind,
    qwen_llm_graph_context_bytes, qwen_llm_layer_weights, qwen_llm_stack_config,
};
use crate::ggml_runtime::{
    GgmlCpuGraphError, GgmlCpuTensor, GgmlRopeExtParams, GgmlStaticTensorArena,
};
use crate::models::device_greedy_token::device_top1_token_id;
use crate::nn::decoder::{
    LlmDecoderStackInputs, LlmResidentKvArena, LlmReusableDecodeGraph,
    allocate_zeroed_llm_resident_kv_arena, build_fixed_kv_attention_mask_bits,
    build_fixed_kv_attention_mask_bits_for_sequences, compose_llm_decoder_layer_stack,
};

pub(super) fn build_fused_full_logits<'a>(
    arena: &GgmlStaticTensorArena,
    logits_head: &Qwen3AsrLlmFusedLogitsHeadHandles,
    graph: &mut crate::ggml_runtime::GgmlCpuGraphBuilder<'a>,
    state: GgmlCpuTensor<'a>,
    n_seq: usize,
) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
    if n_seq != 1 {
        return Err(GgmlCpuGraphError::UnsupportedInputs {
            reason: "fused whole-decoder logits currently require n_seq=1",
        });
    }
    let normed = graph.rms_norm(state, logits_head.rms_norm_epsilon)?;
    let normed = graph.mul(normed, arena.graph_tensor(logits_head.output_norm_weight))?;
    graph.mul_mat(logits_head.output_weight.as_graph_tensor(arena), normed)
}

pub(super) fn build_fused_logits_top1<'a>(
    arena: &GgmlStaticTensorArena,
    logits_head: &Qwen3AsrLlmFusedLogitsHeadHandles,
    graph: &mut crate::ggml_runtime::GgmlCpuGraphBuilder<'a>,
    state: GgmlCpuTensor<'a>,
    n_seq: usize,
) -> Result<GgmlCpuTensor<'a>, GgmlCpuGraphError> {
    let logits = build_fused_full_logits(arena, logits_head, graph, state, n_seq)?;
    graph.top1_argmax_first_max(logits)
}

pub(super) fn validate_fused_top1_token_id(
    token_id: i32,
    vocab_size: usize,
) -> Result<u32, GgmlCpuGraphError> {
    device_top1_token_id(token_id, vocab_size)
}

impl Qwen3AsrLlmWholeDecoderGraphExecutor {
    /// Run one decode token through ALL layers in a single graph. Returns the
    /// final hidden state plus each layer's projected (K, V) for the caller to
    /// write back into the host KV caches. `layer_caches[i]` supplies layer i's
    /// history prefix (cache_position tokens) for in-graph attention.
    pub(crate) fn run_step(
        &mut self,
        hidden: &[f32],
        cache_position: usize,
        layer_caches: &[Qwen3AsrLayerKvCacheState],
        rope_theta: f32,
    ) -> Result<Qwen3AsrLlmWholeStepOutput, GgmlCpuGraphError> {
        self.run_fresh_step(hidden, cache_position, layer_caches, rope_theta, false)
    }

    fn run_fresh_step(
        &mut self,
        hidden: &[f32],
        cache_position: usize,
        layer_caches: &[Qwen3AsrLayerKvCacheState],
        rope_theta: f32,
        project_logits: bool,
    ) -> Result<Qwen3AsrLlmWholeStepOutput, GgmlCpuGraphError> {
        let dims = self.dims;
        if hidden.len() != dims.d_model {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "whole-decoder hidden width mismatch",
            });
        }
        if layer_caches.len() != self.layers.len() {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "whole-decoder layer/cache count mismatch",
            });
        }
        let total_tokens =
            cache_position
                .checked_add(1)
                .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                    reason: "whole-decoder token count overflow",
                })?;
        let row_index =
            i32::try_from(cache_position).map_err(|_| GgmlCpuGraphError::UnsupportedInputs {
                reason: "whole-decoder cache index exceeds ggml int boundary",
            })?;
        let rope_position =
            i32::try_from(cache_position).map_err(|_| GgmlCpuGraphError::UnsupportedInputs {
                reason: "whole-decoder rope position exceeds ggml int boundary",
            })?;
        let rope = GgmlRopeExtParams::qwen_neox(
            dims.head_dim,
            cache_position.saturating_add(1).max(1),
            rope_theta,
        )?;

        let build_started_at = std::time::Instant::now();
        let mut graph = self.runner.start_graph();
        let hidden_tensor = graph.new_tensor_2d_f32(dims.d_model, 1, "qwen_llm_whole_hidden")?;
        let row_indices = graph.new_tensor_1d_i32(1, "qwen_llm_whole_row_index")?;
        let positions = graph.new_tensor_1d_i32(1, "qwen_llm_whole_position")?;
        graph.set_input(hidden_tensor)?;
        graph.set_input(row_indices)?;
        graph.set_input(positions)?;

        let stack = compose_llm_decoder_layer_stack(
            &mut graph,
            self.layers.len(),
            qwen_llm_stack_config(
                dims,
                rope,
                self.use_native_gqa,
                self.rms_norm_epsilon,
                1,
                1,
                true,
                self.flash_attention_precision,
                self.kv_cache_spec,
                true,
            ),
            LlmDecoderStackInputs {
                state: hidden_tensor,
                row_indices,
                positions,
                attention_mask: None,
                kv_span: total_tokens,
                key_history_name: "qwen_llm_whole_key_history",
                value_history_name: "qwen_llm_whole_value_history",
            },
            None,
            |layer_index| qwen_llm_layer_weights(&self.layers[layer_index], &self.arena),
            |_step, source| source,
        )?;
        let state = stack.state;
        let kv_inputs = stack.kv_inputs;
        let kv_outputs = stack.kv_outputs;
        // Project in the same submission without changing KV ownership or
        // enabling persistent graphs. Output zero owns the selection evidence.
        let head = self.fused_logits_head.as_ref().filter(|_| project_logits);
        let primary = match head {
            Some(head) => (
                build_fused_full_logits(&self.arena, head, &mut graph, state, 1)?,
                head.vocab_size,
            ),
            None => (state, dims.d_model),
        };
        graph.set_output(primary.0)?;

        graph.set_f32_slice(hidden_tensor, hidden, "qwen_llm_whole_hidden")?;
        for (layer_index, (key_history, value_history)) in kv_inputs.iter().enumerate() {
            layer_caches[layer_index].upload_history_prefix_to_graph(
                &mut graph,
                *key_history,
                *value_history,
                cache_position,
                "qwen_llm_whole_key_history",
                "qwen_llm_whole_value_history",
            )?;
        }
        graph.set_i32_slice(row_indices, &[row_index], "qwen_llm_whole_row_index")?;
        graph.set_i32_slice(positions, &[rope_position], "qwen_llm_whole_position")?;

        let mut requested: Vec<(GgmlCpuTensor, usize)> =
            Vec::with_capacity(1 + 2 * self.layers.len());
        requested.push(primary);
        for (k, v) in &kv_outputs {
            requested.push((*k, dims.k_width));
            requested.push((*v, dims.v_width));
        }
        let build_micros = build_started_at.elapsed().as_micros();
        let compute_started_at = std::time::Instant::now();
        let (mut outputs, evidence) = graph
            .compute_outputs_f32_with_evidence(&requested)?
            .into_parts();
        let compute_micros = compute_started_at.elapsed().as_micros();
        let primary = outputs.remove(0);
        self.last_fused_compute_evidence = head.and(evidence);
        let (hidden_out, fused_logits) = if head.is_some() {
            (Vec::new(), Some(primary))
        } else {
            (primary, None)
        };
        let mut layer_kv = Vec::with_capacity(self.layers.len());
        for _ in 0..self.layers.len() {
            let k = outputs.remove(0);
            let v = outputs.remove(0);
            layer_kv.push((k, v));
        }
        Ok(Qwen3AsrLlmWholeStepOutput {
            hidden: hidden_out,
            fused_logits,
            layer_kv,
            build_micros,
            compute_micros,
        })
    }

    /// Single-token decode step that transparently prefers the persistent
    /// reuse graph (`run_step_reused`) whenever the backend supports it
    /// (`supports_graph_reuse`), falling back to
    /// the plain per-token graph build (`run_step`) everywhere else --
    /// byte-identical output either way. This is the one family-agnostic
    /// entry point every LLM-decoder-stage family driving this executor
    /// should call instead of `run_step` directly, so a new family gets the
    /// Metal/GPU graph-reuse speedup for free without re-deriving the
    /// reuse-eligibility branch itself.
    pub(crate) fn run_step_auto(
        &mut self,
        hidden: &[f32],
        cache_position: usize,
        layer_caches: &[Qwen3AsrLayerKvCacheState],
        capacity: Qwen3AsrKvCacheCapacity,
        rope_theta: f32,
    ) -> Result<Qwen3AsrLlmWholeStepOutput, GgmlCpuGraphError> {
        self.validate_logical_cache_capacity(layer_caches, capacity)?;
        if self.serial_cpu_resident_kv() {
            // Non-canonical embedding layouts gather on the host. Use the same
            // new-row writeback and poisoning as graph-side token lookup.
            self.run_step_reused_batched(
                hidden,
                &[cache_position],
                rope_theta,
                capacity.resident_positions(),
            )
        } else if self.supports_graph_reuse() {
            self.run_step_reused(
                hidden,
                cache_position,
                layer_caches,
                rope_theta,
                capacity.resident_positions(),
            )
        } else {
            self.run_fresh_step(hidden, cache_position, layer_caches, rope_theta, true)
        }
    }

    /// Device-token variant of [`Self::run_step_auto`]. Direct GPU lanes bind
    /// the canonical token-embedding tensor from the executor's existing
    /// pack-wide loaded context and run `get_rows` inside the persistent decode
    /// graph. CPU/scheduler paths return `None` so callers keep their existing
    /// mmap-backed host gather without changing numerical behavior.
    pub(crate) fn run_token_step_auto(
        &mut self,
        token_id: u32,
        cache_position: usize,
        layer_caches: &[Qwen3AsrLayerKvCacheState],
        capacity: Qwen3AsrKvCacheCapacity,
        rope_theta: f32,
    ) -> Result<Option<Qwen3AsrLlmWholeStepOutput>, GgmlCpuGraphError> {
        self.validate_logical_cache_capacity(layer_caches, capacity)?;
        if !self.supports_device_token_embedding() {
            return Ok(None);
        }
        self.run_token_step_reused_batched(
            &[token_id],
            &[cache_position],
            rope_theta,
            capacity.resident_positions(),
        )
        .map(Some)
    }

    pub(super) fn validate_logical_cache_capacity(
        &self,
        layer_caches: &[Qwen3AsrLayerKvCacheState],
        capacity: Qwen3AsrKvCacheCapacity,
    ) -> Result<(), GgmlCpuGraphError> {
        if layer_caches.len() != self.layers.len() {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "whole-decoder layer/cache count mismatch",
            });
        }
        if layer_caches
            .iter()
            .any(|cache| cache.max_positions() != capacity.logical_positions())
        {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "whole-decoder host KV span does not match planned logical capacity",
            });
        }
        Ok(())
    }

    /// Compute a fused device-side top-1 token from an already-materialized
    /// decoder hidden row. This avoids allocating a separate full-vocabulary
    /// logits executor after a resident prefill graph has populated its KV.
    pub(crate) fn fused_logits_top1_from_hidden(
        &mut self,
        hidden: &[f32],
    ) -> Result<Option<u32>, GgmlCpuGraphError> {
        if !self.supports_fused_top1() {
            return Ok(None);
        }
        let Some(fused_logits_head) = self.fused_logits_head.as_ref() else {
            return Ok(None);
        };
        if hidden.len() != self.dims.d_model {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "whole-decoder fused top1 hidden width mismatch",
            });
        }
        let mut graph = self.runner.start_graph();
        let hidden_tensor =
            graph.new_tensor_2d_f32(self.dims.d_model, 1, "qwen_llm_fused_logits_hidden")?;
        graph.set_input(hidden_tensor)?;
        let top1 =
            build_fused_logits_top1(&self.arena, fused_logits_head, &mut graph, hidden_tensor, 1)?;
        graph.set_output(top1)?;
        graph.set_f32_slice(hidden_tensor, hidden, "qwen_llm_fused_logits_hidden")?;
        let (ids, evidence) = graph
            .compute_output_i32_with_evidence(top1, 1)?
            .into_parts();
        self.last_fused_compute_evidence = evidence;
        let token_id = ids
            .first()
            .copied()
            .ok_or(GgmlCpuGraphError::OutputByteSizeMismatch {
                expected: std::mem::size_of::<i32>(),
                actual: 0,
            })
            .and_then(|token_id| {
                validate_fused_top1_token_id(token_id, fused_logits_head.vocab_size)
            })?;
        Ok(Some(token_id))
    }

    /// Fixed-max decode step that builds the graph ONCE into a persistent session
    /// and re-runs it every token, refreshing only the inputs (P9 graph reuse).
    /// The KV history is the full max_positions span with an additive f16 mask
    /// (0 for valid rows, -inf above) so the graph shape is constant and the
    /// build and Metal command-buffer encode are amortized across all decode tokens.
    /// Byte-identical to the growing-KV `run_step`; used on the Metal/scheduler
    /// path only (see `supports_graph_reuse`).
    pub(crate) fn run_step_reused(
        &mut self,
        hidden: &[f32],
        cache_position: usize,
        layer_caches: &[Qwen3AsrLayerKvCacheState],
        rope_theta: f32,
        max_positions: usize,
    ) -> Result<Qwen3AsrLlmWholeStepOutput, GgmlCpuGraphError> {
        if layer_caches.len() != self.layers.len() {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "whole-decoder layer/cache count mismatch",
            });
        }
        self.run_hidden_resident_step(hidden, cache_position, rope_theta, max_positions)
    }

    pub(crate) fn run_single_slot_hidden_reused(
        &mut self,
        hidden: &[f32],
        cache_position: usize,
        rope_theta: f32,
        max_positions: usize,
    ) -> Result<Qwen3AsrLlmWholeStepOutput, GgmlCpuGraphError> {
        if self.serial_cpu_resident_kv() {
            self.run_step_reused_batched(hidden, &[cache_position], rope_theta, max_positions)
        } else {
            self.run_hidden_resident_step(hidden, cache_position, rope_theta, max_positions)
        }
    }

    fn run_hidden_resident_step(
        &mut self,
        hidden: &[f32],
        cache_position: usize,
        rope_theta: f32,
        max_positions: usize,
    ) -> Result<Qwen3AsrLlmWholeStepOutput, GgmlCpuGraphError> {
        let dims = self.dims;
        let n_seq = 1;
        if hidden.len() != dims.d_model {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "whole-decoder hidden width mismatch",
            });
        }
        let total_tokens =
            cache_position
                .checked_add(1)
                .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                    reason: "whole-decoder token count overflow",
                })?;
        if max_positions < total_tokens {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "whole-decoder fixed KV span smaller than current token count",
            });
        }
        let row_index =
            i32::try_from(cache_position).map_err(|_| GgmlCpuGraphError::UnsupportedInputs {
                reason: "whole-decoder cache index exceeds ggml int boundary",
            })?;
        let rope_position =
            i32::try_from(cache_position).map_err(|_| GgmlCpuGraphError::UnsupportedInputs {
                reason: "whole-decoder rope position exceeds ggml int boundary",
            })?;

        let needs_build = self
            .reuse
            .as_ref()
            .map(|reuse| {
                reuse.is_poisoned() || reuse.max_positions != max_positions || reuse.n_seq != n_seq
            })
            .unwrap_or(true);
        if needs_build {
            // n_ctx_orig is ignored (ext_factor=0); the rope position is supplied
            // by the `positions` input, so a constant here keeps the graph reusable.
            let rope = GgmlRopeExtParams::qwen_neox(dims.head_dim, max_positions, rope_theta)?;
            // S5: allocate device-resident per-layer KV in a persistent arena,
            // sized to the full max_positions span and zero-initialized so masked
            // (unwritten) positions never feed NaN/inf into flash-attn. The graph's
            // `set_rows` writes accumulate into this buffer across decode steps, so
            // there is no per-step host upload of the growing KV prefix.
            let resident_kv_arena = allocate_zeroed_llm_resident_kv_arena(
                &self.runner,
                self.layers.len(),
                dims.head_dim,
                max_positions,
                dims.kv_heads,
                n_seq,
                "qwen_llm_resident_kv",
                self.kv_cache_spec,
            )?;

            self.install_reused_graph(
                n_seq,
                max_positions,
                rope,
                QwenReusableDecodeInputKind::Hidden,
                resident_kv_arena,
            )?;
        }

        let reuse = self.reuse.as_mut().expect("reuse graph built above");
        let hidden_tensor = reuse
            .hidden_tensor
            .expect("serial hidden-input reuse graph built above");
        let row_indices = reuse.row_indices;
        let positions = reuse.positions;
        let attention_mask = reuse.attention_mask;
        let state = reuse.state;
        let graph = reuse.builder();

        graph.set_f32_slice(hidden_tensor, hidden, "qwen_llm_reuse_hidden")?;
        // The persistent graph writes KV in place. Mask the still-unused
        // rows without uploading or reading back the established prefix.
        let mask_bits = build_fixed_kv_attention_mask_bits(max_positions, total_tokens)?;
        graph.set_f16_bits_slice(attention_mask, &mask_bits, "qwen_llm_reuse_self_mask")?;
        graph.set_i32_slice(row_indices, &[row_index], "qwen_llm_reuse_row_index")?;
        graph.set_i32_slice(positions, &[rope_position], "qwen_llm_reuse_position")?;

        let compute_started_at = std::time::Instant::now();
        let hidden_out = graph.compute_output_f32(state, dims.d_model)?;
        let compute_micros = compute_started_at.elapsed().as_micros();
        Ok(Qwen3AsrLlmWholeStepOutput {
            hidden: hidden_out,
            fused_logits: None,
            layer_kv: Vec::new(),
            build_micros: 0,
            compute_micros,
        })
    }

    /// Fixed-max reusable decode for a static micro-batch. `hidden` is packed as
    /// `[d_model, n_seq]`; `cache_positions[i]` is the row/RoPE position for slot
    /// `i`. This is the graph-level entry point the serve-mode owner thread uses
    /// after it has packed active slots.
    pub(crate) fn run_step_reused_batched(
        &mut self,
        hidden: &[f32],
        cache_positions: &[usize],
        rope_theta: f32,
        max_positions: usize,
    ) -> Result<Qwen3AsrLlmWholeStepOutput, GgmlCpuGraphError> {
        self.run_step_reused_batched_inner(
            QwenReusableDecodeInput::Hidden(hidden),
            cache_positions,
            rope_theta,
            max_positions,
            None,
        )
    }

    pub(crate) fn run_token_step_reused_batched(
        &mut self,
        token_ids: &[u32],
        cache_positions: &[usize],
        rope_theta: f32,
        max_positions: usize,
    ) -> Result<Qwen3AsrLlmWholeStepOutput, GgmlCpuGraphError> {
        self.run_step_reused_batched_inner(
            QwenReusableDecodeInput::TokenIds(token_ids),
            cache_positions,
            rope_theta,
            max_positions,
            None,
        )
    }

    pub(crate) fn run_token_step_reused_batched_seeded(
        &mut self,
        token_ids: &[u32],
        cache_positions: &[usize],
        seeded_layer_kv_by_sequence: &[&[Qwen3AsrLayerKvCacheState]],
        rope_theta: f32,
        max_positions: usize,
    ) -> Result<Qwen3AsrLlmWholeStepOutput, GgmlCpuGraphError> {
        self.run_step_reused_batched_inner(
            QwenReusableDecodeInput::TokenIds(token_ids),
            cache_positions,
            rope_theta,
            max_positions,
            Some(seeded_layer_kv_by_sequence),
        )
    }

    pub(crate) fn run_token_step_reused_batched_top1(
        &mut self,
        token_ids: &[u32],
        cache_positions: &[usize],
        rope_theta: f32,
        max_positions: usize,
    ) -> Result<Qwen3AsrLlmWholeStepTop1Output, GgmlCpuGraphError> {
        self.run_step_reused_batched_top1_inner(
            QwenReusableDecodeInput::TokenIds(token_ids),
            cache_positions,
            rope_theta,
            max_positions,
            None,
        )
    }

    /// Rebuild the reusable batched graph and seed resident KV without executing
    /// a token step. This lets owner threads migrate a live batch to a different
    /// `n_seq` while preserving the boundary invariant: resident KV contains the
    /// prompt plus every generated token except the current last token.
    pub(crate) fn reset_reused_batched_seeded(
        &mut self,
        seeded_layer_kv_by_sequence: &[&[Qwen3AsrLayerKvCacheState]],
        rope_theta: f32,
        max_positions: usize,
    ) -> Result<(), GgmlCpuGraphError> {
        let n_seq = seeded_layer_kv_by_sequence.len();
        if n_seq == 0 {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "whole-decoder n_seq must be positive",
            });
        }
        let prefix_lengths = qwen_batched_seed_written_prefix_lengths(seeded_layer_kv_by_sequence)?;
        self.rebuild_reused_batched_graph(
            n_seq,
            max_positions,
            rope_theta,
            Some((&prefix_lengths, seeded_layer_kv_by_sequence)),
            QwenReusableDecodeInputKind::Hidden,
        )
    }

    pub(crate) fn seed_reused_batched_slot(
        &mut self,
        slot_index: usize,
        cache_position: usize,
        layer_kv: &[Qwen3AsrLayerKvCacheState],
        max_positions: usize,
    ) -> Result<(), GgmlCpuGraphError> {
        let dims = self.dims;
        let reuse = self
            .reuse
            .as_mut()
            .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                reason: "whole-decoder batched reuse graph is not initialized",
            })?;
        if reuse.is_poisoned() {
            return Err(GgmlCpuGraphError::GraphSessionPoisoned);
        }
        if reuse.max_positions != max_positions {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "whole-decoder batched reuse max-position mismatch",
            });
        }
        if slot_index >= reuse.n_seq {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "whole-decoder batched reuse slot index out of range",
            });
        }
        seed_qwen_batched_resident_kv_slot(
            reuse.resident_kv_arena_mut(),
            dims.head_dim,
            max_positions,
            dims.kv_heads,
            slot_index,
            cache_position,
            layer_kv,
            self.kv_cache_spec.resident,
        )
    }

    pub(crate) fn zero_reused_batched_slot(
        &mut self,
        slot_index: usize,
        max_positions: usize,
    ) -> Result<(), GgmlCpuGraphError> {
        let reuse = self
            .reuse
            .as_mut()
            .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                reason: "whole-decoder batched reuse graph is not initialized",
            })?;
        if reuse.is_poisoned() {
            return Err(GgmlCpuGraphError::GraphSessionPoisoned);
        }
        if reuse.max_positions != max_positions {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "whole-decoder batched reuse max-position mismatch",
            });
        }
        reuse.resident_kv_arena_mut().clear_slot(slot_index)
    }

    pub(super) fn rebuild_reused_batched_graph(
        &mut self,
        n_seq: usize,
        max_positions: usize,
        rope_theta: f32,
        seed: Option<(&[usize], &[&[Qwen3AsrLayerKvCacheState]])>,
        input_kind: QwenReusableDecodeInputKind,
    ) -> Result<(), GgmlCpuGraphError> {
        self.require_native_gqa_for_multi_sequence(n_seq)?;
        if n_seq == 0 {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "whole-decoder n_seq must be positive",
            });
        }
        let dims = self.dims;
        let rope = GgmlRopeExtParams::qwen_neox(dims.head_dim, max_positions, rope_theta)?;
        // Switching the persistent graph from host-hidden input to token-id
        // input must preserve the prompt/generated KV already resident on the
        // device. Reuse the arena when only the graph input contract changes;
        // shape changes, poison, and explicit seeds allocate a fresh arena.
        let reusable_arena = if seed.is_none()
            && self.reuse.as_ref().is_some_and(|reuse| {
                !reuse.is_poisoned() && reuse.n_seq == n_seq && reuse.max_positions == max_positions
            }) {
            self.reuse
                .take()
                .map(LlmReusableDecodeGraph::into_resident_kv_arena)
        } else {
            self.reuse = None;
            None
        };
        let mut resident_kv_arena = match reusable_arena {
            Some(arena) => arena,
            None => allocate_zeroed_llm_resident_kv_arena(
                &self.runner,
                self.layers.len(),
                dims.head_dim,
                max_positions,
                dims.kv_heads,
                n_seq,
                "qwen_llm_resident_kv",
                self.kv_cache_spec,
            )?,
        };
        if let Some((prefix_lengths, seed_layers)) = seed {
            seed_qwen_batched_resident_kv_arena(
                &mut resident_kv_arena,
                dims.head_dim,
                max_positions,
                dims.kv_heads,
                prefix_lengths,
                seed_layers,
                self.kv_cache_spec.resident,
            )?;
        }

        self.install_reused_graph(n_seq, max_positions, rope, input_kind, resident_kv_arena)
    }

    // Both paths assemble the same decode graph. Callers retain their own
    // policy for replacing the previous graph and seeding the KV arena.
    pub(super) fn install_reused_graph(
        &mut self,
        n_seq: usize,
        max_positions: usize,
        rope: GgmlRopeExtParams,
        input_kind: QwenReusableDecodeInputKind,
        resident_kv_arena: LlmResidentKvArena,
    ) -> Result<(), GgmlCpuGraphError> {
        let dims = self.dims;
        let mut session = self
            .runner
            .start_persistent_graph_session(qwen_llm_graph_context_bytes())?;
        let graph = session.builder();
        let (hidden_tensor, token_ids, input_state) = match input_kind {
            QwenReusableDecodeInputKind::Hidden => {
                let hidden =
                    graph.new_tensor_2d_f32(dims.d_model, n_seq, "qwen_llm_reuse_hidden")?;
                graph.set_input(hidden)?;
                (Some(hidden), None, hidden)
            }
            QwenReusableDecodeInputKind::TokenIds => {
                let embedding =
                    self.device_token_embedding
                        .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                            reason: "whole-decoder device token embedding is not configured",
                        })?;
                let token_ids = graph.new_tensor_1d_i32(n_seq, "qwen_llm_reuse_token_ids")?;
                graph.set_input(token_ids)?;
                let state = graph.get_rows(embedding.tensor.as_graph_tensor(), token_ids)?;
                (None, Some(token_ids), state)
            }
        };
        let row_indices_tensor =
            graph.new_tensor_4d_i32(1, 1, n_seq, 1, "qwen_llm_reuse_row_index")?;
        let positions = graph.new_tensor_1d_i32(n_seq, "qwen_llm_reuse_position")?;
        let attention_mask =
            graph.new_tensor_4d_f16(max_positions, 1, 1, n_seq, "qwen_llm_reuse_self_mask")?;
        graph.set_input(row_indices_tensor)?;
        graph.set_input(positions)?;
        graph.set_input(attention_mask)?;
        let resident_kv = resident_kv_arena.graph_tensors();
        let reference_q8 = self.serial_cpu_resident_kv() && resident_kv_arena.needs_reference_q8();
        let stack = compose_llm_decoder_layer_stack(
            graph,
            self.layers.len(),
            qwen_llm_stack_config(
                dims,
                rope,
                self.use_native_gqa,
                self.rms_norm_epsilon,
                1,
                n_seq,
                true,
                self.flash_attention_precision,
                self.kv_cache_spec,
                !self.serial_cpu_resident_kv() || reference_q8,
            ),
            LlmDecoderStackInputs {
                state: input_state,
                row_indices: row_indices_tensor,
                positions,
                attention_mask: Some(attention_mask),
                kv_span: max_positions,
                key_history_name: "qwen_llm_reuse_key_history",
                value_history_name: "qwen_llm_reuse_value_history",
            },
            Some(&resident_kv),
            |layer_index| qwen_llm_layer_weights(&self.layers[layer_index], &self.arena),
            |_step, source| source,
        )?;
        let state = stack.state;
        let top1 = self
            .fused_logits_head
            .as_ref()
            .filter(|_| n_seq == 1 && self.supports_fused_top1())
            .map(|logits_head| {
                build_fused_logits_top1(&self.arena, logits_head, graph, state, n_seq)
            })
            .transpose()?;
        let fused_logits = if n_seq == 1 && top1.is_none() {
            self.fused_logits_head
                .as_ref()
                .map(|head| build_fused_full_logits(&self.arena, head, graph, state, n_seq))
                .transpose()?
        } else {
            None
        };
        let mut prepared_outputs = Vec::new();
        if !self.serial_cpu_resident_kv() || (top1.is_none() && fused_logits.is_none()) {
            prepared_outputs.push(state);
        }
        prepared_outputs.extend(top1);
        prepared_outputs.extend(fused_logits);
        for &output in &prepared_outputs {
            graph.set_output(output)?;
        }
        if reference_q8 {
            for &(k, v) in &stack.kv_outputs {
                prepared_outputs.extend([k, v]);
            }
        }
        graph.prepare_outputs_for_upload(&prepared_outputs)?;
        self.reuse = Some(LlmReusableDecodeGraph::new(
            session,
            resident_kv_arena,
            max_positions,
            n_seq,
            hidden_tensor,
            token_ids,
            row_indices_tensor,
            positions,
            attention_mask,
            state,
            top1,
            fused_logits,
            if reference_q8 {
                stack.kv_outputs
            } else {
                Vec::new()
            },
        ));
        Ok(())
    }

    fn prepare_reused_batched_step(
        &mut self,
        input: QwenReusableDecodeInput<'_>,
        cache_positions: &[usize],
        rope_theta: f32,
        max_positions: usize,
        seeded_layer_kv_by_sequence: Option<&[&[Qwen3AsrLayerKvCacheState]]>,
    ) -> Result<usize, GgmlCpuGraphError> {
        let dims = self.dims;
        let n_seq = cache_positions.len();
        self.require_native_gqa_for_multi_sequence(n_seq)?;
        if n_seq == 0 {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "whole-decoder n_seq must be positive",
            });
        }
        let expected_hidden =
            dims.d_model
                .checked_mul(n_seq)
                .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                    reason: "whole-decoder hidden width overflow",
                })?;
        let input_kind = input.kind();
        let token_ids_i32 = match input {
            QwenReusableDecodeInput::Hidden(hidden) => {
                if hidden.len() != expected_hidden {
                    return Err(GgmlCpuGraphError::UnsupportedInputs {
                        reason: "whole-decoder hidden width mismatch",
                    });
                }
                None
            }
            QwenReusableDecodeInput::TokenIds(token_ids) => {
                let embedding =
                    self.device_token_embedding
                        .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                            reason: "whole-decoder device token embedding is not configured",
                        })?;
                if token_ids.len() != n_seq {
                    return Err(GgmlCpuGraphError::UnsupportedInputs {
                        reason: "whole-decoder token-id batch width mismatch",
                    });
                }
                Some(
                    token_ids
                        .iter()
                        .map(|&token_id| {
                            if usize::try_from(token_id).ok().is_none_or(|token_id| {
                                token_id >= embedding.vocab_size
                            }) {
                                return Err(GgmlCpuGraphError::UnsupportedInputs {
                                    reason: "whole-decoder token id is outside the embedding vocabulary",
                                });
                            }
                            i32::try_from(token_id).map_err(|_| {
                                GgmlCpuGraphError::UnsupportedInputs {
                                    reason: "whole-decoder token id exceeds ggml int boundary",
                                }
                            })
                        })
                        .collect::<Result<Vec<_>, _>>()?,
                )
            }
        };

        let mut total_tokens_by_sequence = Vec::with_capacity(n_seq);
        let mut row_indices = Vec::with_capacity(n_seq);
        let mut rope_positions = Vec::with_capacity(n_seq);
        for &cache_position in cache_positions {
            let total_tokens =
                cache_position
                    .checked_add(1)
                    .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                        reason: "whole-decoder token count overflow",
                    })?;
            if max_positions < total_tokens {
                return Err(GgmlCpuGraphError::UnsupportedInputs {
                    reason: "whole-decoder fixed KV span smaller than current token count",
                });
            }
            row_indices.push(i32::try_from(cache_position).map_err(|_| {
                GgmlCpuGraphError::UnsupportedInputs {
                    reason: "whole-decoder cache index exceeds ggml int boundary",
                }
            })?);
            rope_positions.push(i32::try_from(cache_position).map_err(|_| {
                GgmlCpuGraphError::UnsupportedInputs {
                    reason: "whole-decoder rope position exceeds ggml int boundary",
                }
            })?);
            total_tokens_by_sequence.push(total_tokens);
        }
        if let Some(seed) = seeded_layer_kv_by_sequence
            && seed.len() != n_seq
        {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "whole-decoder batched KV seed sequence count mismatch",
            });
        }

        let needs_build = !self.reused_graph_matches_input(n_seq, max_positions, input_kind)
            || seeded_layer_kv_by_sequence.is_some();
        if needs_build {
            let seed =
                seeded_layer_kv_by_sequence.map(|seed_layers| (cache_positions, seed_layers));
            self.rebuild_reused_batched_graph(n_seq, max_positions, rope_theta, seed, input_kind)?;
        }

        let reuse = self.reuse.as_mut().expect("reuse graph built above");
        let hidden_tensor = reuse.hidden_tensor;
        let token_ids_tensor = reuse.token_ids;
        let row_indices_tensor = reuse.row_indices;
        let positions = reuse.positions;
        let attention_mask = reuse.attention_mask;
        let graph = reuse.builder();

        match input {
            QwenReusableDecodeInput::Hidden(hidden) => {
                let hidden_tensor = hidden_tensor.ok_or(GgmlCpuGraphError::UnsupportedInputs {
                    reason: "whole-decoder hidden-input graph is missing its input tensor",
                })?;
                graph.set_f32_slice(hidden_tensor, hidden, "qwen_llm_reuse_hidden")?;
            }
            QwenReusableDecodeInput::TokenIds(_) => {
                let token_ids = token_ids_tensor.ok_or(GgmlCpuGraphError::UnsupportedInputs {
                    reason: "whole-decoder token-input graph is missing its input tensor",
                })?;
                graph.set_i32_slice(
                    token_ids,
                    token_ids_i32
                        .as_deref()
                        .expect("token input validated above"),
                    "qwen_llm_reuse_token_ids",
                )?;
            }
        }
        let mask_bits = build_fixed_kv_attention_mask_bits_for_sequences(
            max_positions,
            &total_tokens_by_sequence,
        )?;
        graph.set_f16_bits_slice(attention_mask, &mask_bits, "qwen_llm_reuse_self_mask")?;
        graph.set_i32_slice(row_indices_tensor, &row_indices, "qwen_llm_reuse_row_index")?;
        graph.set_i32_slice(positions, &rope_positions, "qwen_llm_reuse_position")?;

        Ok(expected_hidden)
    }

    fn run_step_reused_batched_inner(
        &mut self,
        input: QwenReusableDecodeInput<'_>,
        cache_positions: &[usize],
        rope_theta: f32,
        max_positions: usize,
        seeded_layer_kv_by_sequence: Option<&[&[Qwen3AsrLayerKvCacheState]]>,
    ) -> Result<Qwen3AsrLlmWholeStepOutput, GgmlCpuGraphError> {
        let n_seq = cache_positions.len();
        let expected_hidden = self.prepare_reused_batched_step(
            input,
            cache_positions,
            rope_theta,
            max_positions,
            seeded_layer_kv_by_sequence,
        )?;
        let reuse = self.reuse.as_mut().expect("reuse graph prepared above");
        let state = reuse.state;
        let fused_logits_tensor = reuse.fused_logits;
        let fused_vocab = self.fused_logits_head.as_ref().map(|head| head.vocab_size);
        let compute_started_at = std::time::Instant::now();
        let (hidden_out, fused_logits) =
            if let (Some(logits_tensor), Some(vocab_size)) = (fused_logits_tensor, fused_vocab) {
                let expected_logits =
                    vocab_size
                        .checked_mul(n_seq)
                        .ok_or(GgmlCpuGraphError::UnsupportedInputs {
                            reason: "fused logits width overflow",
                        })?;
                let (logits, evidence) =
                    reuse.compute_step(logits_tensor, expected_logits, cache_positions[0])?;
                self.last_fused_compute_evidence = evidence;
                (Vec::new(), Some(logits))
            } else {
                self.last_fused_compute_evidence = None;
                (
                    reuse
                        .compute_step(state, expected_hidden, cache_positions[0])?
                        .0,
                    None,
                )
            };
        let compute_micros = compute_started_at.elapsed().as_micros();
        Ok(Qwen3AsrLlmWholeStepOutput {
            hidden: hidden_out,
            fused_logits,
            layer_kv: Vec::new(),
            build_micros: 0,
            compute_micros,
        })
    }

    fn run_step_reused_batched_top1_inner(
        &mut self,
        input: QwenReusableDecodeInput<'_>,
        cache_positions: &[usize],
        rope_theta: f32,
        max_positions: usize,
        seeded_layer_kv_by_sequence: Option<&[&[Qwen3AsrLayerKvCacheState]]>,
    ) -> Result<Qwen3AsrLlmWholeStepTop1Output, GgmlCpuGraphError> {
        if self.fused_logits_head.is_none() {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "whole-decoder fused logits head is not configured",
            });
        }
        let vocab_size = self
            .fused_logits_head
            .as_ref()
            .expect("checked above")
            .vocab_size;
        let n_seq = cache_positions.len();
        if n_seq != 1 {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "whole-decoder fused top1 currently requires n_seq=1",
            });
        }
        self.prepare_reused_batched_step(
            input,
            cache_positions,
            rope_theta,
            max_positions,
            seeded_layer_kv_by_sequence,
        )?;
        let reuse = self.reuse.as_mut().expect("reuse graph prepared above");
        let top1 = reuse.top1.ok_or(GgmlCpuGraphError::UnsupportedInputs {
            reason: "whole-decoder fused top1 output was not prepared",
        })?;
        let graph = reuse.builder();

        let (token_ids, evidence) = graph
            .compute_output_i32_with_evidence(top1, 1)?
            .into_parts();
        self.last_fused_compute_evidence = evidence;
        let token_id = token_ids
            .first()
            .copied()
            .ok_or(GgmlCpuGraphError::OutputByteSizeMismatch {
                expected: std::mem::size_of::<i32>(),
                actual: 0,
            })
            .and_then(|token_id| validate_fused_top1_token_id(token_id, vocab_size))?;
        Ok(Qwen3AsrLlmWholeStepTop1Output { token_id })
    }
}
