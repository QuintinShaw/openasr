//! Request-local KV for a Qwen-shaped fresh graph. The graph owns weights and
//! temporary tensors; the slot owns the one authoritative backend KV buffer.
#[cfg(test)]
use super::QwenReusableDecodeInputKind;
use super::{
    Qwen3AsrLlmWholeDecoderGraphExecutor, Qwen3AsrLlmWholeStepOutput, qwen_llm_layer_weights,
    qwen_llm_stack_config,
};
use crate::ggml_runtime::{GgmlCpuGraphError, GgmlRopeExtParams};
#[cfg(test)]
use crate::nn::decoder::LlmReusableDecodeGraph;
use crate::nn::decoder::{
    LlmDecoderStackInputs, LlmKvCacheSpec, LlmResidentKvArena,
    allocate_zeroed_llm_resident_kv_arena, compose_llm_decoder_layer_stack, last_token_hidden_view,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SlotId(pub(crate) u32);

impl SlotId {
    pub(crate) const SINGLE: Self = Self(0);
}

pub(crate) struct FreshSlotKv {
    id: SlotId,
    spec: LlmKvCacheSpec,
    limit: usize,
    written: usize,
    state: Option<SlotGraph>,
}

enum SlotGraph {
    Fresh(Box<LlmResidentKvArena>),
    #[cfg(test)]
    Reusable(Box<LlmReusableDecodeGraph>),
}

impl SlotGraph {
    fn into_fresh(self) -> Box<LlmResidentKvArena> {
        #[cfg(not(test))]
        let Self::Fresh(arena) = self;
        #[cfg(test)]
        let arena = match self {
            Self::Fresh(arena) => arena,
            Self::Reusable(graph) => Box::new(graph.into_resident_kv_arena()),
        };
        arena
    }
}

impl FreshSlotKv {
    #[cfg(test)]
    pub(crate) fn backend_bytes(&mut self) -> Option<u64> {
        let arena = match self.state.as_mut()? {
            SlotGraph::Fresh(arena) => arena.as_mut(),
            SlotGraph::Reusable(graph) => graph.resident_kv_arena_mut(),
        };
        arena.arena.backend_buffer_capacity_bytes()
    }
}

impl Qwen3AsrLlmWholeDecoderGraphExecutor {
    pub(crate) fn new_fresh_slot_kv(
        &self,
        id: SlotId,
        limit: usize,
    ) -> Result<FreshSlotKv, GgmlCpuGraphError> {
        // Preserve the old fresh route's attention input precision. On the
        // ordinary CPU lane it is Q8, not a function of the pack's weight tier.
        let spec = LlmKvCacheSpec {
            resident: self.kv_cache_spec.host,
            ..self.kv_cache_spec
        };
        let dims = self.dims;
        let arena = allocate_zeroed_llm_resident_kv_arena(
            &self.runner,
            self.layers.len(),
            dims.head_dim,
            limit,
            dims.kv_heads,
            1,
            "causal_lm_fresh_slot",
            spec,
        )?;
        Ok(FreshSlotKv {
            id,
            spec,
            limit,
            written: 0,
            state: Some(SlotGraph::Fresh(Box::new(arena))),
        })
    }

    pub(crate) fn run_fresh_slot(
        &mut self,
        slot: &mut FreshSlotKv,
        id: SlotId,
        start: usize,
        hidden: &[f32],
        project_logits: bool,
        rope_theta: f32,
    ) -> Result<Qwen3AsrLlmWholeStepOutput, GgmlCpuGraphError> {
        let dims = self.dims;
        let invalid = || GgmlCpuGraphError::UnsupportedInputs {
            reason: "fresh KV append must match the slot and its written prefix",
        };
        if slot.id != id
            || start != slot.written
            || !hidden.len().is_multiple_of(dims.d_model)
            || hidden.is_empty()
        {
            return Err(invalid());
        }
        let queries = hidden.len() / dims.d_model;
        let end = start
            .checked_add(queries)
            .filter(|&end| end <= slot.limit)
            .ok_or_else(invalid)?;
        let span = i32::try_from(end).map_err(|_| invalid())?;
        let pos: Vec<i32> = (i32::try_from(start).map_err(|_| invalid())?..span).collect();
        let rope = GgmlRopeExtParams::qwen_neox(dims.head_dim, end, rope_theta)?;
        let use_flash = super::prefill::qwen_llm_prefill_uses_flash_attention_for_backend(
            self.runner.backend_kind(),
            queries,
            end,
        );
        let mut arena = slot
            .state
            .take()
            .ok_or(GgmlCpuGraphError::GraphSessionPoisoned)?
            .into_fresh();
        let reference = arena.needs_reference_q8();
        let head = self.fused_logits_head.as_ref().filter(|_| project_logits);
        let mut graph = self.runner.start_graph();
        let resident = arena.graph_tensors_for_prefix(&graph, end)?;
        let input = graph.new_tensor_2d_f32(dims.d_model, queries, "causal_llm_input")?;
        let indices = graph.new_tensor_1d_i32(queries, "causal_llm_kv_rows")?;
        let positions = graph.new_tensor_1d_i32(queries, "causal_llm_positions")?;
        let mask = (queries > 1)
            .then(|| graph.new_tensor_4d_f16(end, queries, 1, 1, "causal_llm_mask"))
            .transpose()?;
        for t in [input, indices, positions].into_iter().chain(mask) {
            graph.set_input(t)?;
        }
        let stack = compose_llm_decoder_layer_stack(
            &mut graph,
            self.layers.len(),
            qwen_llm_stack_config(
                dims,
                rope,
                self.use_native_gqa,
                self.rms_norm_epsilon,
                queries,
                1,
                use_flash,
                self.flash_attention_precision,
                slot.spec,
                reference,
            ),
            LlmDecoderStackInputs {
                state: input,
                row_indices: indices,
                positions,
                attention_mask: mask,
                kv_span: end,
                key_history_name: "causal_llm_key",
                value_history_name: "causal_llm_value",
            },
            Some(&resident),
            |i| qwen_llm_layer_weights(&self.layers[i], &self.arena),
            |_, e| e,
        )?;
        let last = last_token_hidden_view(&graph, stack.state, dims.d_model, queries)?;
        let primary = if let Some(head) = head {
            (
                super::step::build_fused_full_logits(&self.arena, head, &mut graph, last, 1)?,
                head.vocab_size,
            )
        } else {
            (last, dims.d_model)
        };
        graph.set_output(primary.0)?;
        let mut outputs = Vec::with_capacity(1 + stack.kv_outputs.len() * 2);
        outputs.push(primary.0);
        if reference {
            outputs.extend(stack.kv_outputs.iter().flat_map(|&(k, v)| [k, v]));
        }
        graph.prepare_one_shot_outputs_for_upload(&outputs)?;
        graph.set_f32_slice(input, hidden, "causal_llm_input")?;
        graph.set_i32_slice(indices, &pos, "causal_llm_kv_rows")?;
        graph.set_i32_slice(positions, &pos, "causal_llm_positions")?;
        if let Some(mask) = mask {
            let rows: Vec<usize> = (start..end).collect();
            let bits = crate::nn::decoder::build_fixed_kv_attention_mask_bits_for_query_rows(
                end, queries, 1, &rows,
            )?;
            graph.set_f16_bits_slice(mask, &bits, "causal_llm_mask")?;
        }
        let (values, evidence) = if reference {
            arena.compute_with_q8_append(&mut graph, primary, &stack.kv_outputs, start, queries)?
        } else {
            graph
                .compute_output_f32_with_evidence(primary.0, primary.1)?
                .into_parts()
        };
        drop(graph);
        self.last_fused_compute_evidence = head.and(evidence);
        slot.written = end;
        slot.state = Some(SlotGraph::Fresh(arena));
        let (hidden, fused_logits) = if head.is_some() {
            (Vec::new(), Some(values))
        } else {
            (values, None)
        };
        Ok(Qwen3AsrLlmWholeStepOutput {
            hidden,
            fused_logits,
            layer_kv: Vec::new(),
            build_micros: 0,
            compute_micros: 0,
        })
    }

    /// Bind the existing prefix to the fixed-shape decode graph. The slot owns
    /// the graph (and therefore the arena) between steps, not the weight actor.
    #[cfg(test)]
    pub(crate) fn run_reusable_slot_step(
        &mut self,
        slot: &mut FreshSlotKv,
        id: SlotId,
        position: usize,
        hidden: &[f32],
        rope_theta: f32,
    ) -> Result<Qwen3AsrLlmWholeStepOutput, GgmlCpuGraphError> {
        if id != slot.id
            || position != slot.written
            || position >= slot.limit
            || hidden.len() != self.dims.d_model
            || slot.spec.resident != self.kv_cache_spec.resident
            || self.reuse.is_some()
        {
            return Err(GgmlCpuGraphError::UnsupportedInputs {
                reason: "reusable graph cannot bind this single-slot prefix",
            });
        }
        let state = slot
            .state
            .take()
            .ok_or(GgmlCpuGraphError::GraphSessionPoisoned)?;
        match state {
            SlotGraph::Fresh(arena) => self.install_reused_graph(
                1,
                slot.limit,
                GgmlRopeExtParams::qwen_neox(self.dims.head_dim, slot.limit, rope_theta)?,
                QwenReusableDecodeInputKind::Hidden,
                *arena,
            )?,
            SlotGraph::Reusable(graph) => self.reuse = Some(*graph),
        }
        let result = self.run_step_reused_batched(hidden, &[position], rope_theta, slot.limit);
        let graph = self.reuse.take();
        let output = result?;
        slot.state = Some(SlotGraph::Reusable(Box::new(
            graph.ok_or(GgmlCpuGraphError::GraphSessionPoisoned)?,
        )));
        slot.written += 1;
        Ok(output)
    }
}
