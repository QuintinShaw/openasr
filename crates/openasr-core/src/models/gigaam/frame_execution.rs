//! Actor-bound frame execution and transportable dual-head decoder state.
use super::decode::{CtcHead, DualHeads, RnntHead};
use super::graph_readback::admit_graph_readback;
use super::head_weights::HeadWeights;
use super::heads::{self, JointWeights, Linear, PredictorWeights};
use super::tensor_names::TensorName;
use crate::ggml_runtime::GgmlCpuGraphRunner;
use crate::models::system_memory_owner::SystemMemoryOwner;
use std::cell::RefCell;

#[derive(Clone, Copy)]
struct LinearBinding {
    weight: usize,
    bias: usize,
}
impl LinearBinding {
    fn new(owner: &HeadWeights, name: &str, width: usize, rows: usize) -> Result<Self, String> {
        Ok(Self {
            weight: owner.matrix(
                TensorName::new(format_args!("{name}.weight"))?.as_str()?,
                width,
                rows,
            )?,
            bias: owner.vector(
                TensorName::new(format_args!("{name}.bias"))?.as_str()?,
                rows,
            )?,
        })
    }
    fn tensors<'a>(&self, owner: &'a HeadWeights) -> Linear<'a> {
        Linear {
            weight: owner.tensor(self.weight),
            bias: owner.tensor(self.bias),
        }
    }
}

// Both frame heads borrow the actor-owned weights. Their lifetimes prevent
// either graph from outliving the arena without a separate Rc allocation.
pub(super) struct RnntBinding<'a> {
    owner: &'a HeadWeights,
    runner: &'a RefCell<GgmlCpuGraphRunner>,
    embedding: usize,
    input: LinearBinding,
    recurrent: LinearBinding,
    encoder: LinearBinding,
    predictor: LinearBinding,
    output: LinearBinding,
    encoder_width: usize,
    hidden_width: usize,
    classes: usize,
}
impl<'a> RnntBinding<'a> {
    pub(super) fn new(
        owner: &'a HeadWeights,
        runner: &'a RefCell<GgmlCpuGraphRunner>,
        prefix: &str,
        encoder_width: usize,
        hidden_width: usize,
        joint_width: usize,
        classes: usize,
    ) -> Result<Self, String> {
        if encoder_width == 0
            || hidden_width == 0
            || joint_width == 0
            || classes < 2
            || classes - 1 > i32::MAX as usize
        {
            return Err("invalid GigaAM RNNT head dimensions".into());
        }
        owner.require_runner(runner)?;
        let gates = hidden_width
            .checked_mul(4)
            .ok_or("GigaAM gate width overflow")?;
        let key = |suffix: &str| TensorName::new(format_args!("{prefix}{suffix}"));
        let embedding = owner.matrix(
            key("decoder.embed.weight")?.as_str()?,
            hidden_width,
            classes,
        )?;
        let input = LinearBinding {
            weight: owner.matrix(
                key("decoder.lstm.weight_ih_l0")?.as_str()?,
                hidden_width,
                gates,
            )?,
            bias: owner.vector(key("decoder.lstm.bias_ih_l0")?.as_str()?, gates)?,
        };
        let recurrent = LinearBinding {
            weight: owner.matrix(
                key("decoder.lstm.weight_hh_l0")?.as_str()?,
                hidden_width,
                gates,
            )?,
            bias: owner.vector(key("decoder.lstm.bias_hh_l0")?.as_str()?, gates)?,
        };
        let encoder = LinearBinding::new(
            owner,
            key("joint.enc")?.as_str()?,
            encoder_width,
            joint_width,
        )?;
        let predictor = LinearBinding::new(
            owner,
            key("joint.pred")?.as_str()?,
            hidden_width,
            joint_width,
        )?;
        let output = LinearBinding::new(
            owner,
            key("joint.joint_net.1")?.as_str()?,
            joint_width,
            classes,
        )?;
        Ok(Self {
            owner,
            runner,
            embedding,
            input,
            recurrent,
            encoder,
            predictor,
            output,
            encoder_width,
            hidden_width,
            classes,
        })
    }
}

pub(super) struct Hidden {
    h: SystemMemoryOwner<Vec<f32>>,
    c: SystemMemoryOwner<Vec<f32>>,
}

pub(super) struct RnntFrameHead<'a, T> {
    binding: RnntBinding<'a>,
    pub(super) decoder: RnntHead<T, Hidden, ()>,
}

impl<'a, T> RnntFrameHead<'a, T> {
    pub(super) fn new(
        binding: RnntBinding<'a>,
        tokenizer: T,
        tokenizer_len: usize,
    ) -> Result<Self, String> {
        if binding.hidden_width == 0
            || binding.classes.checked_sub(1) != Some(tokenizer_len)
            || tokenizer_len > i32::MAX as usize
        {
            return Err("invalid GigaAM RNNT head dimensions or tokenizer".into());
        }
        Ok(Self {
            decoder: RnntHead::new(tokenizer_len as u32, tokenizer),
            binding,
        })
    }

    pub(super) fn append_frame(&mut self, frame: &[f32]) -> Result<(), String> {
        if frame.len() != self.binding.encoder_width || frame.iter().any(|x| !x.is_finite()) {
            return Err("invalid GigaAM encoder frame".into());
        }
        let mut runner = self
            .binding
            .runner
            .try_borrow_mut()
            .map_err(|_| "GigaAM shared runner already in use".to_string())?;
        loop {
            self.ensure_prediction(&mut runner)?;
            let mut scores = admit_graph_readback(self.binding.classes)?;
            self.read_joiner_rows(&mut runner, frame, 1, &mut scores)?;
            if self
                .decoder
                .select(&scores)
                .map_err(|e| format!("GigaAM RNNT selection: {e:?}"))?
            {
                return Ok(());
            }
        }
    }

    fn ensure_prediction(&mut self, runner: &mut GgmlCpuGraphRunner) -> Result<(), String> {
        if self.decoder.prediction.is_some() {
            return Ok(());
        }
        if self
            .decoder
            .previous
            .is_some_and(|token| token as usize >= self.binding.classes - 1)
        {
            return Err("GigaAM predictor token out of range".into());
        }
        let width = self.binding.hidden_width;
        let mut next = Hidden {
            h: admit_graph_readback(width)?,
            c: admit_graph_readback(width)?,
        };
        // Upload finishes before readback, so the zeroed destination
        // doubles as the initial state without another allocation.
        let state = self.decoder.hidden.as_ref().unwrap_or(&next);
        let mut graph = runner.try_start_graph().map_err(|e| e.to_string())?;
        let h = graph
            .new_tensor_1d_f32(width, "predictor h")
            .map_err(|e| e.to_string())?;
        let c = graph
            .new_tensor_1d_f32(width, "predictor c")
            .map_err(|e| e.to_string())?;
        let token = if self.decoder.previous.is_some() {
            Some(
                graph
                    .new_tensor_1d_i32(1, "predictor token")
                    .map_err(|e| e.to_string())?,
            )
        } else {
            None
        };
        let zero = if token.is_none() {
            Some(
                graph
                    .new_tensor_1d_f32(width, "initial zero")
                    .map_err(|e| e.to_string())?,
            )
        } else {
            None
        };
        let input = if let Some(id) = token {
            heads::predictor_embedding(
                &graph,
                self.binding.owner.tensor(self.binding.embedding),
                id,
            )
            .map_err(|e| e.to_string())?
        } else {
            zero.unwrap()
        };
        let weights = PredictorWeights {
            input: self.binding.input.tensors(self.binding.owner),
            recurrent: self.binding.recurrent.tensors(self.binding.owner),
        };
        let (next_h, next_c) = heads::predictor_step(&graph, input, h, c, width, &weights)
            .map_err(|e| e.to_string())?;
        for t in [Some(h), Some(c), token, zero].into_iter().flatten() {
            graph.set_input(t).map_err(|e| e.to_string())?;
        }
        for t in [next_h, next_c] {
            graph.set_output(t).map_err(|e| e.to_string())?;
        }
        graph
            .prepare_outputs_for_upload(&[next_h, next_c])
            .map_err(|e| e.to_string())?;
        graph
            .set_f32_slice(h, &state.h, "predictor h")
            .map_err(|e| e.to_string())?;
        graph
            .set_f32_slice(c, &state.c, "predictor c")
            .map_err(|e| e.to_string())?;
        if let Some(id) = token {
            graph
                .set_i32_slice(
                    id,
                    &[self.decoder.previous.unwrap() as i32],
                    "predictor token",
                )
                .map_err(|e| e.to_string())?;
        }
        if let Some(z) = zero {
            graph
                .set_f32_slice(z, &next.h, "initial zero")
                .map_err(|e| e.to_string())?;
        }
        graph
            .compute_outputs_into_f32(&mut [
                (next_h, next.h.as_mut_slice()),
                (next_c, next.c.as_mut_slice()),
            ])
            .map_err(|e| e.to_string())?;
        if next.h.iter().chain(next.c.iter()).any(|v| !v.is_finite()) {
            return Err("non-finite GigaAM predictor state".into());
        }
        self.decoder.prediction = Some(((), next));
        Ok(())
    }

    fn read_joiner_rows(
        &self,
        runner: &mut GgmlCpuGraphRunner,
        frames: &[f32],
        count: usize,
        scores: &mut [f32],
    ) -> Result<(), String> {
        let mut graph = runner.try_start_graph().map_err(|e| e.to_string())?;
        let width = self.binding.encoder_width;
        let x = if count == 1 {
            graph.new_tensor_1d_f32(width, "encoder frame")
        } else {
            graph.new_tensor_2d_f32(width, count, "encoder frames")
        }
        .map_err(|e| e.to_string())?;
        let p = graph
            .new_tensor_1d_f32(self.binding.hidden_width, "prediction")
            .map_err(|e| e.to_string())?;
        let weights = JointWeights {
            encoder: self.binding.encoder.tensors(self.binding.owner),
            predictor: self.binding.predictor.tensors(self.binding.owner),
            output: self.binding.output.tensors(self.binding.owner),
        };
        let logits = heads::joint_logits(&graph, x, p, &weights).map_err(|e| e.to_string())?;
        graph.set_input(x).map_err(|e| e.to_string())?;
        graph.set_input(p).map_err(|e| e.to_string())?;
        graph.set_output(logits).map_err(|e| e.to_string())?;
        graph
            .prepare_outputs_for_upload(&[logits])
            .map_err(|e| e.to_string())?;
        graph
            .set_f32_slice(x, frames, "encoder frames")
            .map_err(|e| e.to_string())?;
        graph
            .set_f32_slice(
                p,
                &self.decoder.prediction.as_ref().unwrap().1.h,
                "prediction",
            )
            .map_err(|e| e.to_string())?;
        graph
            .compute_outputs_into_f32(&mut [(logits, scores)])
            .map_err(|e| e.to_string())
    }

    fn append_offline_frames(&mut self, frames: &[f32]) -> Result<(), String> {
        // A blank leaves the predictor unchanged. Score a bounded run of
        // frames in one graph, discarding the speculative suffix after the
        // first nonblank (which can also leave the current frame unconsumed).
        const JOINER_ROW_BATCH: usize = 24;
        let width = self.binding.encoder_width;
        let classes = self.binding.classes;
        if frames.is_empty() {
            return super::runtime_stream::check_cancellation();
        }
        let mut runner = self
            .binding
            .runner
            .try_borrow_mut()
            .map_err(|_| "GigaAM shared runner already in use".to_string())?;
        let capacity = (frames.len() / width).min(JOINER_ROW_BATCH);
        let score_len = capacity
            .checked_mul(classes)
            .ok_or("GigaAM logits size overflow")?;
        let mut scores = admit_graph_readback(score_len)?;
        let mut remaining = frames;
        while !remaining.is_empty() {
            super::runtime_stream::check_cancellation()?;
            self.ensure_prediction(&mut runner)?;
            let count = (remaining.len() / width).min(capacity);
            let scores = &mut scores[..count * classes];
            self.read_joiner_rows(&mut runner, &remaining[..count * width], count, scores)?;
            for logits in scores.chunks_exact(classes) {
                super::runtime_stream::check_cancellation()?;
                if self
                    .decoder
                    .select(logits)
                    .map_err(|e| format!("GigaAM RNNT selection: {e:?}"))?
                {
                    remaining = &remaining[width..];
                }
                if self.decoder.prediction.is_none() {
                    break;
                }
            }
        }
        super::runtime_stream::check_cancellation()?;
        Ok(())
    }
}

pub(super) struct CtcFrameHead<'a, T> {
    owner: &'a HeadWeights,
    runner: &'a RefCell<GgmlCpuGraphRunner>,
    projection: LinearBinding,
    encoder_width: usize,
    classes: usize,
    pub(super) decoder: CtcHead<T>,
}
impl<'a, T> CtcFrameHead<'a, T> {
    pub(super) fn new(
        owner: &'a HeadWeights,
        runner: &'a RefCell<GgmlCpuGraphRunner>,
        prefix: &str,
        encoder_width: usize,
        classes: usize,
        tokenizer: T,
        tokenizer_len: usize,
    ) -> Result<Self, String> {
        if encoder_width == 0
            || classes.checked_sub(1) != Some(tokenizer_len)
            || tokenizer_len == 0
            || tokenizer_len > u32::MAX as usize
        {
            return Err("invalid GigaAM CTC head dimensions or tokenizer".into());
        }
        let decoder =
            CtcHead::new(tokenizer_len as u32, classes, tokenizer).map_err(|e| e.to_string())?;
        Self::bind(owner, runner, prefix, encoder_width, classes, decoder)
    }

    fn bind(
        owner: &'a HeadWeights,
        runner: &'a RefCell<GgmlCpuGraphRunner>,
        prefix: &str,
        encoder_width: usize,
        classes: usize,
        decoder: CtcHead<T>,
    ) -> Result<Self, String> {
        owner.require_runner(runner)?;
        let projection = LinearBinding::new(
            owner,
            TensorName::new(format_args!("{prefix}decoder_layers.0"))?.as_str()?,
            encoder_width,
            classes,
        )?;
        Ok(Self {
            owner,
            runner,
            projection,
            encoder_width,
            classes,
            decoder,
        })
    }
    pub(super) fn append_frame(&mut self, frame: &[f32]) -> Result<(), String> {
        if frame.len() != self.encoder_width || frame.iter().any(|x| !x.is_finite()) {
            return Err("invalid GigaAM encoder frame".into());
        }
        let mut runner = self
            .runner
            .try_borrow_mut()
            .map_err(|_| "GigaAM shared runner already in use".to_string())?;
        let mut graph = runner.try_start_graph().map_err(|e| e.to_string())?;
        let x = graph
            .new_tensor_1d_f32(frame.len(), "encoder frame")
            .map_err(|e| e.to_string())?;
        let logits = heads::ctc_logits(&graph, x, &self.projection.tensors(self.owner))
            .map_err(|e| e.to_string())?;
        graph.set_input(x).map_err(|e| e.to_string())?;
        graph.set_output(logits).map_err(|e| e.to_string())?;
        graph
            .prepare_outputs_for_upload(&[logits])
            .map_err(|e| e.to_string())?;
        graph
            .set_f32_slice(x, frame, "encoder frame")
            .map_err(|e| e.to_string())?;
        let mut scores = admit_graph_readback(self.classes)?;
        graph
            .compute_outputs_into_f32(&mut [(logits, scores.as_mut_slice())])
            .map_err(|e| e.to_string())?;
        self.decoder
            .append_frame(&scores)
            .map_err(|e| e.to_string())
    }
}

#[cfg(test)]
type SecondHeadHook = Box<
    dyn FnOnce() -> Option<crate::models::native_execution_services::NativeExecutionContextGuard>,
>;
#[cfg(test)]
thread_local! {
    pub(super) static BEFORE_SECOND_HEAD: std::cell::Cell<Option<SecondHeadHook>> = const { std::cell::Cell::new(None) };
}

// Taking ownership ensures a failed or canceled frame destroys both heads;
// callers cannot accidentally retry with only one head advanced.
fn append_dual_frame<H>(
    mut heads: DualHeads<H>,
    mut append: impl FnMut(&mut H) -> Result<(), String>,
) -> Result<DualHeads<H>, String> {
    if crate::ggml_runtime::thread_job_cancel_requested() {
        return Err("GigaAM frame canceled".into());
    }
    append(&mut heads.raw)?;
    #[cfg(test)]
    let _second_head_scope = BEFORE_SECOND_HEAD.take().and_then(|hook| hook());
    if crate::ggml_runtime::thread_job_cancel_requested() {
        return Err("GigaAM frame canceled".into());
    }
    append(&mut heads.e2e)?;
    if crate::ggml_runtime::thread_job_cancel_requested() {
        return Err("GigaAM frame canceled".into());
    }
    Ok(heads)
}

pub(super) fn append_rnnt_dual_frame<'a, T>(
    heads: DualHeads<RnntFrameHead<'a, T>>,
    frame: &[f32],
) -> Result<DualHeads<RnntFrameHead<'a, T>>, String> {
    append_dual_frame(heads, |head| head.append_frame(frame))
}

pub(super) fn append_ctc_dual_frame<'a, T>(
    heads: DualHeads<CtcFrameHead<'a, T>>,
    frame: &[f32],
) -> Result<DualHeads<CtcFrameHead<'a, T>>, String> {
    append_dual_frame(heads, |head| head.append_frame(frame))
}

/// Reserve both histories before mutating either decoder. On failure neither
/// head is returned, including cancellation between raw and e2e execution.
pub(super) fn append_ctc_dual_batch<'a, T>(
    mut heads: DualHeads<CtcFrameHead<'a, T>>,
    frames: &[f32],
    width: usize,
) -> Result<DualHeads<CtcFrameHead<'a, T>>, String> {
    if width == 0
        || !frames.len().is_multiple_of(width)
        || crate::ggml_runtime::thread_job_cancel_requested()
    {
        return Err("invalid or canceled GigaAM frame batch".into());
    }
    let count = frames.len() / width;
    heads.raw.decoder.reserve_frames(count)?;
    heads.e2e.decoder.reserve_frames(count)?;
    for frame in frames.chunks_exact(width) {
        heads = append_ctc_dual_frame(heads, frame)?;
    }
    Ok(heads)
}

/// Reserve both histories before mutating either decoder. On failure neither
/// head is returned, including cancellation between raw and e2e execution.
pub(super) fn append_rnnt_dual_batch<'a, T>(
    mut heads: DualHeads<RnntFrameHead<'a, T>>,
    frames: &[f32],
    width: usize,
) -> Result<DualHeads<RnntFrameHead<'a, T>>, String> {
    if width == 0
        || !frames.len().is_multiple_of(width)
        || crate::ggml_runtime::thread_job_cancel_requested()
    {
        return Err("invalid or canceled GigaAM frame batch".into());
    }
    let count = frames.len() / width;
    heads.raw.decoder.reserve_frames(count)?;
    heads.e2e.decoder.reserve_frames(count)?;
    for frame in frames.chunks_exact(width) {
        heads = append_rnnt_dual_frame(heads, frame)?;
    }
    Ok(heads)
}

pub(super) fn append_rnnt_offline_batch<'a, T>(
    mut heads: DualHeads<RnntFrameHead<'a, T>>,
    frames: &[f32],
    width: usize,
) -> Result<DualHeads<RnntFrameHead<'a, T>>, String> {
    if width == 0
        || !frames.len().is_multiple_of(width)
        || heads.raw.binding.encoder_width != width
        || heads.e2e.binding.encoder_width != width
        || frames.iter().any(|v| !v.is_finite())
    {
        return Err("invalid GigaAM offline frame batch".into());
    }
    super::runtime_stream::check_cancellation()?;
    let count = frames.len() / width;
    heads.raw.decoder.reserve_frames(count)?;
    heads.e2e.decoder.reserve_frames(count)?;
    heads.raw.append_offline_frames(frames)?;
    heads.e2e.append_offline_frames(frames)?;
    Ok(heads)
}

// Only the decoder state crosses calls. Graph bindings always borrow the
// original checkout's arena and runner for the duration of a ready batch.
#[expect(
    clippy::large_enum_variant,
    reason = "Keep RNNT decoder state inline without a separate unadmitted session allocation"
)]
pub(super) enum StreamHeads<T> {
    Ctc(DualHeads<CtcHead<T>>),
    Rnnt(DualHeads<RnntHead<T, Hidden, ()>>),
}

impl<T> StreamHeads<T> {
    pub(super) fn new(
        variant: super::head_load::HeadVariant,
        tokens: DualHeads<T>,
    ) -> Result<Self, String> {
        use super::head_load::HeadVariant;
        let d = variant.dimensions();
        match variant {
            HeadVariant::Ctc => {
                let head = |classes: usize, tokenizer| {
                    CtcHead::new((classes - 1) as u32, classes, tokenizer)
                        .map_err(|e| e.to_string())
                };
                Ok(Self::Ctc(DualHeads {
                    raw: head(d.raw_classes, tokens.raw)?,
                    e2e: head(d.e2e_classes, tokens.e2e)?,
                }))
            }
            HeadVariant::Rnnt => Ok(Self::Rnnt(DualHeads {
                raw: RnntHead::new((d.raw_classes - 1) as u32, tokens.raw),
                e2e: RnntHead::new((d.e2e_classes - 1) as u32, tokens.e2e),
            })),
        }
    }

    pub(super) fn append(
        self,
        runtime: &super::runtime_owner::RuntimeOwner,
        frames: &[f32],
    ) -> Result<Self, String> {
        use super::head_load::HeadVariant;
        let (variant, owner, runner) = runtime.head_parts();
        let d = variant.dimensions();
        match (variant, self) {
            (HeadVariant::Ctc, Self::Ctc(heads)) => {
                let bind = |prefix, classes, decoder| {
                    CtcFrameHead::bind(owner, runner, prefix, d.encoder, classes, decoder)
                };
                let heads = append_ctc_dual_batch(
                    DualHeads {
                        raw: bind("raw.", d.raw_classes, heads.raw)?,
                        e2e: bind("e2e.", d.e2e_classes, heads.e2e)?,
                    },
                    frames,
                    d.encoder,
                )?;
                Ok(Self::Ctc(DualHeads {
                    raw: heads.raw.decoder,
                    e2e: heads.e2e.decoder,
                }))
            }
            (HeadVariant::Rnnt, Self::Rnnt(heads)) => {
                let bind = |prefix, classes, decoder| -> Result<_, String> {
                    Ok(RnntFrameHead {
                        binding: RnntBinding::new(
                            owner, runner, prefix, d.encoder, d.hidden, d.joint, classes,
                        )?,
                        decoder,
                    })
                };
                let heads = append_rnnt_dual_batch(
                    DualHeads {
                        raw: bind("raw.", d.raw_classes, heads.raw)?,
                        e2e: bind("e2e.", d.e2e_classes, heads.e2e)?,
                    },
                    frames,
                    d.encoder,
                )?;
                Ok(Self::Rnnt(DualHeads {
                    raw: heads.raw.decoder,
                    e2e: heads.e2e.decoder,
                }))
            }
            _ => Err("GigaAM decoder and runtime variants disagree".into()),
        }
    }

    pub(super) fn emissions(&self) -> DualHeads<super::publication::Emissions<'_, T>> {
        match self {
            Self::Ctc(heads) => DualHeads {
                raw: heads.raw.emissions(),
                e2e: heads.e2e.emissions(),
            },
            Self::Rnnt(heads) => DualHeads {
                raw: heads.raw.emissions(),
                e2e: heads.e2e.emissions(),
            },
        }
    }
}

#[cfg(test)]
mod transaction_tests {
    use super::*;
    use std::{
        cell::Cell,
        rc::Rc,
        sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        },
    };

    struct Tracked {
        id: usize,
        drops: Rc<Cell<usize>>,
    }
    impl Drop for Tracked {
        fn drop(&mut self) {
            self.drops.set(self.drops.get() + 1);
        }
    }
    fn pair(drops: &Rc<Cell<usize>>) -> DualHeads<Tracked> {
        DualHeads {
            raw: Tracked {
                id: 0,
                drops: drops.clone(),
            },
            e2e: Tracked {
                id: 1,
                drops: drops.clone(),
            },
        }
    }
    #[test]
    fn second_head_failure_destroys_the_advanced_first_head() {
        let drops = Rc::new(Cell::new(0));
        let mut calls = 0;
        let result = append_dual_frame(pair(&drops), |head| {
            calls += 1;
            if head.id == 1 {
                Err("second failed".into())
            } else {
                Ok(())
            }
        });
        assert!(result.is_err());
        assert_eq!(calls, 2);
        assert_eq!(drops.get(), 2);
    }
    #[test]
    fn cancellation_after_first_head_destroys_both_without_running_second() {
        let drops = Rc::new(Cell::new(0));
        let flag = Arc::new(AtomicBool::new(false));
        let _guard = crate::ggml_runtime::InheritedJobCancelGuard::arm(&flag);
        let mut calls = 0;
        let result = append_dual_frame(pair(&drops), |_| {
            calls += 1;
            flag.store(true, Ordering::SeqCst);
            Ok(())
        });
        assert!(result.is_err());
        assert_eq!(calls, 1);
        assert_eq!(drops.get(), 2);
    }
}
