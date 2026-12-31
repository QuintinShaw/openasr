//! Dolphin CTC and attention-rescoring stages.

use std::collections::HashMap;
use std::sync::Arc;

use crate::api::backend::Transcription;
use crate::arch::{DOLPHIN_EXECUTOR_COMPONENT_ID, DOLPHIN_GGML_ADAPTER_ID};
use crate::ggml_runtime::{
    GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_Q8_0, GgmlCpuGraphBackend, GgmlCpuGraphConfig,
    GgufMetadata, GgufOwnedWeightTensorPayload, GgufRuntimeSourcePreflight,
    GgufTensorDataReadError, GgufTensorDataReader, GgufWeightTensorElementType,
    build_runtime_tensor_reader_from_preflight,
};
use crate::models::ctc_executor::{CtcStages, execute_ctc_view, new_ctc_executor};
use crate::models::ggml_asr_executor::{
    GgmlAsrDecoderStateContract, GgmlAsrExecutionError, GgmlAsrExecutionResult,
    GgmlAsrExecutionViewRequest, GgmlAsrStreamingExecutor, GgmlAsrStreamingSessionRequest,
    GgmlAsrViewExecutor,
};
use crate::models::incremental_streaming_driver::{
    STREAMING_PARTIAL_TUNING_HEAVY_SNAPSHOT, build_seq2seq_streaming_session,
};
use crate::models::model_executor::{ModelExecutor, ModelStages};
use crate::models::native_execution_services::session::{LoadedModel, SessionError};
use crate::models::prepared_runtime_cache::{
    HostNeutralPreparedRuntime, PreparedRuntimeQuoteContext, SystemMemoryMaterialization,
};
use crate::models::runtime_memory::checked_sum;
use crate::models::system_memory_owner::{SystemMemoryAllocationQuote, SystemMemoryOwnerError};
use crate::{NativeAsrSession, PhraseBiasConfig, RequestExecutionContext};

use super::decoder_graph::{
    DolphinDecoderConfig, DolphinDecoderRescoreRuntime, dolphin_decoder_runner_config,
};
use super::encoder_graph::{
    DolphinEncoderConfig, DolphinEncoderOutput, DolphinEncoderRuntime, DolphinNativeWeight,
    DolphinWeightProvider, encode, minimum_subsample_input_frames,
};
use super::frontend::{
    DolphinEspnetFrontend, DolphinFbankFeatures, DolphinFbankFrontend, apply_global_cmvn,
    espnet_min_samples_for_frames, kaldi_min_samples_for_frames,
};
use super::hotword_context::{
    apply_hotword_deep_biasing, encode_hotword_context_embeddings_ggml, tokenize_hotword_phrase,
};
use super::joint_decode::{
    DolphinCtcHeadRuntime, DolphinJointDecodeConfig, detokenize_char_tokens,
    joint_decode_with_progress,
};
use super::language::{
    DolphinDecodePrefix, build_dolphin_decode_prefix, build_dolphin_multilingual_decode_prefix,
};
use super::package_import::DolphinLanguageScheme;
use super::runtime_contract::parse_dolphin_execution_metadata;

const CMVN_MEAN_TENSOR: &str = "encoder.global_cmvn.mean";
const CMVN_ISTD_TENSOR: &str = "encoder.global_cmvn.istd";
const EOS_TOKEN_ID_KEY: &str = "dolphin.eos_token_id";
const LANGUAGE_SCHEME_KEY: &str = super::runtime_contract::DOLPHIN_LANGUAGE_SCHEME_KEY;
const BLANK_TOKEN_ID_KEY: &str = "ctc.blank_token_id";
const TOKENIZER_TOKENS_KEY: &str = "tokenizer.ggml.tokens";
const DOLPHIN_BEAM_SIZE: usize = 10;
// WeNet attention rescoring selects by attention score over the CTC n-best.
const DOLPHIN_REFERENCE_RESCORE_CTC_WEIGHT: f32 = 0.0;

#[derive(Debug, thiserror::Error)]
enum DolphinError {
    #[error("{0}")]
    Stage(String),
    #[error("{0}")]
    Ownership(#[from] SessionError),
}

fn stage_error(error: impl ToString) -> DolphinError {
    DolphinError::Stage(error.to_string())
}

fn is_model_tensor(name: &str) -> bool {
    matches!(name, CMVN_MEAN_TENSOR | CMVN_ISTD_TENSOR) || name.starts_with("context_module.")
}

fn is_encoder_tensor(name: &str) -> bool {
    name.starts_with("encoder.") && !matches!(name, CMVN_MEAN_TENSOR | CMVN_ISTD_TENSOR)
}

fn is_decoder_tensor(name: &str) -> bool {
    name.starts_with("decoder.") || name.starts_with("ctc.")
}

/// Whether a pack tensor is a rank-2 `.weight` operand that should be bound in
/// its native (quantized / f16) ggml layout rather than dequantized to f32.
///
/// The quantized packs block-quantize exactly these rank-2 `.weight` matrices, and
/// `mul_mat` runs the quantized/f16 lhs directly -- so keeping them native lets the
/// backend buffer hold the small quantized weights (q4 < q8 < fp16 in RAM) instead
/// of a dequantized-to-f32 blow-up. Three tensors are deliberately excluded because
/// it is still consumed by a host-only lookup: `decoder.embed.0.weight`. The
/// hotword word embedding now feeds graph `get_rows`, and its context encoder
/// feeds graph `mul_mat`, so both remain pack-native too.
const HOST_ONLY_WEIGHT_EXCLUSIONS: [&str; 1] = ["decoder.embed.0.weight"];

fn is_native_matmul_weight(name: &str, dims: &[u64]) -> bool {
    name.ends_with(".weight") && dims.len() == 2 && !HOST_ONLY_WEIGHT_EXCLUSIONS.contains(&name)
}

/// Materialize one pack tensor into the pool: rank-2 `.weight` matmul operands are
/// kept as their native (quantized / f16) mmap-backed block payload (zero-copy, no
/// dequant); everything else (1-D norms/biases, convs, position tables, the CMVN
/// vectors, the mel filterbank, and the decoder token embedding) is dequantized to
/// f32. Reading each tensor at its own stored dims keeps this layout-agnostic --
/// every graph re-declares its own ggml shapes and consumes the payload only by
/// element/byte count.
fn insert_pool_tensor(
    pool: &mut DolphinRuntimeWeights,
    reader: &GgufTensorDataReader,
    name: &str,
    dims: &[u64],
) -> Result<(), GgufTensorDataReadError> {
    if is_native_matmul_weight(name, dims) {
        let payload = reader.owned_weight_tensor_payload_by_name(name)?;
        if !matches!(payload.element_type, GgufWeightTensorElementType::F32) {
            pool.native_weights.insert(name.to_string(), payload);
            return Ok(());
        }
        // An f32-stored rank-2 `.weight` (not produced by the fp16/quant packs)
        // has nothing to keep-quantize; fall through to the f32 path.
    }
    let values = reader.host_tensor_f32_copy_dequantized_by_name(name, dims)?;
    pool.f32_tensors.insert(name.to_string(), values);
    Ok(())
}

/// Read just the host operands used by the current stage. CPU matrix views
/// bind directly to the admitted source rather than materializing these operands.
fn load_table(
    proof: &GgufRuntimeSourcePreflight,
    include: impl Fn(&str) -> bool,
    mapped: bool,
) -> Result<DolphinRuntimeWeights, DolphinError> {
    let reader = build_runtime_tensor_reader_from_preflight(proof).map_err(stage_error)?;
    let mut weights = DolphinRuntimeWeights {
        mapped: mapped.then(|| proof.clone()),
        ..Default::default()
    };
    for tensor in reader.tensor_index().tensors() {
        if include(&tensor.name) && !mapped_decoder_embedding(mapped, &tensor.name) {
            insert_pool_tensor(&mut weights, &reader, &tensor.name, &tensor.dims)
                .map_err(stage_error)?;
        }
    }
    Ok(weights)
}

fn mapped_decoder_embedding(mapped: bool, name: &str) -> bool {
    mapped && name == "decoder.embed.0.weight"
}

/// Host operands for one stage. Rank-2 `.weight` graph
/// operands are held as their native (quantized / f16) mmap-backed block payload --
/// zero-copy over the pack mmap, so the pool itself adds no per-tensor host copy
/// for them and the quantized weight lands in the ggml backend buffer at run time.
/// Everything else (1-D vectors, convs, position tables, CMVN, mel, the decoder
/// token embedding) is dequantized to f32.
#[derive(Default)]
struct DolphinRuntimeWeights {
    f32_tensors: HashMap<String, Vec<f32>>,
    native_weights: HashMap<String, GgufOwnedWeightTensorPayload>,
    mapped: Option<GgufRuntimeSourcePreflight>,
}

impl DolphinRuntimeWeights {
    fn quoted_system_memory_bytes(
        index: &crate::GgufTensorIndex,
        mapped: bool,
        include: impl Fn(&str) -> bool,
    ) -> Result<(u64, u64), String> {
        let mut retained = 0u64;
        let mut peak = 0u64;
        for tensor in index.tensors() {
            if !include(&tensor.name) || mapped_decoder_embedding(mapped, &tensor.name) {
                continue;
            }
            let key_bytes = u64::try_from(tensor.name.len())
                .map_err(|_| "dolphin tensor name length exceeds u64".to_string())?;
            let native_candidate = is_native_matmul_weight(&tensor.name, &tensor.dims);
            if native_candidate && tensor.ggml_type != GGML_TYPE_F32 {
                let payload =
                    GgufOwnedWeightTensorPayload::quoted_retained_system_memory_bytes(tensor)?;
                let entry =
                    u64::try_from(std::mem::size_of::<(String, GgufOwnedWeightTensorPayload)>())
                        .map_err(|_| "dolphin native map entry size exceeds u64".to_string())?;
                let component = key_bytes
                    .checked_add(payload)
                    .and_then(|bytes| bytes.checked_add(entry))
                    .ok_or_else(|| "dolphin native weight quote overflowed".to_string())?;
                retained = retained
                    .checked_add(component)
                    .ok_or_else(|| "dolphin retained weight quote overflowed".to_string())?;
                peak = peak.max(retained);
                continue;
            }

            let elements = tensor.num_elements().ok_or_else(|| {
                format!("dolphin tensor '{}' element count overflowed", tensor.name)
            })?;
            let values = elements
                .checked_mul(std::mem::size_of::<f32>() as u64)
                .ok_or_else(|| format!("dolphin tensor '{}' f32 quote overflowed", tensor.name))?;
            let entry = u64::try_from(std::mem::size_of::<(String, Vec<f32>)>())
                .map_err(|_| "dolphin f32 map entry size exceeds u64".to_string())?;
            let component = key_bytes
                .checked_add(values)
                .and_then(|bytes| bytes.checked_add(entry))
                .ok_or_else(|| "dolphin f32 weight quote overflowed".to_string())?;
            let temporary_payload = if native_candidate {
                GgufOwnedWeightTensorPayload::quoted_retained_system_memory_bytes(tensor)?
            } else {
                0
            };
            let payload_phase = retained
                .checked_add(temporary_payload)
                .ok_or_else(|| "dolphin temporary weight quote overflowed".to_string())?;
            let materialized_phase = retained
                .checked_add(component)
                .ok_or_else(|| "dolphin weight construction peak overflowed".to_string())?;
            peak = peak.max(payload_phase).max(materialized_phase);
            retained = retained
                .checked_add(component)
                .ok_or_else(|| "dolphin retained weight quote overflowed".to_string())?;
        }
        Ok((peak.max(retained), retained))
    }

    fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        let mut bytes = crate::models::system_memory_owner::SystemMemoryCapacity::default();
        bytes.add_usize(
            self.f32_tensors
                .len()
                .checked_mul(std::mem::size_of::<(String, Vec<f32>)>())
                .ok_or_else(|| "dolphin f32 map entry bytes overflowed".to_string())?,
            "dolphin f32 weight map entries",
        )?;
        for (name, values) in &self.f32_tensors {
            bytes.add_string(name, "dolphin f32 tensor name")?;
            bytes.add_vec(values, "dolphin f32 tensor values")?;
        }
        bytes.add_usize(
            self.native_weights
                .len()
                .checked_mul(std::mem::size_of::<(String, GgufOwnedWeightTensorPayload)>())
                .ok_or_else(|| "dolphin native map entry bytes overflowed".to_string())?,
            "dolphin native weight map entries",
        )?;
        for (name, payload) in &self.native_weights {
            bytes.add_string(name, "dolphin native tensor name")?;
            bytes.add(
                payload.retained_system_memory_bytes()?,
                "dolphin native tensor payload metadata",
            )?;
        }
        Ok(bytes.finish())
    }
}

impl DolphinWeightProvider for DolphinRuntimeWeights {
    fn cpu_preflight(&self) -> Option<&crate::GgufRuntimeSourcePreflight> {
        self.mapped.as_ref()
    }

    fn tensor(&self, name: &str) -> Option<&[f32]> {
        self.f32_tensors.get(name).map(Vec::as_slice)
    }

    fn native_weight(&self, name: &str) -> Option<DolphinNativeWeight<'_>> {
        self.native_weights
            .get(name)
            .map(|payload| DolphinNativeWeight {
                ggml_type: payload.element_type.ggml_type(),
                bytes: payload.bytes(),
            })
    }
}

struct DolphinModel {
    metadata: Arc<GgufMetadata>,
    weights: DolphinRuntimeWeights,
}

impl HostNeutralPreparedRuntime for LoadedModel<DolphinModel> {
    const RETAINS_SOURCE_MAPPING: bool = true;

    fn system_memory_quote(
        context: PreparedRuntimeQuoteContext<'_>,
        id: &str,
    ) -> Result<SystemMemoryAllocationQuote, SystemMemoryOwnerError> {
        let capacity = |reason| SystemMemoryOwnerError::capacity_failure("dolphin model", reason);
        let binding =
            Self::binding_bytes(context.metadata, context.tensor_index, id).map_err(capacity)?;
        let (peak, retained) = DolphinRuntimeWeights::quoted_system_memory_bytes(
            context.tensor_index,
            false,
            is_model_tensor,
        )
        .map_err(capacity)?;
        let total = |bytes| {
            binding
                .checked_add(bytes)
                .ok_or_else(|| capacity("dolphin model bytes overflowed".into()))
        };
        SystemMemoryAllocationQuote::new(
            format!("dolphin-model:{id}"),
            total(peak)?,
            total(retained)?,
        )
    }
}

impl SystemMemoryMaterialization for LoadedModel<DolphinModel> {
    fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        let proof = &self.preflight;
        Self::binding_bytes(
            proof.metadata(),
            proof.tensor_index(),
            proof.runtime_source().content_id(),
        )?
        .checked_add(self.weights.weights.retained_system_memory_bytes()?)
        .ok_or_else(|| "dolphin model bytes overflowed".into())
    }
}

#[derive(Clone, Copy)]
struct DolphinStages {
    encoder: DolphinEncoderConfig,
    decoder: DolphinDecoderConfig,
    scheme: DolphinLanguageScheme,
    backend: GgmlCpuGraphBackend,
    mapped: bool,
}

struct DolphinEncoder {
    graph: DolphinEncoderRuntime,
    // Multilingual audio can outgrow its resident position table. Keep the
    // immutable encoder operands for the same exact-size fallback as offline.
    weights: DolphinRuntimeWeights,
}

struct DolphinDecoder {
    ctc_head: DolphinCtcHeadRuntime,
    rescore: DolphinDecoderRescoreRuntime,
}

struct DolphinFeatures {
    fbank: DolphinFbankFeatures,
    prefix: DolphinDecodePrefix,
    phrase_bias: Option<PhraseBiasConfig>,
}

impl ModelStages for DolphinStages {
    type ModelData = DolphinModel;
    type Encoder = DolphinEncoder;
    type Decoder = DolphinDecoder;
    type Error = DolphinError;

    fn max_sessions(&self) -> usize {
        if self.backend == GgmlCpuGraphBackend::Gpu {
            1
        } else {
            usize::MAX
        }
    }

    fn load_model(
        proof: &GgufRuntimeSourcePreflight,
        _: GgmlCpuGraphBackend,
    ) -> Result<Self::ModelData, Self::Error> {
        Ok(DolphinModel {
            metadata: Arc::clone(&proof.metadata),
            weights: load_table(proof, is_model_tensor, false)?,
        })
    }

    fn build_encoder(
        &self,
        model: &LoadedModel<Self::ModelData>,
    ) -> Result<Self::Encoder, Self::Error> {
        let proof = &model.preflight;
        let weights = load_table(proof, is_encoder_tensor, self.mapped)?;
        let graph = DolphinEncoderRuntime::new(
            &self.encoder,
            &weights,
            self.backend,
            self.encoder.max_positions,
        )
        .map_err(stage_error)?;
        Ok(DolphinEncoder { graph, weights })
    }

    fn build_decoder(
        &self,
        model: &LoadedModel<Self::ModelData>,
    ) -> Result<Self::Decoder, Self::Error> {
        let proof = &model.preflight;
        let weights = load_table(proof, is_decoder_tensor, self.mapped)?;
        let ctc_head = DolphinCtcHeadRuntime::new(
            &weights,
            self.decoder.d_model,
            self.decoder.vocab_size,
            self.backend,
        )
        .map_err(stage_error)?;
        let rescore = DolphinDecoderRescoreRuntime::new(&self.decoder, &weights, self.backend)
            .map_err(stage_error)?;
        Ok(DolphinDecoder { ctc_head, rescore })
    }

    fn encoder_quote(
        &self,
        model: &LoadedModel<Self::ModelData>,
    ) -> Result<SystemMemoryAllocationQuote, Self::Error> {
        let proof = &model.preflight;
        let (weights_peak, weights_retained) = DolphinRuntimeWeights::quoted_system_memory_bytes(
            proof.tensor_index(),
            self.mapped,
            is_encoder_tensor,
        )
        .map_err(stage_error)?;
        let (graph_peak, graph_retained) = DolphinEncoderRuntime::quoted_system_memory_bytes(
            &self.encoder,
            self.encoder.max_positions,
        )
        .map_err(stage_error)?;
        stage_quote(
            "dolphin encoder",
            (weights_peak, weights_retained),
            (graph_peak, graph_retained),
            true,
        )
    }

    fn encoder_bytes(encoder: &Self::Encoder) -> Result<u64, String> {
        encoder
            .graph
            .retained_system_memory_bytes()?
            .checked_add(encoder.weights.retained_system_memory_bytes()?)
            .ok_or_else(|| "dolphin encoder bytes overflowed".into())
    }

    fn decoder_quote(
        &self,
        model: &LoadedModel<Self::ModelData>,
    ) -> Result<SystemMemoryAllocationQuote, Self::Error> {
        let proof = &model.preflight;
        let weights = DolphinRuntimeWeights::quoted_system_memory_bytes(
            proof.tensor_index(),
            self.mapped,
            is_decoder_tensor,
        )
        .map_err(stage_error)?;
        let graph = DolphinDecoderRescoreRuntime::quoted_system_memory_bytes(&self.decoder)
            .map_err(stage_error)?;
        stage_quote("dolphin decoder", weights, graph, false)
    }

    fn decoder_bytes(decoder: &Self::Decoder) -> Result<u64, String> {
        decoder.rescore.retained_system_memory_bytes()
    }
}

fn stage_quote(
    id: &'static str,
    (weights_peak, weights_retained): (u64, u64),
    (graph_peak, graph_retained): (u64, u64),
    keep_weights: bool,
) -> Result<SystemMemoryAllocationQuote, DolphinError> {
    let add = |a, b| checked_sum([a, b], "dolphin", "stage memory quote").map_err(stage_error);
    let peak = weights_peak.max(add(weights_retained, graph_peak)?);
    let retained = add(
        if keep_weights { weights_retained } else { 0 },
        graph_retained,
    )?;
    SystemMemoryAllocationQuote::new(id, peak, retained).map_err(stage_error)
}

impl CtcStages for DolphinStages {
    type Features = DolphinFeatures;
    type Encoded = (
        DolphinEncoderOutput,
        DolphinDecodePrefix,
        Option<PhraseBiasConfig>,
    );
    type Output = (String, String);

    fn from_view(request: &GgmlAsrExecutionViewRequest<'_>) -> Result<Self, Self::Error> {
        let proof = request.runtime_source_preflight();
        let scheme = parse_dolphin_language_scheme(proof.metadata()).map_err(stage_error)?;
        let metadata = parse_dolphin_execution_metadata(proof.metadata(), proof.tensor_index())
            .map_err(stage_error)?;
        let backend = request.resolved_runtime.backend();
        // The CPU mapped topology is qualified for F16/Q8 graph matrices.
        // The stored shape and element type, not a pack digest, select it.
        let mapped = backend == GgmlCpuGraphBackend::Cpu
            && proof
                .tensor_index()
                .tensors()
                .iter()
                .filter(|tensor| {
                    (is_encoder_tensor(&tensor.name) || is_decoder_tensor(&tensor.name))
                        && is_native_matmul_weight(&tensor.name, &tensor.dims)
                })
                .all(|tensor| matches!(tensor.ggml_type, GGML_TYPE_F16 | GGML_TYPE_Q8_0));
        Ok(Self {
            encoder: DolphinEncoderConfig::from_execution_metadata(&metadata, scheme),
            decoder: DolphinDecoderConfig::from_execution_metadata(&metadata),
            scheme,
            backend,
            mapped,
        })
    }

    fn graph_configs(self) -> [GgmlCpuGraphConfig; 2] {
        [
            DolphinEncoderRuntime::graph_config(self.backend),
            dolphin_decoder_runner_config(self.backend),
        ]
    }

    fn frontend(
        self,
        request: &GgmlAsrExecutionViewRequest<'_>,
    ) -> Result<Self::Features, Self::Error> {
        let tokens = tokenizer_tokens(request.runtime_source_preflight().metadata())?;
        let language = request.request_options.language.as_deref();
        let prefix = match self.scheme {
            DolphinLanguageScheme::Multilingual => {
                build_dolphin_multilingual_decode_prefix(tokens, language)
            }
            DolphinLanguageScheme::CnDialect => build_dolphin_decode_prefix(tokens, language),
        }
        .map_err(stage_error)?;
        let samples = &request.prepared_audio.samples_f32;
        let fbank = match self.scheme {
            DolphinLanguageScheme::CnDialect => DolphinFbankFrontend::new().compute(samples),
            DolphinLanguageScheme::Multilingual => DolphinEspnetFrontend::new().compute(samples),
        }
        .map_err(stage_error)?;
        Ok(DolphinFeatures {
            fbank,
            prefix,
            phrase_bias: request.request_options.phrase_bias.clone(),
        })
    }

    fn encode(
        self,
        encoder: &mut Self::Encoder,
        model: &Self::ModelData,
        features: Self::Features,
        _: &RequestExecutionContext,
    ) -> Result<Self::Encoded, Self::Error> {
        let DolphinFeatures {
            mut fbank,
            prefix,
            phrase_bias,
        } = features;
        let cmvn = |name| {
            model
                .weights
                .tensor(name)
                .ok_or_else(|| stage_error(format!("dolphin pack is missing '{name}'")))
        };
        apply_global_cmvn(
            &mut fbank.data,
            fbank.n_mels,
            cmvn(CMVN_MEAN_TENSOR)?,
            cmvn(CMVN_ISTD_TENSOR)?,
        )
        .map_err(stage_error)?;
        let output = if encoder.graph.supports_input_frames(fbank.n_frames) {
            let result = encoder.graph.encode(&fbank.data, fbank.n_frames);
            let release = encoder.graph.release_transient_compute_memory();
            let output = result.map_err(stage_error)?;
            release.map_err(stage_error)?;
            output
        } else {
            encode(
                &self.encoder,
                &encoder.weights,
                &fbank.data,
                fbank.n_frames,
                self.backend,
            )
            .map_err(stage_error)?
        };
        Ok((output, prefix, phrase_bias))
    }

    fn decode(
        self,
        decoder: &mut Self::Decoder,
        model: &Self::ModelData,
        (encoder, prefix, phrase_bias): Self::Encoded,
        context: &RequestExecutionContext,
    ) -> Result<Self::Output, Self::Error> {
        let tokens = tokenizer_tokens(&model.metadata)?;
        let token_id = |key| {
            model
                .metadata
                .get_u32(key)
                .ok_or_else(|| stage_error(format!("dolphin pack is missing '{key}'")))
        };
        // Hotword deep-biasing (native `context_module.*` fusion). Upstream's
        // `decode()` computes `ctc_logprobs` from the *unbiased* encoder output
        // before `apply_deep_biasing` replaces it, so only the decoder's
        // `attention_rescoring` input is biased -- the CTC prefix-beam n-best below
        // always reads `encoder.encoder_out` unchanged. When no hotwords are
        // requested this borrows the same buffer, so the no-hotword path pays no
        // extra graph build/copy (byte-identical to before this feature).
        let rescoring_encoder_out: std::borrow::Cow<'_, [f32]> = match phrase_bias.as_ref() {
            Some(config) if !config.is_empty() => {
                let hotword_token_ids: Vec<Vec<u32>> = config
                    .entries()
                    .iter()
                    .map(|entry| tokenize_hotword_phrase(tokens, entry.phrase()))
                    .collect();
                let context_emb = encode_hotword_context_embeddings_ggml(
                    &model.weights,
                    &hotword_token_ids,
                    tokens.len(),
                    self.backend,
                )
                .map_err(stage_error)?;
                let biased = apply_hotword_deep_biasing(
                    &model.weights,
                    &encoder.encoder_out,
                    encoder.frames,
                    &context_emb,
                    self.backend,
                )
                .map_err(stage_error)?;
                std::borrow::Cow::Owned(biased)
            }
            _ => std::borrow::Cow::Borrowed(encoder.encoder_out.as_slice()),
        };

        let decode_config = DolphinJointDecodeConfig {
            beam_size: DOLPHIN_BEAM_SIZE,
            ctc_weight: DOLPHIN_REFERENCE_RESCORE_CTC_WEIGHT,
            prompt_prefix: prefix.token_ids,
            eos_token_id: token_id(EOS_TOKEN_ID_KEY)?,
            blank_token_id: token_id(BLANK_TOKEN_ID_KEY)?,
        };
        let result = joint_decode_with_progress(
            &mut decoder.ctc_head,
            &mut decoder.rescore,
            &encoder.encoder_out,
            &rescoring_encoder_out,
            encoder.frames,
            &decode_config,
            &|| context.control.is_canceled(),
            context.decode_work_progress_observer(),
        )
        .map_err(stage_error)?;
        Ok((
            detokenize_char_tokens(&result, tokens),
            prefix.resolved_language,
        ))
    }
}

fn tokenizer_tokens(metadata: &GgufMetadata) -> Result<&[String], DolphinError> {
    metadata
        .get_string_array(TOKENIZER_TOKENS_KEY)
        .ok_or_else(|| {
            stage_error(format!(
                "dolphin pack is missing the '{TOKENIZER_TOKENS_KEY}' vocab"
            ))
        })
}

#[derive(Clone)]
pub(crate) struct DolphinGgmlExecutor(Arc<ModelExecutor<DolphinStages>>);

impl std::fmt::Debug for DolphinGgmlExecutor {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("DolphinGgmlExecutor")
            .finish_non_exhaustive()
    }
}

impl Default for DolphinGgmlExecutor {
    fn default() -> Self {
        Self(new_ctc_executor("openasr-dolphin-owner", 2))
    }
}

impl GgmlAsrViewExecutor for DolphinGgmlExecutor {
    fn executor_id(&self) -> &'static str {
        DOLPHIN_EXECUTOR_COMPONENT_ID
    }

    fn supports_phrase_bias(&self) -> bool {
        true
    }

    fn decoder_state_contract(
        &self,
        _: &crate::GgmlFamilyAdapterDescriptor,
    ) -> Result<GgmlAsrDecoderStateContract, GgmlAsrExecutionError> {
        Ok(GgmlAsrDecoderStateContract::NoPersistentState)
    }

    fn execute_view(
        &self,
        request: &GgmlAsrExecutionViewRequest<'_>,
    ) -> Result<GgmlAsrExecutionResult, GgmlAsrExecutionError> {
        let (text, language) = execute_ctc_view(&self.0, request, false)
            .map_err(request.executor_error(DOLPHIN_EXECUTOR_COMPONENT_ID))?;
        let duration = request.prepared_audio.samples_f32.len() as f32
            / request.prepared_audio.sample_rate_hz.max(1) as f32;
        Ok(GgmlAsrExecutionResult {
            transcription: Transcription::segment_if_nonempty(
                text,
                duration,
                Vec::new(),
                Some(language),
            ),
            carry_context: None,
            decode_truncation: None,
        })
    }

    fn evict_prepared_runtime_content_id(&self, content_id: &str) {
        self.0.evict(content_id);
    }

    fn unload_idle_state(&self) {
        self.0.clear();
    }
}

fn parse_dolphin_language_scheme(metadata: &GgufMetadata) -> Result<DolphinLanguageScheme, String> {
    super::runtime_contract::parse_dolphin_language_scheme_value(
        metadata.get_string(LANGUAGE_SCHEME_KEY),
    )
    .map_err(|error| error.to_string())
}

const DOLPHIN_STREAMING_EXECUTOR_ID: &str = "dolphin-ggml-snapshot-streaming-executor-v1";

impl GgmlAsrStreamingExecutor for DolphinGgmlExecutor {
    fn executor_id(&self) -> &'static str {
        DOLPHIN_STREAMING_EXECUTOR_ID
    }

    fn unload_idle_state(&self) {
        self.0.clear();
    }

    fn start_streaming_session(
        &self,
        request: &GgmlAsrStreamingSessionRequest,
    ) -> Result<Box<dyn NativeAsrSession>, GgmlAsrExecutionError> {
        let fail = |reason: String| GgmlAsrExecutionError::ExecutorFailed {
            executor_id: DOLPHIN_STREAMING_EXECUTOR_ID,
            adapter_id: request.selected_family.adapter_id,
            reason,
        };
        // Resolve the pack's language scheme once here so the streaming driver
        // can be told the minimum raw-sample count its frontend + encoder can
        // turn into output (see `minimum_encodable_samples` below): a trailing
        // window shorter than the Conv2dSubsampling4 receptive field (7 mel
        // frames, no padding) reaches `ggml_conv_2d`'s `im2col` precondition
        // and aborts the whole process instead of returning a Rust error (the
        // idle_unload short-press crash), so the driver must skip that decode
        // call entirely rather than rely on catching an error afterward.
        let preflight = request.runtime_source_preflight();
        let language_scheme = parse_dolphin_language_scheme(&preflight.metadata).map_err(fail)?;
        let min_frames = minimum_subsample_input_frames();
        let min_samples = match language_scheme {
            DolphinLanguageScheme::CnDialect => kaldi_min_samples_for_frames(min_frames),
            DolphinLanguageScheme::Multilingual => espnet_min_samples_for_frames(min_frames),
        };
        // Dolphin has no cheap CTC-greedy partial surface (the pipeline output
        // exposes only the rescored transcript), so partials re-decode the
        // trailing window through the same offline joint decode as the FINAL.
        // The shared re-decode session (used by every non-frame-sync family)
        // keeps the FINAL byte-identical to `execute()`; only the partial cadence
        // differs. Its adaptive throttle absorbs the heavier per-partial cost.
        build_seq2seq_streaming_session(
            self.clone(),
            DOLPHIN_STREAMING_EXECUTOR_ID,
            DOLPHIN_GGML_ADAPTER_ID,
            "dolphin",
            request,
            STREAMING_PARTIAL_TUNING_HEAVY_SNAPSHOT.with_minimum_encodable_samples(min_samples),
            Self::execute_view,
        )
    }
}
