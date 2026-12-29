//! Dolphin policy: only matrix products prefer native pack bytes. Embeddings,
//! position tables, convolutions and vectors always use their f32 view.

use super::encoder_graph::DolphinWeightProvider;
use crate::ggml_runtime::{
    GgmlCpuGraphConfig, GgmlCpuGraphError, GgmlCpuGraphRunner, GgmlLoadedWeightContext,
    GgmlStaticTensor, GgmlStaticTensorArena, StaticWeightBuilder,
};

/// Only descriptors are session-local. FP16 stores WeNet dimensions and Q8
/// stores reversed dimensions; both have the same contiguous input axis.
/// Drop views before the loaded context, and both before the graph runner.
pub(super) struct PackViews {
    arena: GgmlStaticTensorArena,
    loaded: GgmlLoadedWeightContext,
}

impl PackViews {
    pub(super) fn new(
        runner: &GgmlCpuGraphRunner,
        provider: &dyn DolphinWeightProvider,
        count: usize,
    ) -> Result<Option<Self>, GgmlCpuGraphError> {
        let Some(preflight) = provider.cpu_preflight() else {
            return Ok(None);
        };
        let loaded = runner.load_gguf_weight_context_from_preflight(preflight)?;
        let arena =
            runner.start_static_tensor_arena(GgmlCpuGraphConfig::metadata_context_bytes(count))?;
        Ok(Some(Self { arena, loaded }))
    }

    pub(super) fn matrix(
        &self,
        name: &str,
        cols: usize,
        rows: usize,
    ) -> Result<GgmlStaticTensor, WeightError> {
        let tensor = self
            .loaded
            .tensor(name)
            .ok_or_else(|| WeightError::MissingWeight { name: name.into() })?;
        self.arena
            .reshape_loaded_tensor_2d(tensor, cols, rows, "dolphin_matrix")
            .map_err(|source| WeightError::Ggml {
                stage: "matrix_view",
                source,
            })
    }
}

#[derive(Debug, thiserror::Error)]
pub(crate) enum WeightError {
    #[error("missing weight tensor '{name}'")]
    MissingWeight { name: String },
    #[error("weight '{name}' has {actual} values, expected {expected}")]
    WeightLen {
        name: String,
        expected: usize,
        actual: usize,
    },
    #[error("GGML backend failed at {stage}: {source}")]
    Ggml {
        stage: &'static str,
        source: GgmlCpuGraphError,
    },
}

pub(super) struct WeightBuilder<'a, 'arena, 'w> {
    pub views: Option<&'a PackViews>,
    pub uploads: &'a mut StaticWeightBuilder<'arena, 'w>,
    pub provider: &'w dyn DolphinWeightProvider,
    pub label: &'static str,
}

impl WeightBuilder<'_, '_, '_> {
    pub(super) fn f32(
        &mut self,
        name: &str,
        dims: &[usize],
        stage: &'static str,
    ) -> Result<GgmlStaticTensor, WeightError> {
        let values = self
            .provider
            .tensor(name)
            .ok_or_else(|| WeightError::MissingWeight { name: name.into() })?;
        self.uploads
            .f32(dims, values, self.label)
            .map_err(|source| match source {
                GgmlCpuGraphError::TensorUploadElementCountMismatch {
                    expected, actual, ..
                } => WeightError::WeightLen {
                    name: name.into(),
                    expected,
                    actual,
                },
                source => WeightError::Ggml { stage, source },
            })
    }

    pub(super) fn w1(&mut self, name: &str, len: usize) -> Result<GgmlStaticTensor, WeightError> {
        self.f32(name, &[len], "weight_alloc_1d")
    }

    pub(super) fn w2(
        &mut self,
        name: &str,
        cols: usize,
        rows: usize,
    ) -> Result<GgmlStaticTensor, WeightError> {
        if let Some(views) = self.views {
            return views.matrix(name, cols, rows);
        }
        // Native blocks already have the input dimension contiguous. Never
        // retry a malformed or unsupported native binding through f32.
        if let Some(native) = self.provider.native_weight(name) {
            return self
                .uploads
                .native_matmul([cols, rows], native.ggml_type, native.bytes, self.label)
                .map_err(|source| WeightError::Ggml {
                    stage: "weight_alloc_2d_native",
                    source,
                });
        }
        self.f32(name, &[cols, rows], "weight_alloc_2d")
    }

    pub(super) fn w4(
        &mut self,
        name: &str,
        x: usize,
        y: usize,
        z: usize,
        w: usize,
    ) -> Result<GgmlStaticTensor, WeightError> {
        self.f32(name, &[x, y, z, w], "weight_alloc_4d")
    }
}
