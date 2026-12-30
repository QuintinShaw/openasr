use crate::ggml_runtime::{GgmlCpuGraphBackend, GgmlCpuGraphConfig};

pub(crate) fn whisper_parallel_encoder_and_decoder_static_enabled(
    backend: GgmlCpuGraphBackend,
    allow_persistent_session_reuse: bool,
) -> bool {
    !(allow_persistent_session_reuse && backend.is_gpu_class())
}

pub(crate) fn whisper_decoder_persistent_cross_cache_f16_upload_enabled(
    backend: GgmlCpuGraphBackend,
    requires_f32_rhs: bool,
) -> bool {
    matches!(backend, GgmlCpuGraphBackend::Cpu) || (backend.is_gpu_class() && !requires_f32_rhs)
}

pub(crate) fn whisper_decoder_persistent_cross_cache_default_f32_rhs_on_cpu_enabled() -> bool {
    whisper_decoder_persistent_cross_cache_default_f32_rhs_on_cpu_enabled_with_env(
        std::env::var(GgmlCpuGraphConfig::CPU_ACCELERATOR_ENV)
            .ok()
            .as_deref(),
    )
}

pub(crate) fn whisper_decoder_persistent_cross_cache_default_f32_rhs_on_cpu_enabled_with_env(
    raw: Option<&str>,
) -> bool {
    GgmlCpuGraphConfig::cpu_accelerator_enabled_with_env(raw, GgmlCpuGraphBackend::Cpu)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn longform_metal_disables_parallel_encoder_and_decoder_static_by_default() {
        assert!(!whisper_parallel_encoder_and_decoder_static_enabled(
            GgmlCpuGraphBackend::Metal,
            true,
        ));
    }

    #[test]
    fn short_metal_keeps_parallel_encoder_and_decoder_static_enabled() {
        assert!(whisper_parallel_encoder_and_decoder_static_enabled(
            GgmlCpuGraphBackend::Metal,
            false,
        ));
    }

    #[test]
    fn longform_cpu_keeps_parallel_encoder_and_decoder_static_enabled() {
        assert!(whisper_parallel_encoder_and_decoder_static_enabled(
            GgmlCpuGraphBackend::Cpu,
            true,
        ));
    }

    #[test]
    fn longform_gpu_disables_parallel_encoder_and_decoder_static_by_default() {
        assert!(!whisper_parallel_encoder_and_decoder_static_enabled(
            GgmlCpuGraphBackend::Gpu,
            true,
        ));
    }

    #[test]
    fn gpu_persistent_cross_cache_f16_upload_matches_metal_policy() {
        assert!(whisper_decoder_persistent_cross_cache_f16_upload_enabled(
            GgmlCpuGraphBackend::Gpu,
            false,
        ));
        assert!(!whisper_decoder_persistent_cross_cache_f16_upload_enabled(
            GgmlCpuGraphBackend::Gpu,
            true,
        ));
    }
}
