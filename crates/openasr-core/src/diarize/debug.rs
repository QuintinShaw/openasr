//! Shared opt-in gate for diarization decision traces, which may contain text.

pub(crate) fn diarize_debug_enabled() -> bool {
    crate::stage_timing::diagnostics().tokens
}
