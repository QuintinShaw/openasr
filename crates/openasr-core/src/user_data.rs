//! One startup boundary for the local Core stores.

use std::path::Path;

#[derive(Debug, thiserror::Error)]
pub enum UserDataError {
    #[error(transparent)]
    History(#[from] crate::realtime::history::DaemonHistoryStoreError),
    #[error(transparent)]
    VoiceId(#[from] crate::diarize::voice_id::VoiceIdStoreError),
}

/// Prepare the stores before using a Core home. A caller must not proceed
/// with home-backed operations if preparation fails.
pub fn prepare_user_data(home: &Path) -> Result<Vec<String>, UserDataError> {
    let mut warnings = Vec::new();
    crate::realtime::history::history_store::prepare_history(home, &mut warnings)?;
    crate::diarize::voice_id::prepare_voice_id(home, &mut warnings, &mut Vec::new())?;
    Ok(warnings)
}
