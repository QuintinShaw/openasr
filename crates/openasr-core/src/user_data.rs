//! One startup boundary for the local Core stores.

use std::path::Path;

/// Prepare the stores before using a Core home. A caller must not proceed
/// with home-backed operations if preparation fails.
pub fn prepare_user_data(
    home: &Path,
) -> Result<Vec<String>, crate::realtime::history::DaemonHistoryStoreError> {
    let mut warnings = Vec::new();
    crate::realtime::history::history_store::prepare_history(home, &mut warnings)?;
    Ok(warnings)
}
