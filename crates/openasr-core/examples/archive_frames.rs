//! `cargo run -p openasr-core --example archive_frames` (synthetic, offline).
use openasr_core::archive::{
    ARCHIVE_VERSION, Archive, ArchiveError, FrameWorker, RecordingOptions, Track,
};

fn main() -> Result<(), ArchiveError> {
    assert_eq!(ARCHIVE_VERSION, 1);
    let dir = tempfile::tempdir()?;
    let archive = Archive::open(dir.path())?;
    // Desktop samples UTC once at monotonic zero. Align capture stream starts
    // to that clock, then advance by sample count, not callback arrival time.
    let options = RecordingOptions {
        session: "demo".into(),
        start_ms: 1735689600000,
        offset_minutes: 480,
        continuous: true,
        ..Default::default()
    };
    let (mut mic, mut mic_worker) = FrameWorker::new(archive.clone(), options.clone(), 8, None)?;
    let (mut system, mut system_worker) = FrameWorker::new(
        archive.clone(),
        RecordingOptions {
            track: Track::System,
            ..options.clone()
        },
        8,
        None,
    )?;
    // Callback side only. False means a drop; still advance the sample clock.
    assert!(mic.try_push(0, &[0; 320], None)?);
    assert!(system.try_push(320, &[0; 320], None)?);
    // On independent archive workers, not the realtime callbacks:
    mic_worker.drain()?;
    system_worker.drain()?;
    // Pause or erase: stop callbacks, invalidate observers and drain both.
    mic_worker.finish(mic)?;
    system_worker.finish(system)?;
    assert_eq!(archive.pending(10)?.len(), 2);
    assert_eq!(
        archive.gaps(options.start_ms, options.start_ms + 40)?.len(),
        1
    );
    archive.delete_window(options.start_ms, options.start_ms + 40)?;
    // New authorization uses a new lane. Revoke discards undispatched PCM.
    let (mut input, worker) = FrameWorker::new(archive.clone(), options.clone(), 8, None)?;
    assert!(input.try_push(0, &[0; 320], None)?);
    worker.clear()?;
    assert!(input.try_push(320, &[0; 320], None).is_err());
    drop(input);
    let (mut input, worker) = FrameWorker::new(archive, options, 8, None)?;
    drop(worker); // Also invalidates; use finish for durable finalization.
    assert!(input.try_push(0, &[0; 320], None).is_err());
    Ok(())
}
