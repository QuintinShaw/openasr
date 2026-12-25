use super::*;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

fn options(track: Track) -> RecordingOptions {
    RecordingOptions {
        track,
        start_ms: 86_399_980,
        continuous: true,
        ..Default::default()
    }
}

#[test]
fn independent_tracks_shared_origin_overflow_and_clock_reset() -> StoreResult<()> {
    let dir = tempfile::tempdir()?;
    let a = Archive::open(dir.path())?;
    let (mut mic, mut worker) = FrameWorker::new(a.clone(), options(Track::Mic), 1, None)?;
    let (mut system, other) = FrameWorker::new(a.clone(), options(Track::System), 4, None)?;
    assert!(mic.try_push(0, &[1; 320], None)?);
    assert!(!mic.try_push(320, &[2; 320], None)?);
    assert!(system.try_push(320, &[3; 320], None)?);
    assert_eq!(worker.drain()?, 1);
    assert!(mic.try_push(640, &[4; 320], None)?);
    worker.drain()?;
    assert!(mic.try_push(960, &[5; 320], Some(GapKind::Clock))?);
    assert!(!mic.try_push(1600, &[6; 320], Some(GapKind::Pause))?);
    assert_eq!((mic.dropped_frames(), mic.high_water()), (2, 1));
    worker.finish(mic)?;
    other.finish(system)?;
    let entries = a.pending(10)?;
    let t = options(Track::Mic).start_ms;
    assert_eq!(
        entries
            .iter()
            .map(|e| (e.track, e.start_ms - t, e.end_ms - t))
            .collect::<Vec<_>>(),
        vec![
            (Track::Mic, 0, 20),
            (Track::System, 20, 40),
            (Track::Mic, 40, 60),
            (Track::Mic, 60, 80)
        ]
    );
    let gaps = a.gaps(t, t + 120)?;
    assert_eq!(
        gaps.iter()
            .map(|g| (g.track, g.start_ms - t, g.end_ms - t, g.kind))
            .collect::<Vec<_>>(),
        vec![
            (Track::System, 0, 20, GapKind::Device),
            (Track::Mic, 20, 40, GapKind::Overflow),
            (Track::Mic, 80, 100, GapKind::Pause),
            (Track::Mic, 100, 120, GapKind::Overflow)
        ]
    );
    a.record_gap(&gaps[1])?;
    assert_eq!(
        Archive::open_read_only(dir.path())?.gaps(t + 20, t + 40)?,
        gaps[1..2]
    );
    Ok(())
}

struct BusyTap(Arc<AtomicUsize>);
impl FrameTap for BusyTap {
    fn try_frame(&mut self, f: FrameView<'_>) -> bool {
        assert_eq!(f.session, "default");
        assert_eq!(
            (f.track, f.sequence, f.monotonic_ms, f.utc_anchor_ms),
            (Track::Mic, 0, 20, 86_399_980)
        );
        assert_eq!(
            (f.sample_rate_hz, f.channels, f.sample_count),
            (16000, 1, 320)
        );
        assert_eq!(f.discontinuity, Some(GapKind::Device));
        assert_eq!(f.pcm, &[0; 320]);
        self.0.fetch_add(1, Ordering::Relaxed);
        false
    }
    fn clear(&mut self) {
        self.0.fetch_add(10, Ordering::Relaxed);
    }
}

#[test]
fn ephemeral_pre_vad_observer_cleared_before_drain_revoke_or_drop() -> StoreResult<()> {
    let dir = tempfile::tempdir()?;
    let a = Archive::open(dir.path())?;
    let calls = Arc::new(AtomicUsize::new(0));
    for mode in 0..3 {
        let (mut input, mut worker) = FrameWorker::new(
            a.clone(),
            RecordingOptions {
                continuous: false,
                ..options(Track::Mic)
            },
            2,
            Some(Box::new(BusyTap(calls.clone()))),
        )?;
        assert!(input.try_push(320, &[0; 320], None)?);
        worker.drain()?;
        assert!(input.try_push(640, &[0; 320], None)?);
        if mode == 0 {
            worker.finish(input)?;
        } else {
            if mode == 1 {
                worker.clear()?;
            } else {
                drop(worker);
            }
            assert!(input.try_push(960, &[0; 320], None).is_err());
        }
        assert_eq!(calls.load(Ordering::Relaxed), 11 * (mode + 1));
    }
    assert!(a.pending(10)?.is_empty());
    assert!(
        a.gaps(0, MAX_MS)?
            .iter()
            .any(|g| g.kind == GapKind::Silence && g.end_ms == 86_400_040)
    );
    Ok(())
}

struct RevokingTap {
    authorized: Arc<AtomicBool>,
    clears: Arc<AtomicUsize>,
}

impl FrameTap for RevokingTap {
    fn try_frame(&mut self, frame: FrameView<'_>) -> bool {
        assert_eq!(frame.sequence, 0);
        assert!(self.authorized.swap(false, Ordering::Relaxed));
        true
    }

    fn clear(&mut self) {
        self.clears.fetch_add(1, Ordering::Relaxed);
    }
}

#[test]
fn drain_while_rechecks_before_pop_and_clear_discards_revoked_frames() -> StoreResult<()> {
    let dir = tempfile::tempdir()?;
    let archive = Archive::open(dir.path())?;
    let opts = options(Track::Mic);
    let start = opts.start_ms;
    let authorized = Arc::new(AtomicBool::new(true));
    let clears = Arc::new(AtomicUsize::new(0));
    let (mut input, mut worker) = FrameWorker::new(
        archive.clone(),
        opts,
        2,
        Some(Box::new(RevokingTap {
            authorized: authorized.clone(),
            clears: clears.clone(),
        })),
    )?;
    assert!(input.try_push(0, &[1; 320], None)?);
    assert!(input.try_push(640, &[2; 320], Some(GapKind::Device))?);
    assert_eq!(
        worker.drain_while(|| authorized.load(Ordering::Relaxed))?,
        1
    );
    assert_eq!(
        worker.drain_while(|| authorized.load(Ordering::Relaxed))?,
        0
    );
    assert_eq!(input.pending.load(Ordering::Relaxed), 1);
    assert_eq!(clears.load(Ordering::Relaxed), 0);

    worker.clear()?;
    assert_eq!(clears.load(Ordering::Relaxed), 1);
    assert!(matches!(
        input.try_push(960, &[3; 320], None),
        Err(Invalid("closed frame lane"))
    ));
    let entries = archive.pending(10)?;
    assert_eq!(entries.len(), 1);
    assert_eq!(
        (entries[0].start_ms, entries[0].end_ms),
        (start, start + 20)
    );
    assert!(archive.gaps(start, start + 60)?.is_empty());
    Ok(())
}

#[test]
fn invalid_positions_do_not_advance_and_only_full_lanes_drop() -> StoreResult<()> {
    let dir = tempfile::tempdir()?;
    let a = Archive::open(dir.path())?;
    let opts = options(Track::Mic);
    assert!(FrameWorker::new(a.clone(), opts.clone(), 0, None).is_err());
    let (mut input, worker) = FrameWorker::new(a.clone(), opts, 2, None)?;
    for sample in [1, u64::MAX - 15] {
        assert!(input.try_push(sample, &[0; 320], None).is_err());
    }
    assert!(input.try_push(0, &[0; 320], None)?);
    assert!(input.try_push(0, &[0; 320], None).is_err());
    assert!(input.try_push(320, &[0; 320], None)?);
    assert_eq!((input.high_water(), input.dropped_frames()), (2, 0));
    assert!(!input.try_push(640, &[0; 320], None)?);
    assert!(!input.try_push(960, &[0; 320], None)?);
    assert_eq!((input.high_water(), input.dropped_frames()), (2, 2));
    worker.finish(input)?;
    let gaps = a.gaps(0, MAX_MS)?;
    assert_eq!(gaps.len(), 1);
    let t = options(Track::Mic).start_ms;
    assert_eq!(
        (gaps[0].kind, gaps[0].start_ms, gaps[0].end_ms),
        (GapKind::Overflow, t + 40, t + 80)
    );
    Ok(())
}

#[test]
fn full_lane_preserves_reconnects_and_reports_metadata_exhaustion() -> StoreResult<()> {
    let dir = tempfile::tempdir()?;
    let a = Archive::open(dir.path())?;
    let (mut input, worker) = FrameWorker::new(a.clone(), options(Track::System), 1, None)?;
    assert!(input.try_push(0, &[0; 320], None)?);
    for i in 1..=8 {
        assert!(!input.try_push(i * 640, &[0; 320], Some(GapKind::Device))?);
    }
    assert!(input.try_push(9 * 640, &[0; 320], None).is_err());
    worker.finish(input)?;
    let gaps = a.gaps(0, MAX_MS)?;
    assert_eq!(gaps.len(), 16);
    for pair in gaps.chunks_exact(2) {
        assert_eq!(
            (pair[0].kind, pair[1].kind),
            (GapKind::Device, GapKind::Overflow)
        );
        assert_eq!(pair[0].end_ms, pair[1].start_ms);
    }
    Ok(())
}

#[test]
fn concurrent_nonfull_lane_preserves_a_simulated_day_of_frames() -> StoreResult<()> {
    // Start each round with one batch queued. Even if the producer runs the
    // entire round first, the queue cannot fill. Rendezvous only in the test;
    // exercise the actual frame handoff without doing a day of disk/codec work.
    const BATCH: u64 = 32;
    const FRAMES: u64 = 24 * 60 * 60 * 50;
    let dir = tempfile::tempdir()?;
    let a = Archive::open(dir.path())?;
    let opts = options(Track::Mic);
    let origin = opts.start_ms;
    let (mut input, worker) = FrameWorker::new(a, opts, 100, None)?;
    let push = |input: &mut FrameInput, i: u64| {
        assert!(input.try_push(i * 320, &[i as i16; 320], None).unwrap());
    };
    for i in 0..BATCH {
        push(&mut input, i);
    }
    let (done, ready) = sync_channel(0);
    let producer = std::thread::spawn(move || {
        for start in (BATCH..FRAMES).step_by(BATCH as usize) {
            for i in start..start + BATCH {
                push(&mut input, i);
            }
            done.send(()).unwrap();
        }
        input
    });
    for i in 0..FRAMES {
        let frame = worker.try_receive()?.unwrap();
        assert_eq!(frame.sequence, i);
        assert_eq!(frame.start, origin + i as i64 * 20);
        assert_eq!(frame.pcm[0], i as i16);
        assert!(frame.losses.0[0].is_none());
        if (i + 1).is_multiple_of(BATCH) && i + 1 < FRAMES {
            ready.recv().unwrap();
        }
    }
    let mut input = producer.join().unwrap();
    assert_eq!(input.dropped_frames(), 0);
    assert!((32..=64).contains(&input.high_water()));
    assert_eq!(input.pending.load(Ordering::Relaxed), 0);
    assert!(worker.try_receive()?.is_none());
    worker.clear()?;
    assert!(input.try_push(FRAMES * 320, &[0; 320], None).is_err());
    Ok(())
}
