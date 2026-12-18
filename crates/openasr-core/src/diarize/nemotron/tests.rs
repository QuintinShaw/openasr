use super::*;
use crate::device::{
    execution_policy::AcceleratedDeviceConstraint, execution_route::ExecutionProvider,
};

fn test_route() -> (
    GgmlCpuGraphBackend,
    ExecutionIntent,
    Option<ExecutionProvider>,
) {
    use ExecutionProvider as Provider;
    use GgmlCpuGraphBackend as Backend;
    let value =
        std::env::var("OPENASR_GGML_BACKEND").expect("select a benchmark backend explicitly");
    let provider = match value.as_str() {
        "cpu" => return (Backend::Cpu, ExecutionIntent::CpuOnly, Some(Provider::Cpu)),
        "gpu" => return (Backend::Gpu, ExecutionIntent::AcceleratedOnly, None),
        "metal" => Provider::Metal,
        "cuda" => Provider::Cuda,
        "hip" => Provider::Hip,
        "vulkan" => Provider::Vulkan,
        other => panic!("unsupported benchmark backend {other:?}"),
    };
    let backend = if provider == Provider::Metal {
        Backend::Metal
    } else {
        Backend::Gpu
    };
    (
        backend,
        ExecutionIntent::ConstrainedAcceleratedOnly(AcceleratedDeviceConstraint::Provider(
            provider,
        )),
        Some(provider),
    )
}

use crate::ggml_runtime::GgmlCpuGraphBackend;

#[test]
fn request_thread_cap_is_local_and_respects_the_runtime_limit() {
    let counts =
        [Some(1), None, Some(7), Some(2), None].map(|limit| runtime::worker_count(4, limit));
    assert_eq!(counts, [1, 4, 4, 2, 4]);
}

#[test]
fn splits_overlap_without_losing_single_speaker_evidence() {
    let mut t = Timeline::default();
    t.frame(&[0.9, 0.5]);
    t.frame(&[0.9, 0.6]);
    t.frame(&[0.9, 0.2]);
    let out = t.finish();
    assert_eq!(out.turns.len(), 4);
    assert!(out.centroids.is_empty());
    assert_eq!(
        out.turns.iter().map(|t| t.overlap).collect::<Vec<_>>(),
        [false, true, true, false]
    );
    assert_eq!(out.turns[3].range, TimeRange::new(0.02, 0.03));
}

#[test]
fn commits_only_new_frames_and_flushes_partial_blocks_once() {
    for frames in [0, 1, 7, 8, 2719, 2720, 2721, 6079, 8160] {
        let mut observed = 0;
        let out = run::<()>(
            frames,
            |_, _| Ok(()),
            |start, n, history| {
                assert_eq!(history.len(), if start == 0 { 0 } else { 304 * 512 });
                let mut probs = vec![0.; (history.len() / 512 + n) * 64];
                for p in probs.chunks_exact_mut(8) {
                    p[7] = 1.;
                }
                Ok((vec![0.; n * 512], probs, vec![0.; 512]))
            },
            |p, done| {
                observed += p.len() / 8;
                assert_eq!(done, observed);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(observed, frames);
        assert_eq!(out.turns.len(), usize::from(frames > 0));
        if frames > 0 {
            assert_eq!(out.turns[0].range, TimeRange::new(0., frames as f64 / 100.));
        }
    }
}

#[test]
#[ignore = "requires a local verified pack and an explicit mono f32 fixture"]
fn offline_differential() {
    use std::{env, fs, time::Instant};
    let data = fs::read(env::var("OPENASR_DIAR_PCM").unwrap()).unwrap();
    let pcm: Vec<_> = data
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    drop(data);
    let (backend, _, expected) = test_route();
    let load = Instant::now();
    let (preflight, id) = pack::prepare().unwrap();
    let snapshot = preflight
        .immutable_snapshot_matching_content_id(&id)
        .unwrap();
    drop(preflight);
    let mut runtime = runtime::Runtime::new(&snapshot, backend).unwrap();
    drop(snapshot);
    let label = runtime.backend_label();
    let actual = ExecutionProvider::from_backend_name(label.split_once(':').unwrap().1);
    eprintln!("execution={label}");
    if let Some(provider) = expected {
        assert_eq!(actual, provider);
    } else {
        assert!(matches!(
            actual,
            ExecutionProvider::Cuda | ExecutionProvider::Hip | ExecutionProvider::Vulkan
        ));
    }
    eprintln!(
        "backend={backend:?} load={:.6}",
        load.elapsed().as_secs_f64()
    );
    for i in 0..env::var("OPENASR_DIAR_RUNS").map_or(1, |v| v.parse().unwrap()) {
        let mut scores = Vec::with_capacity(pcm.len() / 160 * 8);
        let started = Instant::now();
        let timeline = run::<String>(
            pcm.len() / 160,
            |_, _| Ok(()),
            |start, n, h| runtime.infer(&pcm, start, n, &h, None),
            |p, _| {
                scores.extend_from_slice(p);
                Ok(())
            },
        )
        .unwrap();
        eprintln!(
            "pass={i} seconds={:.6} turns={}",
            started.elapsed().as_secs_f64(),
            timeline.turns.len()
        );
        assert_eq!(scores.len(), pcm.len() / 160 * 8);
        assert!(scores.iter().all(|p| (0.0..=1.0).contains(p)));
        if i == 0
            && let Ok(path) = env::var("OPENASR_DIAR_SCORES")
        {
            fs::write(
                path,
                scores
                    .iter()
                    .flat_map(|p| p.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        }
    }
}

#[test]
#[ignore = "requires Transformers untrimmed classifier logits and cache frame indices"]
fn replay_reference_history() {
    use std::{fs, path::PathBuf};
    let dir = PathBuf::from(std::env::var("OPENASR_DIAR_CACHE").unwrap());
    let mut h = History::default();
    for i in 0..2 {
        let logits = fs::read(dir.join(format!("classifier{i}.f32"))).unwrap();
        let p: Vec<f32> = logits
            .chunks_exact(4)
            .map(|c| 1. / (1. + (-f32::from_le_bytes(c.try_into().unwrap())).exp()))
            .collect();
        let ids: Vec<f32> = (i * CHUNK..(i + 1) * CHUNK)
            .flat_map(|id| std::iter::repeat_n(id as f32, 512))
            .collect();
        h.advance(&ids, &p, &[-1.; 512]);
        let actual: Vec<i32> = h
            .embeddings
            .chunks_exact(512)
            .map(|v| v[0] as i32)
            .collect();
        let expected: Vec<i32> = fs::read_to_string(dir.join(format!("cache{i}.txt")))
            .unwrap()
            .lines()
            .map(|s| s.parse().unwrap())
            .collect();
        assert_eq!(actual, expected);
    }
}

#[test]
fn timeline_budget_rejects_overflow_before_allocation() {
    let mut turns = Vec::new();
    let mut budget = TurnBudget::default();
    assert!(budget.grow(&mut turns, usize::MAX).is_err());
    assert!(budget.0.is_none());
    assert_eq!(turns.capacity(), 0);
}

#[test]
#[ignore = "requires a verified pack and multi-chunk speech in OPENASR_DIAR_PCM"]
fn recording_isolation_and_cancellation() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let bytes = std::fs::read(std::env::var("OPENASR_DIAR_PCM").unwrap()).unwrap();
    let pcm = PcmSlice::from(
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect::<Vec<_>>(),
    );
    assert!(pcm.len() > CHUNK * 8 * 160);
    let services = Arc::new(NativeExecutionServices::for_local_process().unwrap());
    let canceled = Arc::new(AtomicBool::new(false));
    let progress = WorkProgressObserver::new({
        let flag = Arc::clone(&canceled);
        move |done, total| {
            if done > 0 && done < total {
                flag.store(true, Ordering::Release);
            }
        }
    });
    let (_, intent, _) = test_route();
    let result = diarize(
        pcm.clone(),
        services.clone(),
        intent.clone(),
        Some(1),
        &|| canceled.load(Ordering::Acquire),
        &progress,
    );
    assert!(matches!(result, Err(BackendError::TranscriptionCanceled)));
    let infer = |audio| {
        diarize(
            audio,
            services.clone(),
            intent.clone(),
            None,
            &|| false,
            &WorkProgressObserver::new(|_, _| {}),
        )
        .unwrap()
    };
    let expected = infer(pcm.clone());
    assert!(!expected.0.turns.is_empty());
    assert!(expected.1.0.is_some());
    std::thread::scope(|scope| {
        let quiet = scope.spawn(|| {
            infer(PcmSlice::from(vec![0.; pcm.len()]))
                .0
                .turns
                .is_empty()
        });
        let replay = infer(pcm.clone());
        assert_eq!(expected.0.turns, replay.0.turns);
        assert!(quiet.join().unwrap());
    });
}
