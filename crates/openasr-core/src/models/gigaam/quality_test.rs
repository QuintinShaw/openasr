//! Opt-in parity capture. Only the scorer reads reference text and official results.
use crate::{
    ExecutionTarget, NativeBackend, NativeBackendBatch, NativeExecutionReceiptCollector,
    NativeExecutionServices, PackCandidate, PackVerifier, RequestSource, Transcription,
    TranscriptionBackend, TranscriptionRequest, VerifiedPack, write_owner_only_file_atomically,
};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, env, fs, path::PathBuf, sync::Arc};

#[derive(Deserialize)]
struct Manifest {
    cases: BTreeMap<String, Case>,
    short: Vec<String>,
    long: Vec<String>,
    batch: Vec<String>,
    stream: Vec<String>,
    packet_schedules_samples: BTreeMap<String, Vec<usize>>,
}
#[derive(Deserialize)]
struct Case {
    file: String,
    sha256: String,
    frames: usize,
}

// The API exposes f32 seconds. Widening a rounded endpoint directly to
// JSON f64 can put it beyond the exact PCM duration. Only canonicalize
// the endpoint itself; an extra ULP is a real failure, not a tolerance.
fn file_time(seconds: f32, frames: usize) -> f64 {
    let duration = frames as f64 / 16_000.0;
    assert!((0.0..=duration as f32).contains(&seconds));
    if seconds == duration as f32 {
        duration
    } else {
        f64::from(seconds)
    }
}

#[test]
fn file_time_preserves_the_pcm_endpoint() {
    assert_eq!(file_time(33.84, 541_440), 33.84);
    assert_eq!(file_time(1.25, 541_440), 1.25);
}

#[test]
#[should_panic]
fn file_time_rejects_one_ulp_past_the_endpoint() {
    file_time(33.84_f32.next_up(), 541_440);
}

fn setting(key: &str) -> String {
    env::var(format!("GIGAAM_{key}")).unwrap()
}
fn selected(key: &str, value: &str) -> bool {
    env::var(format!("GIGAAM_{key}")).map_or(true, |filter| {
        filter.is_empty() || filter.split(',').any(|s| s == value)
    })
}

struct Run {
    manifest: Manifest,
    data: PathBuf,
    pack: VerifiedPack,
    variant: String,
    model: String,
    target: ExecutionTarget,
    services: Arc<NativeExecutionServices>,
    output: PathBuf,
    rows: Vec<Value>,
    matched: usize,
}
impl Case {
    fn path(&self, data: &std::path::Path, name: &str) -> PathBuf {
        assert_eq!(self.file, format!("{name}.wav"));
        assert!(
            name.bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        );
        data.join(&self.file)
    }
    fn pcm(&self, path: &std::path::Path) -> Vec<i16> {
        let wav = fs::read(path).unwrap();
        assert_eq!(hex::encode(Sha256::digest(&wav)), self.sha256);
        // Only the pinned corpus's canonical PCM16 header is accepted. Avoid
        // resampling and a float round trip before packetization.
        assert_eq!(&wav[..4], b"RIFF");
        assert_eq!(
            &wav[8..40],
            b"WAVEfmt \x10\0\0\0\x01\0\x01\0\x80\x3e\0\0\0\x7d\0\0\x02\0\x10\0data"
        );
        assert_eq!(wav.len() - 44, self.frames * 2);
        wav[44..]
            .chunks_exact(2)
            .map(|p| i16::from_le_bytes([p[0], p[1]]))
            .collect()
    }
}

impl Run {
    fn path(&self, name: &str) -> PathBuf {
        self.manifest.cases[name].path(&self.data, name)
    }
    fn pcm(&self, name: &str) -> Vec<i16> {
        self.manifest.cases[name].pcm(&self.path(name))
    }
    fn request(&self, name: &str, head: &str) -> TranscriptionRequest {
        let mut r = TranscriptionRequest::new(self.path(name), &self.model)
            .with_source(RequestSource::CliTranscribe)
            .with_model_pack_path(Some(self.pack.path().to_owned()))
            .with_execution_target(Some(self.target.clone()))
            .with_punctuation(false);
        r.word_timestamps = true;
        r.gigaam.raw = Some(head == "raw");
        // An explicit override disables the production file planner.
        r.execution_context = Arc::new(
            (*r.execution_context)
                .clone()
                .with_native_execution_receipt(NativeExecutionReceiptCollector::new()),
        );
        r
    }
    fn key(&self, mode: &str, name: &str, head: &str) -> Value {
        json!({"mode":mode,"variant":self.variant,"case":name,"sha256":self.manifest.cases[name].sha256,"head":head})
    }
    fn pending(&mut self, key: &Value) -> bool {
        self.matched += 1;
        !self
            .rows
            .iter()
            .any(|row| key.as_object().unwrap().iter().all(|(k, v)| row[k] == *v))
    }
    fn attest_backend(
        &self,
        provider: crate::device::execution_route::ExecutionProvider,
        device: &str,
    ) {
        let path = self.output.with_extension("backend.json");
        let actual = json!({"provider":format!("{provider:?}"),"device":device,"pack":self.pack.content_id(),"storage":setting("QUANT")});
        if path.try_exists().unwrap() {
            let previous: Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
            assert_eq!(
                previous, actual,
                "cannot mix execution backends in a capture"
            );
        } else {
            assert!(self.rows.is_empty());
            write_owner_only_file_atomically(&path, &serde_json::to_vec(&actual).unwrap()).unwrap();
        }
    }
    fn save(&mut self, row: Value) {
        self.rows.push(row);
        let mut bytes = Vec::new();
        for item in &self.rows {
            serde_json::to_writer(&mut bytes, item).unwrap();
            bytes.push(b'\n');
        }
        // An interruption must never leave an unterminated JSONL record.
        write_owner_only_file_atomically(&self.output, &bytes).unwrap();
    }
    fn files(&mut self, backend: &NativeBackend, names: &[String], head: &str, batch: bool) {
        let mut keys = Vec::new();
        let mut requests = Vec::new();
        let mut receipts = Vec::new();
        for (index, name) in names.iter().enumerate() {
            let mut key = self.key(if batch { "batch" } else { "offline" }, name, head);
            if batch {
                key["index"] = json!(index);
            }
            keys.push((self.pending(&key), key));
            let request = self.request(name, head);
            receipts.push(
                request
                    .execution_context
                    .native_execution_receipt()
                    .unwrap(),
            );
            requests.push(request);
        }
        if !keys.iter().any(|(pending, _)| *pending) {
            return;
        }
        // Always replay the complete ordered batch, even after interruption.
        let mut window = NativeBackendBatch::default();
        let mut results: Box<dyn Iterator<Item = _> + '_> = if batch {
            Box::new(backend.transcribe_batch_items(&mut window, requests))
        } else {
            Box::new(std::iter::once(backend.transcribe(requests.pop().unwrap())))
        };
        for ((pending, mut key), receipt) in keys.into_iter().zip(receipts) {
            let result: Transcription = results.next().unwrap().unwrap();
            if !batch && self.manifest.long.contains(&names[0]) {
                let metadata = result.longform.as_ref().expect("missing longform plan");
                assert!(metadata.chunk_count > 1);
                assert!(
                    metadata
                        .provenance
                        .iter()
                        .any(|p| p == super::longform::PROVENANCE)
                );
            }
            let snapshot = receipt.snapshot();
            eprintln!(
                "{key} facts={:?} placement={:?}",
                snapshot.facts, snapshot.placement
            );
            let facts = snapshot.facts.expect("missing native execution facts");
            assert_eq!(facts.pack_content_id, self.pack.content_id());
            assert_eq!(facts.actual_provider, Some(facts.selected_provider));
            self.attest_backend(
                facts.selected_provider,
                facts.actual_stable_device_id.as_deref().unwrap(),
            );
            assert!(result.truncated_decodes.is_empty());
            if pending {
                let frames = self.manifest.cases[key["case"].as_str().unwrap()].frames;
                key["text"] = json!(result.text);
                key["words"] = json!(
                    result
                        .segments
                        .iter()
                        .flat_map(|s| &s.words)
                        .map(|w| json!({"word":w.word,"start":file_time(w.start, frames),"end":file_time(w.end, frames)}))
                        .collect::<Vec<_>>()
                );
                self.save(key);
            }
        }
        assert!(results.next().is_none());
    }
}

#[test]
#[ignore = "requires a converted GigaAM pack and isolated quality corpus"]
fn gigaam_quality() {
    let data = PathBuf::from(setting("DATA"));
    let manifest: Manifest =
        serde_json::from_slice(&fs::read(data.join("manifest.json")).unwrap()).unwrap();
    let output = PathBuf::from(setting("OUTPUT"));
    let rows = if output.try_exists().unwrap() {
        fs::read_to_string(&output)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    } else {
        Vec::new()
    };
    let pack = PackVerifier
        .verify_candidate(PackCandidate::new(setting("PACK")))
        .unwrap();
    let variant = setting("VARIANT");
    let family = format!("gigaam-v4-{variant}");
    let meta = pack.preflight().metadata();
    use super::package_import::{META_MODEL_ID, META_STORAGE, META_VARIANT};
    assert_eq!(meta.get_string(META_VARIANT), Some(variant.as_str()));
    let id = meta.get_string(META_MODEL_ID).unwrap();
    assert_eq!(crate::parse_model_ref(id).unwrap().family, family);
    let model = id.to_owned();
    assert_eq!(
        meta.get_string(META_STORAGE),
        Some(setting("QUANT").as_str())
    );
    let target = match setting("DEVICE").as_str() {
        "cpu" => ExecutionTarget::Cpu,
        "accelerated" => ExecutionTarget::Accelerated,
        id => ExecutionTarget::Device(id.to_owned()),
    };
    eprintln!(
        "pack={} model={model} storage={:?} target={target:?}",
        pack.content_id(),
        meta.get_string(META_STORAGE)
    );
    let services = Arc::new(NativeExecutionServices::for_local_process().unwrap());
    let backend = NativeBackend::new(services.clone());
    let mut run = Run {
        manifest,
        data,
        pack,
        variant,
        model,
        target,
        services,
        output,
        rows,
        matched: 0,
    };
    for name in run.manifest.cases.keys() {
        drop(run.pcm(name));
    }
    for head in ["raw", "e2e"] {
        if !selected("HEAD", head) {
            continue;
        }
        if selected("MODE", "offline") {
            for name in run
                .manifest
                .short
                .iter()
                .chain(&run.manifest.long)
                .cloned()
                .collect::<Vec<_>>()
            {
                if selected("CASE", &name) {
                    run.files(&backend, &[name], head, false);
                }
            }
        }
        if selected("MODE", "batch") && run.manifest.batch.iter().any(|n| selected("CASE", n)) {
            run.files(&backend, &run.manifest.batch.clone(), head, true);
        }
        if selected("MODE", "stream") {
            for name in run.manifest.stream.clone() {
                if !selected("CASE", &name) {
                    continue;
                }
                let pcm = run.pcm(&name);
                for ms in [160u16, 320, 640] {
                    if !selected("CONTEXT", &ms.to_string()) {
                        continue;
                    }
                    for (schedule, sizes) in run.manifest.packet_schedules_samples.clone() {
                        if !selected("SCHEDULE", &schedule) {
                            continue;
                        }
                        let mut key = run.key("stream", &name, head);
                        key["future_context_ms"] = json!(ms);
                        key["schedule"] = json!(schedule);
                        if run.pending(&key) {
                            run.stream(key, &pcm, &sizes, ms, head);
                        }
                    }
                }
            }
        }
    }
    assert!(run.matched > 0, "no matching requests");
}

#[cfg(test)]
impl Run {
    // RealtimeAudioFrame accepts only whole milliseconds. Exercise the same
    // native PCM driver before that transport boundary for arbitrary packets.
    fn stream(&mut self, mut key: Value, pcm: &[i16], sizes: &[usize], ms: u16, head: &str) {
        use super::{
            executor::NativeStream, runtime_owner::RuntimePool, stream_limit::StreamBatchLimit,
        };
        use crate::models::{
            device_greedy_token::{
                decode_logits_consumers_for_request, resolved_runtime_for_family_candidate,
            },
            ggml_asr_executor::{GgmlAsrDecoderStatePlanningInput, GgmlAsrExecutionOptions},
            graph_runtime_config::install_request_inference_threads_override,
            native_execution_services::{
                ExecutionLaneKey, ExecutionObservationSink, install_execution_observation_sink,
                install_native_execution_services, install_resolved_execution_lane,
            },
        };
        let descriptor = crate::arch::builtin_adapter_descriptor(self.pack.model_architecture());
        let policy = crate::arch::family_auto_gpu_policy_for_model_architecture(
            descriptor.model_architecture,
        );
        let inventory = crate::device::execution_route::enumerate_compute_devices_from_ggml(
            &crate::ggml_available_devices(),
        );
        let plan = self
            .services
            .policy_resolver()
            .resolve(
                self.target.clone().into(),
                policy,
                descriptor.execution_capabilities,
                &inventory,
            )
            .unwrap();
        let candidate = plan.candidates().first().unwrap();
        let consumers =
            decode_logits_consumers_for_request(descriptor.adapter_id, false, true, false);
        let runtime = resolved_runtime_for_family_candidate(
            candidate,
            policy,
            descriptor.adapter_id,
            consumers,
        );
        let lane = ExecutionLaneKey::from_candidate(candidate, runtime.backend()).unwrap();
        let sink = ExecutionObservationSink::new();
        let _observation = install_execution_observation_sink(sink.clone());
        let _scope = install_native_execution_services(&self.services);
        let _lane = install_resolved_execution_lane(lane.clone());
        let mut options = GgmlAsrExecutionOptions {
            word_timestamps: true,
            ..Default::default()
        };
        options.gigaam.raw = Some(head == "raw");
        options.gigaam.future_context_ms = Some(ms);
        let _threads = install_request_inference_threads_override(options.inference_threads);
        let planning = GgmlAsrDecoderStatePlanningInput::for_streaming_session(
            self.pack.preflight(),
            &options,
            lane.backend(),
        )
        .unwrap();
        let limit =
            StreamBatchLimit::from_invocation(usize::from(ms) / 40, planning.envelope).unwrap();
        let pool = RuntimePool::default();
        let actor = pool
            .checkout(
                &self.pack,
                &lane,
                runtime.backend(),
                options.inference_threads,
            )
            .unwrap();
        let mut stream =
            NativeStream::new(&self.pack, actor, limit, options.word_timestamps).unwrap();
        let mut text = String::new();
        let mut words = Vec::new();
        let mut events = Vec::new();
        assert!(!sizes.is_empty() && sizes.iter().all(|&n| n > 0));
        let mut offset = 0;
        for &size in sizes.iter().cycle() {
            let n = size.min(pcm.len() - offset);
            let packet = pcm[offset..offset + n]
                .iter()
                .map(|&v| f32::from(v) / 32768.)
                .collect::<Vec<_>>();
            let output = stream.push_pcm(&packet, n == 0).unwrap();
            let part = if options.gigaam.raw == Some(true) {
                output.raw
            } else {
                output.e2e
            };
            let published = part
                .words
                .iter()
                .map(|w| json!({"word":w.word,"start":w.start,"end":w.end}))
                .collect::<Vec<_>>();
            events.push(json!({"samples":n,"delta":part.text.as_str(),"words":published}));
            text.push_str(part.text.as_str());
            words.extend(published);
            if n == 0 {
                break;
            }
            offset += n;
        }
        eprintln!("{key} lane={lane:?}");
        let observations = sink.observations();
        let actual = observations
            .first()
            .expect("missing live streaming backend observation");
        for observed in &observations {
            assert_eq!(observed.actual_provider, lane.provider());
            assert_eq!(observed.actual_stable_id, actual.actual_stable_id);
        }
        eprintln!(
            "actual={:?} {} {}",
            actual.actual_provider, actual.actual_stable_id, actual.backend_name
        );
        self.attest_backend(actual.actual_provider, &actual.actual_stable_id);
        key["text"] = json!(text);
        key["words"] = json!(words);
        key["events"] = json!(events);
        self.save(key);
    }
}

fn cpu_fixture(name: &str) -> (PathBuf, Vec<i16>) {
    let data = PathBuf::from(setting("DATA"));
    let manifest: Manifest =
        serde_json::from_slice(&fs::read(data.join("manifest.json")).unwrap()).unwrap();
    let case = &manifest.cases[name];
    let path = case.path(&data, name);
    let pcm = case.pcm(&path);
    assert!(!pcm.is_empty());
    (path, pcm)
}

#[test]
#[ignore = "requires GIGAAM_PACK, GIGAAM_DATA and one short speech GIGAAM_CASE"]
fn gigaam_cpu_resident_actor_reused_until_idle_unload() {
    use crate::models::runtime_receipts::{RuntimeReceiptEvent, RuntimeReceiptSnapshot};
    const WORKER: &str = "openasr-gigaam-owner";
    let pack = PathBuf::from(setting("PACK"));
    let (wav, _) = cpu_fixture(&setting("CASE"));
    let backend = NativeBackend::for_pack_test();
    let services = backend.execution_services();
    let receipts = services.runtime_receipts();
    let transcribe = || {
        backend
            .transcribe_pack_fixture(
                pack.clone(),
                "gigaam",
                wav.clone(),
                crate::GgmlAsrBackendPreference::CpuOnly,
            )
            .0
    };
    let text = transcribe();
    assert!(!text.trim().is_empty());
    let first = receipts.snapshot();
    assert_eq!(transcribe(), text);
    backend.assert_fixture_actor_reused(WORKER, &first);

    // Same pack, lane and text are insufficient proof after a pool clear.
    let actor = receipts
        .owner_descriptor("pinned-runtime-actor", None, Some(WORKER), None)
        .unwrap();
    let owner_id = |snapshot: &RuntimeReceiptSnapshot| {
        let mut owners = snapshot.live_owners.iter().filter(|o| {
            o.descriptor.component == actor.component && o.descriptor.source == actor.source
        });
        let id = owners.next().expect("live GigaAM actor").id;
        assert!(owners.next().is_none());
        id
    };
    let original = owner_id(&first);
    services.unload_idle_native_model_runtime_caches();
    assert!(
        !receipts
            .snapshot()
            .live_owners
            .iter()
            .any(|o| o.id == original)
    );
    assert_eq!(transcribe(), text);
    let rebuilt = receipts.snapshot();
    assert!(rebuilt.completeness.complete);
    assert_eq!(rebuilt.scope_id, first.scope_id);
    assert_ne!(owner_id(&rebuilt), original);
    assert!(!rebuilt.events.iter().any(|event| {
        matches!(event, RuntimeReceiptEvent::OwnerReused { owner_id, .. } if *owner_id == original)
    }));
}

#[test]
#[ignore = "requires GIGAAM_PACK, GIGAAM_DATA and distinct GIGAAM_CASE and GIGAAM_SECOND_CASE speech clips"]
fn gigaam_cpu_native_session_flush_and_close() {
    use crate::{
        NativeAsrExecutor, NativeAsrHardwareTarget, NativeAsrModelAdapter, NativeAsrRequestOptions,
        NativeAsrSessionContext, NativeAsrStreamingSessionConfig, NativeBackendExecutor,
        RealtimeAudioFormat, RealtimeAudioFrame, RealtimeEvent, RealtimeTranscriptEvent,
    };
    let (_, first) = cpu_fixture(&setting("CASE"));
    let (_, second) = cpu_fixture(&setting("SECOND_CASE"));
    assert_ne!(first.as_slice(), second.as_slice());
    let pack = PackVerifier
        .verify_candidate(PackCandidate::new(setting("PACK")))
        .unwrap();
    assert!(pack.proves_asr_family("gigaam", "gigaam"));
    let id = pack
        .preflight()
        .metadata()
        .get_string(super::package_import::META_MODEL_ID)
        .unwrap()
        .to_owned();
    let adapter = crate::native_runtime_model_adapter_for_verified_pack(pack).unwrap();
    assert!(adapter.capabilities().supports_true_streaming);
    let model = adapter.model_pack_ref(id).unwrap();
    let executor = NativeBackendExecutor::new(Arc::new(
        NativeExecutionServices::for_local_process().unwrap(),
    ));
    let transcribe = |session_id: &str, clips: &[&[i16]]| {
        let mut session = executor
            .start_streaming_session(
                &adapter,
                &model,
                NativeAsrHardwareTarget::Cpu,
                NativeAsrSessionContext::new(session_id),
                NativeAsrRequestOptions::new(),
                NativeAsrStreamingSessionConfig::new().with_punctuation(false),
            )
            .unwrap();
        let format = RealtimeAudioFormat::pcm16_mono_16khz();
        let size = format.sample_count_for_duration_ms(20).unwrap();
        let mut sequence = 0;
        let mut events = session.poll_events().unwrap();
        let mut utterances = Vec::new();
        for (index, pcm) in clips.iter().enumerate() {
            let closing = index + 1 == clips.len();
            let start_ms = sequence * 20;
            for chunk in pcm.chunks(size) {
                let mut samples = chunk.to_vec();
                samples.resize(size, 0);
                let frame =
                    RealtimeAudioFrame::new(sequence + 1, sequence * 20, format, samples).unwrap();
                sequence += 1;
                events.extend(session.push_audio(frame).unwrap());
            }
            assert!(!events.iter().any(|e| e.event_type == "transcript.final"));
            events.extend(if closing {
                session.close().unwrap()
            } else {
                session.flush().unwrap()
            });
            let mut finals = events.iter().filter_map(|e| match &e.event {
                RealtimeEvent::Transcript(RealtimeTranscriptEvent::Final(t)) => Some(t),
                _ => None,
            });
            let transcript = finals.next().expect("boundary must drain speech");
            assert!(transcript.is_final && !transcript.text.trim().is_empty());
            assert_eq!(transcript.start_ms, start_ms);
            assert_eq!(transcript.end_ms, sequence * 20);
            utterances.push((transcript.utterance_id.clone(), transcript.text.clone()));
            assert!(finals.next().is_none());
            assert_eq!(
                events
                    .iter()
                    .filter(|e| e.event_type == "session.closed")
                    .count(),
                usize::from(closing)
            );
            if closing {
                assert!(events.iter().any(|e| e.event_type == "audio.input.stopped"));
                assert!(session.close().unwrap().is_empty());
            } else {
                assert!(events.iter().any(|e| e.event_type == "audio.input.started"));
                assert!(session.flush().unwrap().is_empty());
            }
            events.clear();
        }
        utterances
    };

    // A stale final can carry a fresh ID and timestamps. Compare each boundary
    // against the same speech decoded in its own fresh session.
    let first_only = transcribe("gigaam_first", &[&first]);
    let second_only = transcribe("gigaam_second", &[&second]);
    assert_ne!(first_only[0].1, second_only[0].1);
    let utterances = transcribe("gigaam_continuous", &[&first, &second]);
    assert_ne!(utterances[0].0, utterances[1].0);
    assert_eq!(utterances[0].1, first_only[0].1);
    assert_eq!(utterances[1].1, second_only[0].1);
}
