use super::*;
use openasr_core::{
    CatalogModelKind, DeviceAddressability, ExecutionTarget, GgmlBackendKind, LicenseClass,
    PhysicalResourceKey, RouteDeviceKind, ggml_runtime::GgmlDeviceMemory,
};
use profile::{Trial, Window};

fn device(
    provider: ExecutionProvider,
    ordinal: usize,
    id: Option<&str>,
) -> EnumeratedComputeDevice {
    let cpu = provider == ExecutionProvider::Cpu;
    EnumeratedComputeDevice {
        provider,
        stable_id: format!("{provider}{ordinal}"),
        description: "Test device".into(),
        registry_ordinal: ordinal,
        kind: if cpu {
            RouteDeviceKind::Cpu
        } else {
            RouteDeviceKind::Accelerated
        },
        ggml_kind: if cpu {
            GgmlBackendKind::Cpu
        } else {
            GgmlBackendKind::Gpu
        },
        memory: Some(GgmlDeviceMemory {
            free_bytes: 1000,
            total_bytes: 2000,
        }),
        buffer_alignment: Some(256),
        addressability: id
            .and_then(PhysicalResourceKey::new)
            .map(|physical_key| DeviceAddressability::ExactlyAddressable { physical_key })
            .unwrap_or(DeviceAddressability::NotExactlyAddressable { reason: "no id" }),
        device_id: id.map(str::to_owned),
        hardware_vendor: None,
    }
}

pub(super) fn trial() -> Trial {
    Trial {
        device: 0,
        placement: ExecutionPlacement::CpuOnly,
        first_seconds: 1.5,
        restart_seconds: None,
        probe_seconds: 11.0,
        serial_samples: 3,
        serial_rtf: 0.10,
        serial_peak_rss_bytes: Some(500),
        serial_dedicated_commit_bytes: None,
        windows: vec![
            Window {
                jobs: 2,
                rtf: 0.096,
                peak_rss_bytes: Some(510),
                dedicated_commit_bytes: None,
            },
            Window {
                jobs: 4,
                rtf: 0.075,
                peak_rss_bytes: Some(550),
                dedicated_commit_bytes: None,
            },
            Window {
                jobs: 8,
                rtf: 0.06,
                peak_rss_bytes: Some(600),
                dedicated_commit_bytes: None,
            },
        ],
    }
}

fn limits(host: Option<u64>) -> forecast::Limits<'static> {
    static EMPTY: std::sync::LazyLock<forecast::Forecast> =
        std::sync::LazyLock::new(forecast::Forecast::default);
    forecast::Limits {
        host,
        pack_bytes: 1,
        digest: "",
        forecast: &EMPTY,
    }
}

fn profile() -> Profile {
    Profile::new(
        "example:q4_k",
        &"a".repeat(64),
        "key".into(),
        0.001,
        vec![trial()],
        true,
    )
    .unwrap()
}

#[test]
fn executable_fingerprint_still_hashes_every_byte_before_device_details() {
    use sha2::{Digest, Sha256};
    use std::io::{Error, Read};
    let image = (0..=255u8).cycle().take(131_089).collect::<Vec<_>>();
    for n in [0, 63, 65_535, 65_536, 65_537, image.len()] {
        let mut key = profile::hash_image(&image[..n]).unwrap();
        key.update(b"device");
        let reference = Sha256::new_with_prefix(&image[..n])
            .chain_update(b"device")
            .finalize();
        assert_eq!(key.finish().as_ref(), &reference[..]);
    }
    struct InterruptedOnce(bool);
    impl Read for InterruptedOnce {
        fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
            if std::mem::take(&mut self.0) {
                return Err(std::io::ErrorKind::Interrupted.into());
            }
            Ok(0)
        }
    }
    let interrupted = image[..63].chain(InterruptedOnce(true)).chain(&image[63..]);
    assert_eq!(
        profile::hash_image(interrupted).unwrap().finish().as_ref(),
        &Sha256::digest(&image)[..]
    );

    struct Broken;
    impl Read for Broken {
        fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
            Err(Error::other("incomplete executable"))
        }
    }
    assert!(profile::hash_image(image.as_slice().chain(Broken)).is_err());
}

#[test]
fn a_cached_choice_uses_the_same_executable_and_device_key_as_calibration() {
    let devices = device_inventory();
    let mut data = profile();
    data.fingerprint = profile::fingerprint(&devices).expect("calibration key");
    let primary = (0, ExecutionPlacement::CpuOnly);
    let mock = [device(ExecutionProvider::Cpu, 0, None)];
    let pick = |count| {
        data.trials[0]
            .choose_available(count, limits(Some(600)), &mock)
            .unwrap()
    };
    let serial = pick(1);
    let batch = pick(8);
    assert!(!data.verified_change(&devices, primary, serial, None));
    assert!(!data.verified_change(&devices, primary, batch, Some(8)));
    assert!(data.verified_change(&devices, primary, batch, None));
    let another_route = (1, ExecutionPlacement::FullDevice);
    assert!(data.verified_change(&devices, another_route, serial, None));
    data.fingerprint.push('0');
    assert!(!data.verified_change(&devices, primary, batch, None));
    assert!(!data.verified_change(&devices, another_route, serial, None));
}

#[test]
fn windows_need_available_memory_and_enough_files_for_a_measured_gain() {
    let devices = [device(ExecutionProvider::Cpu, 0, None)];
    let p = profile();
    let choose = |n, bytes| {
        p.best(n, None, None, limits(bytes), &devices)
            .map(|c| c.jobs)
    };
    assert_eq!(choose(8, Some(600)), Some(8));
    assert_eq!(choose(7, Some(600)), Some(4));
    assert_eq!(choose(8, Some(580)), Some(4));
    assert_eq!(choose(3, Some(600)), Some(1));
    assert_eq!(choose(8, Some(499)), None);
    assert_eq!(choose(8, None), None);
    assert_eq!(budget(Some(1000), Some(800)), Some(720));
    assert_eq!(budget(Some(1000), Some(2000)), Some(1000));
    assert_eq!(budget(Some(1000), None), None);
}

#[test]
fn tails_keep_the_selected_route_and_only_use_measured_windows() {
    let devices = [device(ExecutionProvider::Cpu, 0, None)];
    let widths = |t: &Trial, budget| {
        let memory = limits(Some(budget));
        let first = t.choose_available(13, memory, &devices).unwrap();
        t.windows_from(first, memory, &devices)
            .map(|w| w.jobs)
            .collect::<Vec<_>>()
    };
    let mut t = trial();
    assert_eq!(widths(&t, 600), [8, 4, 1]);
    assert_eq!(widths(&t, 580), [4, 1]);
    t.windows.remove(1);
    assert_eq!(widths(&t, 600), [8, 1]);
}

#[test]
fn publish_a_short_group_first_without_adding_unmeasured_work() {
    let hint = |automatic_jobs| {
        Arc::new(FileExecutionPreference {
            pack_sha256: "a".repeat(64),
            route: device(ExecutionProvider::Cpu, 0, None)
                .to_resolved_route()
                .cache_key(),
            placement: ExecutionPlacement::CpuOnly,
            primary_only: false,
            automatic_jobs,
        })
    };
    let widths = |sizes: &[u8], mut count: usize| {
        let plan = FilePlan(sizes.iter().map(|&n| hint(Some(n))).collect());
        let mut result = Vec::new();
        while count > 0 {
            let jobs = plan.for_files(count).unwrap().automatic_jobs.unwrap();
            result.push(jobs);
            count -= usize::from(jobs);
        }
        result
    };
    assert_eq!(widths(&[8, 4, 2, 1], 15), [1, 2, 4, 8]);
    assert_eq!(widths(&[8, 1], 11), [1, 1, 1, 8]);
    assert_eq!(widths(&[8, 4, 1], 12), [4, 8]);
    assert_eq!(widths(&[8, 1], 16), [8, 8]);
    assert_eq!(widths(&[1], 3), [1, 1, 1]);
    let manual = FilePlan(vec![hint(None)]);
    assert_eq!(manual.for_files(7).unwrap().automatic_jobs, None);
}

#[test]
fn automatic_windows_must_pay_for_startup_and_an_unfilled_tail() {
    let gpu = [device(ExecutionProvider::Cuda, 0, Some("0000:03:00.0"))];
    let mut p = profile();
    let t = &mut p.trials[0];
    t.placement = ExecutionPlacement::FullDevice;
    t.first_seconds = 1.26;
    t.serial_rtf = 0.0136;
    t.serial_dedicated_commit_bytes = Some(400);
    t.windows.truncate(1);
    t.windows[0].rtf = 0.0121;
    t.windows[0].dedicated_commit_bytes = Some(410);
    let choose = |files, jobs| {
        p.best(files, None, jobs, limits(Some(1000)), &gpu)
            .unwrap()
            .jobs
    };
    // A repeatable warm speedup can be too small for a single invocation.
    assert_eq!(choose(8, None), 1);
    assert_eq!(choose(8, Some(2)), 2);
    assert_eq!(choose(256, None), 2);

    let cpu = [device(ExecutionProvider::Cpu, 0, None)];
    let mut p = profile();
    p.trials[0].windows.retain(|w| w.jobs == 8);
    p.trials[0].windows[0].rtf = 0.088;
    let choose = |files| {
        p.best(files, None, None, limits(Some(1000)), &cpu)
            .unwrap()
            .jobs
    };
    assert_eq!(choose(8), 8);
    assert_eq!(choose(15), 1);
    assert_eq!(choose(16), 8);
}

#[test]
fn compare_windows_after_pricing_the_whole_command() {
    let devices = [device(ExecutionProvider::Cpu, 0, None)];
    let mut p = profile();
    p.fingerprint_seconds = 0.20;
    // Four files save 11% in isolation, but miss the gate after verification.
    // Eight save 17% over serial and only 7% over the rejected four.
    p.trials[0].windows[1].rtf = 0.089;
    p.trials[0].windows[2].rtf = 0.083;
    let pick = |files, free| {
        p.best(files, None, None, limits(Some(free)), &devices)
            .unwrap()
            .jobs
    };
    assert_eq!(pick(4, 600), 1);
    assert_eq!(pick(8, 600), 8);
    assert_eq!(pick(8, 580), 1);
    // For a longer batch four already qualify. Prefer them to a marginal win.
    assert_eq!(pick(32, 600), 4);
    assert_eq!(pick(32, 580), 4);
}

#[test]
fn only_changes_to_default_execution_pay_for_verification() {
    let gpu = device(ExecutionProvider::Cuda, 0, Some("0000:03:00.0"));
    let devices = [gpu, device(ExecutionProvider::Cpu, 1, None)];
    let mut p = profile();
    p.fingerprint_seconds = 0.75;
    let t = &mut p.trials[0];
    t.placement = ExecutionPlacement::FullDevice;
    t.first_seconds = 0.66;
    t.serial_rtf = 0.0092;
    t.serial_dedicated_commit_bytes = Some(400);
    t.windows.retain(|w| w.jobs == 8);
    t.windows[0].rtf = 0.0051;
    t.windows[0].dedicated_commit_bytes = Some(410);
    let pick = |p: &Profile, n, jobs| {
        let c = p.best(n, None, jobs, limits(Some(1000)), &devices).unwrap();
        (c.device, c.jobs)
    };
    assert_eq!(pick(&p, 8, None), (0, 1));
    assert_eq!(pick(&p, 8, Some(8)), (0, 8));
    assert_eq!(pick(&p, 32, None), (0, 8));

    // Moving even a single request to another device also needs the full key.
    let mut cpu = trial();
    cpu.device = 1;
    cpu.first_seconds = 0.35;
    cpu.serial_rtf = 0.03;
    cpu.windows.clear();
    p.trials.push(cpu);
    assert_eq!(pick(&p, 1, None), (0, 1));
    p.fingerprint_seconds = 0.01;
    assert_eq!(pick(&p, 1, None), (1, 1));
    p.fingerprint_seconds = -0.1;
    assert!(!p.valid(devices.len()));
}

#[test]
fn a_saved_speedup_still_needs_room_for_a_cold_file_window() {
    let home = tempfile::tempdir().unwrap();
    let catalog = openasr_core::load_embedded_signed_catalog(home.path()).unwrap();
    let model = catalog
        .models
        .iter()
        .find(|m| m.id == "cohere-transcribe-2.0-nano")
        .unwrap();
    let services = NativeExecutionServices::for_local_process().unwrap();
    let mut devices = [device(ExecutionProvider::Cpu, 0, None)];
    devices[0].memory = None;
    let pack = 402_058_176;
    let pick = |free| {
        let mut p = profile();
        p.restrict_windows(&services, model, pack, &devices, free);
        let limits = forecast::Limits {
            pack_bytes: pack,
            ..limits(free)
        };
        p.best(8, None, None, limits, &devices).map(|c| c.jobs)
    };
    // The measured peak alone fits. The model, headroom and workspaces
    // must fit together before we can expect a grouped invocation.
    assert_eq!(pick(Some(1 << 30)), Some(1));
    assert_eq!(pick(Some(2 << 30)), Some(4));
    assert_eq!(pick(Some(4 << 30)), Some(8));
    assert_eq!(pick(None), None);
}

#[test]
fn a_fast_full_batch_cannot_hide_an_expensive_tail() {
    let devices = [
        device(ExecutionProvider::Cpu, 0, None),
        device(ExecutionProvider::Cpu, 1, None),
    ];
    let mut p = profile();
    p.trials[0].windows.retain(|w| w.jobs == 8);
    let mut steady = trial();
    steady.device = 1;
    steady.windows.clear();
    steady.serial_rtf = 0.070;
    p.trials.push(steady);
    let choose = |n| {
        p.best(n, None, None, limits(Some(1000)), &devices)
            .unwrap()
            .device
    };
    assert_eq!(choose(8), 0);
    assert_eq!(choose(15), 1);
    assert_eq!(choose(16), 0);
}

#[test]
fn recheck_cached_batch_growth_even_with_plenty_of_free_memory() {
    const MIB: u64 = 1 << 20;
    let mut devices = [device(ExecutionProvider::Cpu, 0, None)];
    let mut t = trial();
    t.serial_peak_rss_bytes = Some(1024 * MIB);
    t.windows[2].peak_rss_bytes = Some(1281 * MIB);
    assert_eq!(
        t.choose_available(8, limits(Some(u64::MAX)), &devices)
            .unwrap()
            .jobs,
        4
    );
    t.windows[2].peak_rss_bytes = Some(1280 * MIB);
    assert_eq!(
        t.choose_available(8, limits(Some(u64::MAX)), &devices)
            .unwrap()
            .jobs,
        8
    );
    devices[0] = device(ExecutionProvider::Vulkan, 0, Some("0000:03:00.0"));
    devices[0].memory = Some(GgmlDeviceMemory {
        total_bytes: 4 << 30,
        free_bytes: 3 << 30,
    });
    t.serial_dedicated_commit_bytes = Some(256 * MIB);
    t.windows[2].dedicated_commit_bytes = Some(385 * MIB);
    assert_eq!(
        t.choose_available(8, limits(Some(u64::MAX)), &devices)
            .unwrap()
            .jobs,
        1
    );
    t.windows[2].dedicated_commit_bytes = Some(384 * MIB);
    assert_eq!(
        t.choose_available(8, limits(Some(u64::MAX)), &devices)
            .unwrap()
            .jobs,
        8
    );
}

#[test]
fn dedicated_memory_is_separate_and_ambiguous_device_ids_are_rejected() {
    let mut devices = vec![
        device(ExecutionProvider::Vulkan, 0, None),
        device(ExecutionProvider::Cpu, 1, None),
    ];
    assert!(probe::target(&devices, &devices[0]).is_err());
    devices[0] = device(ExecutionProvider::Vulkan, 0, Some("0000:01:00.0"));
    let route = probe::target(&devices, &devices[0]).unwrap();
    assert_eq!(route, ExecutionTarget::Device("vulkan:test-device".into()));
    let mut p = profile();
    let mut cpu = trial();
    cpu.device = 1;
    p.trials.push(cpu);
    p.trials[0].placement = ExecutionPlacement::FullDevice;
    p.trials[0].serial_rtf = 0.02;
    p.trials[0].serial_dedicated_commit_bytes = Some(850);
    assert_eq!(
        p.best(1, None, None, limits(Some(1000)), &devices)
            .unwrap()
            .device,
        0
    );
    devices[0].memory.as_mut().unwrap().free_bytes = 800;
    assert_eq!(
        p.best(1, None, None, limits(Some(1000)), &devices)
            .unwrap()
            .device,
        1
    );
    devices[0].memory = None;
    assert_eq!(
        p.best(1, None, None, limits(Some(1000)), &devices)
            .unwrap()
            .device,
        1
    );
}

#[test]
fn discrete_startup_is_paid_once_even_when_the_user_limits_jobs() {
    let devices = [
        device(ExecutionProvider::Cuda, 0, Some("0000:03:00.0")),
        device(ExecutionProvider::Cpu, 1, None),
    ];
    let mut gpu = trial();
    gpu.placement = ExecutionPlacement::FullDevice;
    gpu.serial_dedicated_commit_bytes = Some(400);
    gpu.first_seconds = 2.0;
    gpu.serial_rtf = 0.02;
    gpu.windows.clear();
    let mut cpu = trial();
    cpu.device = 1;
    cpu.windows.clear();
    let mut p = profile();
    p.trials = vec![gpu, cpu];
    let pick = |n, seconds, jobs| {
        p.best(n, seconds, jobs, limits(Some(1000)), &devices)
            .unwrap()
            .device
    };
    assert_eq!(pick(1, None, None), 1);
    assert_eq!(pick(1, Some(2.0), None), 1);
    assert_eq!(pick(1, Some(28.0), None), 0);
    assert_eq!(pick(8, None, Some(1)), 0);
    assert_eq!(pick(8, Some(6.0), Some(2)), 1);
    p.trials[0].probe_seconds = 0.0;
    assert!(!p.matches("key", devices.len()));
    p.trials[0].probe_seconds = 18.0;
    assert!(!p.matches("key", devices.len()));
}

#[test]
fn vulkan_restart_timing_changes_only_startup_and_respects_current_memory() {
    let devices = [
        device(ExecutionProvider::Vulkan, 0, Some("0000:03:00.0")),
        device(ExecutionProvider::Cpu, 1, None),
    ];
    let mut gpu = trial();
    gpu.placement = ExecutionPlacement::FullDevice;
    gpu.serial_dedicated_commit_bytes = Some(400);
    gpu.first_seconds = 7.38;
    gpu.serial_rtf = 0.030;
    gpu.windows.clear();
    let mut cpu = trial();
    cpu.device = 1;
    cpu.first_seconds = 0.93;
    cpu.serial_rtf = 0.043;
    cpu.windows.clear();
    let mut p = profile();
    p.trials = vec![gpu, cpu];
    let pick = |p: &Profile| p.best(8, None, None, limits(Some(1000)), &devices).unwrap();
    assert_eq!(pick(&p).device, 1);
    p.trials[0].restart_seconds = Some(0.91);
    assert_eq!(pick(&p).device, 0);
    assert_eq!(pick(&p).rtf, 0.030);
    assert_eq!(p.trials[0].first_seconds, 7.38);
    let routes = [
        (0, ExecutionPlacement::FullDevice),
        (1, ExecutionPlacement::CpuOnly),
    ];
    assert_eq!(p.follows_policy(&devices, &routes, 8), cfg!(windows));
    assert_eq!(windows_discrete_vulkan(&devices[0]), cfg!(windows));
    assert!(!windows_discrete_vulkan(&devices[1]));
    assert!(!repeat_start(&devices[0], 1));
    assert!(!repeat_start(&devices[1], 2));
    p.trials[0].serial_dedicated_commit_bytes = Some(950);
    assert_eq!(pick(&p).device, 1);
    p.trials[1].restart_seconds = Some(0.05);
    assert!(!p.follows_policy(&devices, &routes, 8));
    p.trials[0].restart_seconds = Some(0.0);
    assert!(!p.matches("key", devices.len()));
}

#[test]
fn the_pack_order_cannot_override_measured_latency_or_a_partial_comparison() {
    let home = tempfile::tempdir().unwrap();
    let catalog = openasr_core::load_embedded_signed_catalog(home.path()).unwrap();
    let model = catalog
        .models
        .iter()
        .find(|m| m.id == "whisper-tiny")
        .unwrap();
    let quant = model.quants.iter().find(|q| q.quant == "q8_0").unwrap();
    let id = format!("{}:{}", model.id, quant.quant);
    let packs = [Pack {
        model,
        quant,
        runtime_id: id.clone(),
        installed: None,
        recommended: true,
        limit: 8,
        routes: vec![
            (0, ExecutionPlacement::FullDevice),
            (1, ExecutionPlacement::CpuOnly),
        ],
    }];
    let mut devices = [
        device(ExecutionProvider::Hip, 0, Some("0000:03:00.0")),
        device(ExecutionProvider::Cpu, 1, None),
    ];
    devices[0].memory = Some(GgmlDeviceMemory {
        free_bytes: 2 << 30,
        total_bytes: 4 << 30,
    });
    let forecast = forecast::Forecast::load();
    let memory = Some(4 << 30);
    let mut gpu = trial();
    gpu.placement = ExecutionPlacement::FullDevice;
    gpu.serial_dedicated_commit_bytes = Some(400);
    gpu.first_seconds = 20.0;
    gpu.serial_rtf = 0.9;
    let mut cpu = trial();
    cpu.device = 1;
    cpu.first_seconds = 12.1;
    cpu.serial_rtf = 1.1;
    let mut p = profile();
    p.pull.clone_from(&id);
    p.pack_sha256.clone_from(&quant.sha256);
    p.trials = vec![gpu, cpu];
    p.fingerprint = profile::fingerprint(&devices).unwrap();
    p.save(home.path()).unwrap();
    let key = saved_calibration_key(home.path(), &devices).unwrap();
    let saved = Profile::read(home.path(), &id).unwrap();
    assert!(saved.matches(&key, devices.len()));
    let mut samples = std::collections::HashMap::from([(id.clone(), saved)]);
    let route = |samples: &std::collections::HashMap<String, Profile>| {
        let rows = rank_candidates(&packs, &devices, &forecast, samples, memory, false, None);
        assert!(rows.iter().all(|r| r.estimate.fits_memory == Some(true)));
        if samples[&id].complete {
            assert_eq!(rows[0].estimate.rtf_source, "measured");
            assert_eq!(rows[0].estimate.rtf, Some(1.1));
        }
        rows[0].device
    };
    let limits = forecast.limits(quant, memory);
    assert_eq!(
        samples[&id]
            .best(1, None, None, limits, &devices)
            .unwrap()
            .device,
        1
    );
    assert_eq!(route(&samples), 1);
    // If the GPU could not be measured, a CPU result alone cannot promote it.
    let p = samples.get_mut(&id).unwrap();
    p.trials.remove(0);
    p.complete = false;
    p.trials[0].serial_rtf = 0.001;
    assert_eq!(route(&samples), 0);
}

#[test]
fn measured_routing_keeps_pack_and_reference_memory_floors() {
    let home = tempfile::tempdir().unwrap();
    let catalog = openasr_core::load_embedded_signed_catalog(home.path()).unwrap();
    let quant = catalog
        .models
        .iter()
        .find(|m| m.id == "whisper-tiny")
        .unwrap()
        .quants
        .iter()
        .find(|q| q.quant == "q8_0")
        .unwrap();
    let forecast = forecast::Forecast::load();
    let cpu = [device(ExecutionProvider::Cpu, 0, None)];
    let mut p = profile();
    let low = Some(quant.size_bytes - 1);
    let check = |p: &Profile, inventory: &[EnumeratedComputeDevice], available| {
        let estimate = forecast.estimate(quant, 0, &inventory[0], Some(&p.trials[0]), available);
        assert_eq!(estimate.fits_memory, Some(false));
        let limits = forecast.limits(quant, available);
        assert!(p.best(1, None, None, limits, inventory).is_none());
        assert!(p.best(8, None, None, limits, inventory).is_none());
    };
    check(&p, &cpu, low);
    let gpu = [device(ExecutionProvider::Cuda, 0, Some("0000:03:00.0"))];
    p.trials[0].placement = ExecutionPlacement::FullDevice;
    p.trials[0].serial_dedicated_commit_bytes = Some(400);
    for w in &mut p.trials[0].windows {
        w.dedicated_commit_bytes = Some(450);
    }
    check(&p, &gpu, Some(4 << 30));
}

#[test]
fn manual_jobs_price_the_measured_width_and_its_actual_tail() {
    let devices = [
        device(ExecutionProvider::Metal, 0, None),
        device(ExecutionProvider::Cpu, 1, None),
    ];
    let mut p = profile();
    let t = &mut p.trials[0];
    t.placement = ExecutionPlacement::FullDevice;
    t.windows[1].rtf = 0.050;
    t.windows[2].rtf = 0.055;
    let mut cpu = trial();
    cpu.device = 1;
    cpu.windows.clear();
    cpu.serial_rtf = 0.060;
    p.trials.push(cpu);
    let choose = |files, jobs, memory| {
        let c = p
            .best(files, None, jobs, limits(Some(memory)), &devices)
            .unwrap();
        (c.device, c.jobs)
    };
    assert_eq!(choose(8, None, 600), (0, 4));
    assert_eq!(choose(8, Some(8), 600), (0, 8));
    assert_eq!(choose(8, Some(8), 580), (1, 1));
    assert_eq!(choose(4, Some(8), 600), (0, 4));
    // Four remaining files have a measured rate. Three do not.
    assert_eq!(choose(12, Some(8), 600), (0, 8));
    assert_eq!(choose(11, Some(8), 600), (1, 1));
}

#[test]
fn explicit_unmeasured_width_does_not_borrow_a_smaller_batch_rate() {
    let devices = [device(ExecutionProvider::Cpu, 0, None)];
    let p = profile();
    let jobs = |cap| {
        p.best(8, None, cap, limits(Some(1000)), &devices)
            .unwrap()
            .jobs
    };
    assert_eq!(jobs(None), 8);
    assert_eq!(jobs(Some(4)), 4);
    assert_eq!(jobs(Some(5)), 1);
    assert_eq!(jobs(Some(2)), 1);
}

#[test]
fn metal_needs_a_unique_public_id_and_the_inventory_ignores_free_bytes() {
    let mut inventory = vec![device(ExecutionProvider::Metal, 0, None)];
    assert_eq!(
        probe::target(&inventory, &inventory[0]).unwrap(),
        ExecutionTarget::Device("metal:test-device".into())
    );
    let digest = openasr_core::device::execution_policy::file_device_fingerprint;
    let key = digest(&inventory);
    inventory[0].memory.as_mut().unwrap().free_bytes = 1;
    assert_eq!(key, digest(&inventory));
    inventory.push(device(ExecutionProvider::Metal, 1, None));
    assert_ne!(key, digest(&inventory));
    assert!(probe::target(&inventory, &inventory[0]).is_err());
    let mut a = device(ExecutionProvider::Cuda, 0, Some("0000:01:00.0"));
    let key = digest(std::slice::from_ref(&a));
    a.device_id = Some("0000:02:00.0".into());
    assert_ne!(key, digest(&[a]));
}

#[test]
fn partial_or_malformed_measurements_cannot_choose_a_new_device() {
    let mut p = profile();
    assert!(p.matches("key", 2));
    assert!(!p.matches("new", 2));
    assert!(!p.matches("key", 0));
    p.trials.push(trial());
    assert!(!p.matches("key", 2));
    p.trials[1].device = 1;
    p.complete = false;
    assert!(!p.matches("key", 2));
    p.complete = true;
    p.trials[1].windows[1].jobs = 3;
    assert!(!p.matches("key", 2));
    p.trials[1] = trial();
    p.trials[1].device = 1;
    p.trials[1].serial_rtf = f64::NAN;
    assert!(!p.matches("key", 2));
}

#[test]
fn saved_profiles_are_bounded_scoped_and_replaceable() {
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path();
    let mut p = profile();
    p.save(home).unwrap();
    assert!(Profile::read(home, &p.pull).unwrap().matches("key", 1));
    assert!(Profile::read(home, "other:q4_k").is_none());
    p.measured_at = 0;
    p.save(home).unwrap();
    assert!(Profile::read(home, &p.pull).is_none());
    p.measured_at = u64::MAX;
    p.save(home).unwrap();
    assert!(Profile::read(home, &p.pull).is_none());
    let f = std::fs::read_dir(home.join("calibration"))
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    std::fs::write(&f, b"truncated").unwrap();
    assert!(Profile::read(home, &p.pull).is_none());
    std::fs::write(&f, vec![b' '; 32769]).unwrap();
    assert!(Profile::read(home, &p.pull).is_none());
}

#[test]
fn each_recommended_asr_family_offers_a_bounded_file_probe() {
    let home = tempfile::tempdir().unwrap();
    let catalog = openasr_core::load_embedded_signed_catalog(home.path()).unwrap();
    let services = NativeExecutionServices::for_local_process().unwrap();
    let devices = [device(ExecutionProvider::Cpu, 0, None)];
    let mut seen = 0;
    for model in catalog.models.iter().filter(|m| m.is_recommendable_asr()) {
        let (routes, limit) = routes_for(&services, model, &devices)
            .unwrap_or_else(|| panic!("no CPU preview for {}", model.id));
        assert_eq!(routes.len(), 1);
        assert!(
            (2..=openasr_core::NativeBackendBatch::MAX_FILES).contains(&limit),
            "{}",
            model.id
        );
        seen += 1;
    }
    assert!(seen > 0);
}

#[test]
fn bundled_probes_cover_the_public_catalog_without_mismatched_languages() {
    let tmp = tempfile::tempdir().unwrap();
    let catalog = openasr_core::load_embedded_signed_catalog(tmp.path()).unwrap();
    let mut seen = 0;
    for m in catalog.models.iter().filter(|m| {
        m.public
            && !m.experimental
            && m.kind == CatalogModelKind::AsrModel
            && m.license_class == LicenseClass::Permissive
    }) {
        let (name, bytes) = probe::fixture(m).unwrap();
        let language = if name == "jfk.wav" { "en" } else { "zh" };
        assert!(m.languages.iter().any(|l| l == language), "{}", m.id);
        let path = tmp.path().join(name);
        if !path.is_file() {
            std::fs::write(&path, bytes).unwrap();
        }
        let s = openasr_core::probe_wav_duration(&path).unwrap();
        assert!((1.0..=openasr_core::NativeBackendBatch::MAX_CLIP_SECONDS).contains(&s));
        seen += 1;
    }
    assert!(seen > 0);
}

#[test]
fn reference_calibration_is_per_device_and_digest_and_never_inferred_as_live() {
    let home = tempfile::tempdir().unwrap();
    let catalog = openasr_core::load_embedded_signed_catalog(home.path()).unwrap();
    let quant = |name: &str| {
        catalog
            .models
            .iter()
            .find(|m| m.id == name)
            .unwrap()
            .quants
            .iter()
            .find(|q| q.quant == "q8_0")
            .unwrap()
    };
    let anchor = quant("whisper-tiny");
    let test = quant("qwen3-asr-0.6b");
    let inventory = [
        device(ExecutionProvider::Cuda, 0, Some("0000:08:00.0")),
        device(ExecutionProvider::Cuda, 1, Some("0000:09:00.0")),
    ];
    let mut db = forecast::Forecast::load();
    let mut p = profile();
    let initial = db
        .estimate(anchor, 0, &inventory[0], None, None)
        .rtf
        .unwrap();
    let reference = db.estimate(test, 0, &inventory[0], None, None).rtf.unwrap();
    p.pack_sha256 = anchor.sha256.clone();
    p.trials[0].placement = ExecutionPlacement::FullDevice;
    p.trials[0].serial_rtf = initial * 1.5;
    db.add_profile(&p, &inventory);
    let other = db.estimate(test, 1, &inventory[1], None, None);
    assert_eq!(other.rtf_source, "reference");
    let e = db.estimate(test, 0, &inventory[0], None, None);
    assert_eq!(e.rtf_source, "estimated");
    assert!((e.rtf.unwrap() - reference * 1.5_f64.sqrt()).abs() < 1e-10);
    assert_eq!(e.fits_memory, Some(false));
    let mut different = test.clone();
    different.sha256 = "f".repeat(64);
    assert_eq!(
        db.estimate(&different, 0, &inventory[0], None, None)
            .rtf_source,
        "unknown"
    );
    let actual = db.estimate(anchor, 0, &inventory[0], Some(&p.trials[0]), None);
    assert_eq!(actual.rtf_source, "measured");
    assert_eq!(actual.rtf, Some(p.trials[0].serial_rtf));
}

#[cfg(unix)]
#[test]
fn profile_rejects_replaced_directories_links_and_special_files() {
    use std::{
        ffi::CString,
        fs,
        os::unix::{ffi::OsStrExt, fs::symlink},
    };
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path();
    let p = profile();
    p.save(home).unwrap();
    let folder = home.join("calibration");
    let file = fs::read_dir(&folder)
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    let pinned = openasr_core::ResolvedOutputTarget::pin_entry(file.clone()).unwrap();
    let prior = dir.path().join("prior");
    fs::rename(&file, &prior).unwrap();
    symlink(&prior, &file).unwrap();
    assert!(pinned.open_regular_file().is_err());
    assert!(Profile::read(home, &p.pull).is_none());
    assert!(p.save(home).is_err());
    fs::remove_file(&file).unwrap();
    let name = CString::new(file.as_os_str().as_bytes()).unwrap();
    // SAFETY: the NUL-terminated path in the temporary directory is live.
    assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
    assert!(pinned.open_regular_file().is_err());
    assert!(Profile::read(home, &p.pull).is_none());
    fs::remove_file(&file).unwrap();
    let moved = dir.path().join("moved");
    fs::rename(&folder, &moved).unwrap();
    symlink(&moved, &folder).unwrap();
    pinned.atomic_write_text("preserved").unwrap();
    assert_eq!(fs::read_to_string(&file).unwrap(), "preserved");
    assert!(Profile::read(home, &p.pull).is_none());
    assert!(p.save(home).is_err());
}

#[test]
fn claims_of_complete_comparisons_must_match_the_current_routes() {
    let mut p = profile();
    let mut devices = vec![
        device(ExecutionProvider::Vulkan, 0, None),
        device(ExecutionProvider::Cpu, 1, None),
    ];
    let routes = [
        (0, ExecutionPlacement::FullDevice),
        (1, ExecutionPlacement::CpuOnly),
    ];
    p.trials[0].device = 1;
    assert!(!p.follows_policy(&devices, &routes, 8));
    p.complete = false;
    // A CPU estimate is usable as advice even when the GPU cannot be pinned.
    assert!(p.follows_policy(&devices, &routes, 8));
    assert!(!p.follows_policy(&devices, &routes, 4));
    let mut gpu = trial();
    gpu.placement = ExecutionPlacement::FullDevice;
    gpu.windows.clear();
    p.trials.insert(0, gpu);
    p.complete = true;
    assert!(!p.follows_policy(&devices, &routes, 8));
    devices[0] = device(ExecutionProvider::Vulkan, 0, Some("0000:01:00.0"));
    assert!(p.follows_policy(&devices, &routes, 8));
    p.trials.swap(0, 1);
    assert!(!p.follows_policy(&devices, &routes, 8));
    p.trials.swap(0, 1);
    p.trials[0].placement = ExecutionPlacement::Hybrid;
    assert!(!p.follows_policy(&devices, &routes, 8));
    devices.push(device(ExecutionProvider::Vulkan, 2, Some("0000:01:00.0")));
    assert!(probe::target(&devices, &devices[0]).is_err());
}

#[cfg(target_os = "linux")]
#[test]
fn cpu_admission_can_require_more_memory_than_peak_rss() {
    let forecast = forecast::Forecast::load();
    let cpu = device(ExecutionProvider::Cpu, 0, None);
    let fits = |host| {
        forecast::Limits {
            host,
            pack_bytes: 1,
            digest: "cc882c5a02327d1e353ab781e8f3943c42b87098fbc15240f28ecd547b9d0782",
            forecast: &forecast,
        }
        .fits(&cpu, Some(2_259_386_368), None)
    };
    assert_eq!(fits(Some(3 * (1 << 30) * 3 / 4)), Some(false));
    assert_eq!(fits(Some(4 * (1 << 30) * 3 / 4)), Some(true));
    assert_eq!(fits(None), None);
}

#[test]
fn short_audio_references_are_unique_public_pack_measurements() {
    let home = tempfile::tempdir().unwrap();
    let catalog = openasr_core::load_embedded_signed_catalog(home.path()).unwrap();
    let packs: std::collections::HashSet<_> = catalog
        .models
        .iter()
        .filter(|m| {
            m.public
                && !m.experimental
                && m.kind == CatalogModelKind::AsrModel
                && m.license_class == LicenseClass::Permissive
        })
        .flat_map(|m| m.quants.iter().map(|q| q.sha256.as_str()))
        .collect();
    let groups = [
        "macos", "windows", "linux", "linux-2", "linux-4", "metal", "hip", "vulkan", "cuda",
    ];
    let mut seen = std::collections::HashSet::new();
    for line in include_str!("short-audio.tsv")
        .lines()
        .filter(|l| !l.starts_with('#'))
    {
        let fields: Vec<_> = line.split('\t').collect();
        let [group, digest, rate, peak, dedicated, reservation @ ..] = fields.as_slice() else {
            panic!("bad reference row: {line}");
        };
        assert!(groups.contains(group));
        assert!(reservation.len() <= 1);
        if let [bytes] = reservation {
            assert!(bytes.parse::<u64>().unwrap() > 0);
        }
        assert!(
            seen.insert((*group, *digest)) && packs.contains(digest),
            "{line}"
        );
        let rtf = rate.parse::<f64>().unwrap();
        assert!(rtf.is_finite() && rtf > 0.0 && peak.parse::<u64>().unwrap() > 0);
        if matches!(*group, "hip" | "vulkan" | "cuda") {
            assert!(dedicated.parse::<u64>().unwrap() > 0);
        } else {
            assert_eq!(*dedicated, "-");
        }
    }
    for group in groups {
        assert!(seen.iter().any(|(key, _)| *key == group), "missing {group}");
    }
    for &(platform, digest) in &seen {
        if matches!(platform, "linux-2" | "linux-4") {
            for key in ["linux", "linux-2", "linux-4"] {
                assert!(seen.contains(&(key, digest)));
            }
        }
    }
}
