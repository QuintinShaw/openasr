use super::*;
use std::collections::BTreeMap;

pub(super) fn model_pack_command(command: ModelPackCommand) -> Result<()> {
    match command {
        ModelPackCommand::Import { command } => import_command(*command),
        ModelPackCommand::Verify => verify_model_store_command(),
        ModelPackCommand::Preflight { path, stage, json } => {
            preflight_model_pack_command(&path, stage.as_deref(), json)
        }
        ModelPackCommand::AuditQuant { target, quant } => audit_pack_quant_command(&target, quant),
        ModelPackCommand::Requant {
            source,
            output,
            quant,
        } => requant_model_pack_command(&source, &output, quant),
        ModelPackCommand::Usage => model_store_usage_command(),
        ModelPackCommand::Gc { dry_run } => model_store_gc_command(dry_run),
    }
}

/// Render a byte count the way the rest of the CLI's size output reads.
fn human_bytes(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KB", "MB", "GB", "TB"];
    let mut value = bytes as f64;
    let mut unit = 0;
    while value >= 1024.0 && unit + 1 < UNITS.len() {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{bytes} {}", UNITS[0])
    } else {
        format!("{value:.1} {}", UNITS[unit])
    }
}

fn verify_model_store_command() -> Result<()> {
    let home = openasr_home()?;
    let verification = openasr_core::verify_model_store(&home)?;
    if verification.checked.is_empty() {
        println!(
            "No models installed in {}",
            verification.models_dir.display()
        );
        return Ok(());
    }
    for check in &verification.checked {
        match &check.failure {
            None => println!("ok\t{}\t{}", check.pull, check.digest),
            Some(reason) => println!("FAIL\t{}\t{}\t{reason}", check.pull, check.digest),
        }
    }
    let failed = verification.failures().count();
    if failed > 0 {
        // Fail closed: a corrupt or missing object is a real fault, and a zero
        // exit here would let a script conclude the store is healthy.
        bail!(
            "{failed} of {} installed pack(s) failed verification",
            verification.checked.len()
        );
    }
    println!(
        "{} pack(s) verified in {}",
        verification.checked.len(),
        verification.models_dir.display()
    );
    Ok(())
}

fn model_store_usage_command() -> Result<()> {
    let home = openasr_home()?;
    let usage = openasr_core::model_store_usage(&home)?;
    println!("Storage root: {}", usage.models_dir.display());
    for entry in &usage.entries {
        println!("{}\t{}", entry.pull, human_bytes(entry.size_bytes));
    }
    println!(
        "Installed content: {} in {} object(s)",
        human_bytes(usage.objects_total_bytes),
        usage.objects_count
    );
    if usage.orphan_object_count > 0 {
        println!(
            "Unreferenced content: {} in {} object(s)",
            human_bytes(usage.orphan_object_bytes),
            usage.orphan_object_count
        );
    }
    if usage.dead_staging_count > 0 {
        println!(
            "Abandoned installer scratch: {} in {} file(s)",
            human_bytes(usage.dead_staging_bytes),
            usage.dead_staging_count
        );
    }
    if usage.legacy_copy_count > 0 {
        println!(
            "Not yet converted: {} in {} legacy install(s)",
            human_bytes(usage.legacy_copy_bytes),
            usage.legacy_copy_count
        );
    }
    println!("Reclaimable now: {}", human_bytes(usage.reclaimable_bytes));
    if let Some(reason) = &usage.collection_withheld {
        println!("Collection currently withheld: {reason}");
    }
    Ok(())
}

fn model_store_gc_command(dry_run: bool) -> Result<()> {
    let home = openasr_home()?;
    if dry_run {
        let usage = openasr_core::model_store_usage(&home)?;
        println!(
            "Would reclaim {} ({} unreferenced object(s), {} abandoned scratch file(s))",
            human_bytes(usage.reclaimable_bytes),
            usage.orphan_object_count,
            usage.dead_staging_count
        );
        if let Some(reason) = usage.collection_withheld {
            println!("Collection currently withheld: {reason}");
        }
        return Ok(());
    }
    let report = openasr_core::collect_model_store_garbage(&home)?;
    for digest in &report.removed_objects {
        println!("removed object\t{digest}");
    }
    for path in &report.removed_staging {
        println!("removed scratch\t{}", path.display());
    }
    println!("Reclaimed {}", human_bytes(report.freed_bytes));
    if report.retained_young_orphans > 0 {
        // Not a failure: the grace period is what keeps collection from racing
        // an install whose content has landed but whose ref has not.
        println!(
            "Kept {} recently written unreferenced object(s); retry later to reclaim them",
            report.retained_young_orphans
        );
    }
    if let Some(reason) = report.collection_withheld {
        println!("Content collection skipped: {reason}");
    }
    Ok(())
}

fn import_command(command: ImportCommand) -> Result<()> {
    match command {
        ImportCommand::Whisper {
            source_root,
            output_root,
            package_id,
            package_variant,
            model_language,
            source_name,
            source_revision,
            license_name,
            license_source,
            quantization,
        } => import_whisper_local_command(
            &source_root,
            &output_root,
            &package_id,
            package_variant.as_deref(),
            &model_language,
            &source_name,
            &source_revision,
            &license_name,
            &license_source,
            quantization,
        ),
        ImportCommand::Qwen {
            source_root,
            output_root,
            package_id,
            package_variant,
            source_name,
            source_revision,
            license_name,
            license_source,
            quantization,
        } => import_qwen_local_command(
            &source_root,
            &output_root,
            &package_id,
            package_variant.as_deref(),
            &source_name,
            &source_revision,
            &license_name,
            &license_source,
            quantization,
        ),
        ImportCommand::Cohere {
            source_root,
            output_root,
            package_id,
            package_variant,
            source_name,
            source_revision,
            license_name,
            license_source,
            quantization,
        } => import_cohere_local_command(
            &source_root,
            &output_root,
            &package_id,
            package_variant.as_deref(),
            &source_name,
            &source_revision,
            &license_name,
            &license_source,
            quantization,
        ),
        ImportCommand::CohereV2 {
            source_root,
            output_root,
            package_id,
            package_variant,
            source_name,
            source_revision,
            license_name,
            license_source,
            quantization,
        } => {
            ensure_ggml_package_output_suffix(&output_root)?;
            let pack = openasr_core::convert_local_cohere_v2_source_to_runtime_pack(
                &openasr_core::CohereV2LocalSourceImportRequest {
                    source_root,
                    output_root,
                    package_id,
                    package_variant,
                    source_name,
                    source_revision,
                    license_name,
                    license_source,
                    quantization: match quantization {
                        ImportCohereV2Quantization::Fp16 => {
                            openasr_core::CohereV2RuntimeQuantizationMode::Fp16
                        }
                        ImportCohereV2Quantization::Q4 => {
                            openasr_core::CohereV2RuntimeQuantizationMode::Q4_K
                        }
                        ImportCohereV2Quantization::Q8 => {
                            openasr_core::CohereV2RuntimeQuantizationMode::Q8_0
                        }
                    },
                },
            )?;
            println!(
                "Imported {} ({} tensors) to {}",
                pack.model_id,
                pack.tensor_count,
                pack.output_path.display()
            );
            Ok(())
        }
        ImportCommand::ParakeetCtc {
            source_root,
            output_root,
            package_id,
            quantization,
        } => {
            import_parakeet_ctc_local_command(&source_root, &output_root, &package_id, quantization)
        }
        ImportCommand::ParakeetTdt {
            source_root,
            output_root,
            package_id,
            quantization,
        } => {
            import_parakeet_tdt_local_command(&source_root, &output_root, &package_id, quantization)
        }
        ImportCommand::NemotronStreaming {
            source_root,
            output_root,
            package_id,
            quantization,
        } => import_nemotron_streaming_local_command(
            &source_root,
            &output_root,
            &package_id,
            quantization,
        ),
        ImportCommand::Dolphin {
            source_root,
            output_root,
            package_id,
            quantization,
            language_scheme,
        } => import_dolphin_local_command(
            &source_root,
            &output_root,
            &package_id,
            quantization,
            language_scheme,
        ),
        ImportCommand::Sensevoice {
            source_root,
            output_root,
            package_id,
            quantization,
        } => import_sensevoice_local_command(&source_root, &output_root, &package_id, quantization),
        ImportCommand::FireredAed {
            source_root,
            output_root,
            package_id,
            quantization,
        } => {
            import_firered_aed_local_command(&source_root, &output_root, &package_id, quantization)
        }
        ImportCommand::FireredLlm {
            encoder_adapter_source_root,
            qwen2_merged_safetensors_path,
            qwen2_metadata_source_root,
            output_root,
            package_id,
            quantization,
        } => import_firered_llm_local_command(
            &encoder_adapter_source_root,
            &qwen2_merged_safetensors_path,
            &qwen2_metadata_source_root,
            &output_root,
            &package_id,
            quantization,
        ),
        ImportCommand::FireredPunc {
            source_safetensors,
            vocab_txt,
            output_pack,
            package_id,
            source_name,
            source_revision,
            license_name,
            license_source,
            quantization,
        } => import_firered_punc_local_command(
            &source_safetensors,
            &vocab_txt,
            &output_pack,
            &package_id,
            &source_name,
            &source_revision,
            &license_name,
            &license_source,
            quantization,
        ),
        ImportCommand::XasrZipformer {
            source_root,
            output_root,
            package_id,
            quantization,
        } => import_xasr_zipformer_local_command(
            &source_root,
            &output_root,
            &package_id,
            quantization,
        ),
        ImportCommand::Wav2Vec2Ctc {
            source_root,
            output_root,
            package_id,
            quantization,
        } => {
            import_wav2vec2_ctc_local_command(&source_root, &output_root, &package_id, quantization)
        }
        ImportCommand::S2t {
            source_root,
            output_root,
            package_id,
            quantization,
        } => import_s2t_local_command(&source_root, &output_root, &package_id, quantization),
        ImportCommand::Canary {
            source_root,
            output_root,
            package_id,
            quantization,
        } => import_canary_local_command(&source_root, &output_root, &package_id, quantization),
        ImportCommand::Moonshine {
            source_root,
            output_root,
            package_id,
            package_variant,
            source_name,
            source_revision,
            license_name,
            license_source,
            quantization,
        } => import_moonshine_local_command(
            &source_root,
            &output_root,
            &package_id,
            package_variant.as_deref(),
            &source_name,
            &source_revision,
            &license_name,
            &license_source,
            quantization,
        ),
        ImportCommand::Pyannote {
            source_safetensors,
            output_root,
            package_id,
        } => import_pyannote_local_command(&source_safetensors, &output_root, &package_id),
        ImportCommand::QwenForcedAligner {
            source_root,
            output_root,
            package_id,
            package_variant,
            source_name,
            source_revision,
            license_name,
            license_source,
            quantization,
        } => import_qwen_forced_aligner_local_command(
            &source_root,
            &output_root,
            &package_id,
            package_variant.as_deref(),
            &source_name,
            &source_revision,
            &license_name,
            &license_source,
            quantization,
        ),
        ImportCommand::Moss {
            source_root,
            output_root,
            package_id,
            quantization,
        } => import_moss_local_command(&source_root, &output_root, &package_id, quantization),
        ImportCommand::FunasrNano {
            source_root,
            output_root,
            package_id,
            quantization,
        } => {
            import_funasr_nano_local_command(&source_root, &output_root, &package_id, quantization)
        }
    }
}

/// Run the exact install-time preflight the pull path applies to a downloaded
/// pack (`openasr_core::preflight_model_pack_for_install`). The publish
/// pipeline invokes this on every final `.oasr` before upload so a pack a
/// client would reject can never ship.
fn preflight_model_pack_command(path: &Path, stage: Option<&Path>, json: bool) -> Result<()> {
    let package_path = validate_local_ggml_package_cli_path(path)?;
    let verified_path = if let Some(destination) = stage {
        if destination.extension().and_then(|value| value.to_str()) != Some("oasr") {
            anyhow::bail!("staged model pack destination must end in .oasr");
        }
        let parent = destination.parent().ok_or_else(|| {
            anyhow::anyhow!("staged model pack destination has no parent directory")
        })?;
        std::fs::create_dir_all(parent)?;
        let mut source = std::fs::File::open(&package_path)?;
        let mut output = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(destination)?;
        if let Err(error) = std::io::copy(&mut source, &mut output).and_then(|_| output.sync_all())
        {
            drop(output);
            let _ = std::fs::remove_file(destination);
            return Err(error.into());
        }
        destination.to_path_buf()
    } else {
        package_path
    };
    let receipt = match openasr_core::preflight_model_pack_with_receipt(&verified_path) {
        Ok(receipt) => receipt,
        Err(error) => {
            if stage.is_some() {
                let _ = std::fs::remove_file(&verified_path);
            }
            return Err(anyhow::Error::new(error));
        }
    };
    if stage.is_some() {
        let mut permissions = match std::fs::metadata(&verified_path) {
            Ok(metadata) => metadata.permissions(),
            Err(error) => {
                let _ = std::fs::remove_file(&verified_path);
                return Err(error.into());
            }
        };
        permissions.set_readonly(true);
        if let Err(error) = std::fs::set_permissions(&verified_path, permissions) {
            let _ = std::fs::remove_file(&verified_path);
            return Err(error.into());
        }
    }
    if json {
        println!("{}", serde_json::to_string(&receipt)?);
    } else {
        println!(
            "Preflight passed: {} is installable by the client pull path ({}).",
            verified_path.display(),
            receipt.content_id
        );
    }
    Ok(())
}

fn import_pyannote_local_command(
    source_safetensors: &Path,
    output_root: &Path,
    package_id: &str,
) -> Result<()> {
    let request = openasr_core::PyannoteImportRequest {
        source_safetensors: source_safetensors.to_path_buf(),
        output_root: output_root.to_path_buf(),
        model_id: package_id.to_string(),
    };

    ensure_ggml_package_output_suffix(output_root)?;
    let result = openasr_core::convert_local_pyannote_source_to_runtime_pack(&request)
        .map_err(anyhow::Error::new)?;
    println!(
        "Imported pyannote-seg local source into diarization runtime pack:\n- source: {}\n- output: {}\n- tensor_count: {}",
        source_safetensors.display(),
        result.output_path.display(),
        result.tensor_count
    );
    Ok(())
}

fn ensure_ggml_package_output_suffix(output_root: &Path) -> Result<()> {
    if path_has_ggml_package_suffix(output_root) {
        return Ok(());
    }
    bail!("output path must end with .oasr (OpenASR native runtime pack).");
}

fn import_sensevoice_local_command(
    source_root: &Path,
    output_root: &Path,
    package_id: &str,
    quantization: ImportSensevoiceQuantization,
) -> Result<()> {
    let request = openasr_core::SenseVoiceImportRequest {
        source_root: source_root.to_path_buf(),
        output_root: output_root.to_path_buf(),
        model_id: package_id.to_string(),
        quantization: match quantization {
            ImportSensevoiceQuantization::Fp16 => openasr_core::SenseVoiceQuantizationMode::Fp16,
            ImportSensevoiceQuantization::Q8_0 => openasr_core::SenseVoiceQuantizationMode::Q8_0,
            ImportSensevoiceQuantization::Q4_K => openasr_core::SenseVoiceQuantizationMode::Q4_K,
        },
    };

    ensure_ggml_package_output_suffix(output_root)?;
    let result = openasr_core::convert_local_sensevoice_source_to_runtime_pack(&request)
        .map_err(anyhow::Error::new)?;
    println!(
        "Imported SenseVoice local source into runtime pack:\n- source: {}\n- output: {}\n- tensor_count: {}\n- vocab_size: {}",
        source_root.display(),
        result.output_path.display(),
        result.tensor_count,
        result.vocab_size
    );
    Ok(())
}

fn import_firered_aed_local_command(
    source_root: &Path,
    output_root: &Path,
    package_id: &str,
    quantization: ImportFireredAedQuantization,
) -> Result<()> {
    let request = openasr_core::FireRedAedImportRequest {
        source_root: source_root.to_path_buf(),
        output_root: output_root.to_path_buf(),
        model_id: package_id.to_string(),
        quantization: match quantization {
            ImportFireredAedQuantization::Fp16 => openasr_core::FireRedAedQuantizationMode::Fp16,
            ImportFireredAedQuantization::Q8_0 => openasr_core::FireRedAedQuantizationMode::Q8_0,
            ImportFireredAedQuantization::Q4_K => openasr_core::FireRedAedQuantizationMode::Q4_K,
        },
    };

    ensure_ggml_package_output_suffix(output_root)?;
    let result = openasr_core::convert_local_firered_aed_source_to_runtime_pack(&request)
        .map_err(anyhow::Error::new)?;
    println!(
        "Imported FireRedASR-AED local source into runtime pack:\n- source: {}\n- output: {}\n- tensor_count: {}\n- vocab_size: {}",
        source_root.display(),
        result.output_path.display(),
        result.tensor_count,
        result.vocab_size
    );
    Ok(())
}

fn import_funasr_nano_local_command(
    source_root: &Path,
    output_root: &Path,
    package_id: &str,
    quantization: ImportFunasrNanoQuantization,
) -> Result<()> {
    let request = openasr_core::FunasrNanoImportRequest {
        source_root: source_root.to_path_buf(),
        output_root: output_root.to_path_buf(),
        model_id: package_id.to_string(),
        quantization: match quantization {
            ImportFunasrNanoQuantization::Fp16 => openasr_core::FunasrNanoQuantizationMode::Fp16,
            ImportFunasrNanoQuantization::Q8_0 => openasr_core::FunasrNanoQuantizationMode::Q8_0,
            ImportFunasrNanoQuantization::Q4_K => openasr_core::FunasrNanoQuantizationMode::Q4_K,
        },
    };

    ensure_ggml_package_output_suffix(output_root)?;
    let result = openasr_core::convert_local_funasr_nano_source_to_runtime_pack(&request)
        .map_err(anyhow::Error::new)?;
    println!(
        "Imported Fun-ASR-Nano local source into runtime pack:\n- source: {}\n- output: {}\n- tensor_count: {}\n- vocab_size: {}",
        source_root.display(),
        result.output_path.display(),
        result.tensor_count,
        result.vocab_size
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn import_firered_llm_local_command(
    encoder_adapter_source_root: &Path,
    qwen2_merged_safetensors_path: &Path,
    qwen2_metadata_source_root: &Path,
    output_root: &Path,
    package_id: &str,
    quantization: ImportFireredLlmQuantization,
) -> Result<()> {
    let request = openasr_core::FireRedLlmImportRequest {
        encoder_adapter_source_root: encoder_adapter_source_root.to_path_buf(),
        qwen2_merged_safetensors_path: qwen2_merged_safetensors_path.to_path_buf(),
        qwen2_metadata_source_root: qwen2_metadata_source_root.to_path_buf(),
        output_root: output_root.to_path_buf(),
        model_id: package_id.to_string(),
        quantization: match quantization {
            ImportFireredLlmQuantization::Fp16 => openasr_core::FireRedLlmQuantizationMode::Fp16,
            ImportFireredLlmQuantization::Q8_0 => openasr_core::FireRedLlmQuantizationMode::Q8_0,
            ImportFireredLlmQuantization::Q4_K => openasr_core::FireRedLlmQuantizationMode::Q4_K,
        },
    };

    ensure_ggml_package_output_suffix(output_root)?;
    let result = openasr_core::convert_local_firered_llm_source_to_runtime_pack(&request)
        .map_err(anyhow::Error::new)?;
    println!(
        "Imported FireRedASR2-LLM local source into runtime pack:\n- encoder/adapter source: {}\n- qwen2 merged source: {}\n- output: {}\n- tensor_count: {}\n- vocab_size: {}",
        encoder_adapter_source_root.display(),
        qwen2_merged_safetensors_path.display(),
        result.output_path.display(),
        result.tensor_count,
        result.vocab_size
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn import_firered_punc_local_command(
    source_safetensors: &Path,
    vocab_txt: &Path,
    output_pack: &Path,
    package_id: &str,
    source_name: &str,
    source_revision: &str,
    license_name: &str,
    license_source: &str,
    quantization: ImportFireredPuncQuantization,
) -> Result<()> {
    let request = openasr_core::FireRedPuncImportRequest {
        source_safetensors: source_safetensors.to_path_buf(),
        vocab_txt: vocab_txt.to_path_buf(),
        output_pack: output_pack.to_path_buf(),
        model_id: package_id.to_string(),
        source_name: source_name.to_string(),
        source_revision: source_revision.to_string(),
        license_name: license_name.to_string(),
        license_source: license_source.to_string(),
        quantization: match quantization {
            ImportFireredPuncQuantization::Fp16 => openasr_core::FireRedPuncQuantizationMode::Fp16,
            ImportFireredPuncQuantization::Q8_0 => openasr_core::FireRedPuncQuantizationMode::Q8_0,
            ImportFireredPuncQuantization::Q4_K => openasr_core::FireRedPuncQuantizationMode::Q4_K,
        },
    };

    ensure_ggml_package_output_suffix(output_pack)?;
    let result = openasr_core::convert_local_firered_punc_source_to_runtime_pack(&request)
        .map_err(anyhow::Error::new)?;
    println!(
        "Imported FireRedPunc local source into punctuation runtime pack:\n- source: {}\n- output: {}\n- tensor_count: {}\n- token_count: {}",
        source_safetensors.display(),
        result.output_path.display(),
        result.tensor_count,
        result.token_count
    );
    Ok(())
}

fn import_dolphin_local_command(
    source_root: &Path,
    output_root: &Path,
    package_id: &str,
    quantization: ImportDolphinQuantization,
    language_scheme: ImportDolphinLanguageScheme,
) -> Result<()> {
    let request = openasr_core::DolphinImportRequest {
        safetensors_path: source_root.join("full.safetensors"),
        units_path: source_root.join("units.txt"),
        output_path: output_root.to_path_buf(),
        model_id: package_id.to_string(),
        quantization: match quantization {
            ImportDolphinQuantization::Fp16 => openasr_core::DolphinQuantizationMode::Fp16,
            ImportDolphinQuantization::Q8_0 => openasr_core::DolphinQuantizationMode::Q8_0,
            ImportDolphinQuantization::Q4_K => openasr_core::DolphinQuantizationMode::Q4_K,
        },
        language_scheme: match language_scheme {
            ImportDolphinLanguageScheme::CnDialect => {
                openasr_core::DolphinLanguageScheme::CnDialect
            }
            ImportDolphinLanguageScheme::Multilingual => {
                openasr_core::DolphinLanguageScheme::Multilingual
            }
        },
    };

    ensure_ggml_package_output_suffix(output_root)?;
    let result = openasr_core::convert_local_dolphin_wenet_source_to_runtime_pack(&request)
        .map_err(anyhow::Error::new)?;
    println!(
        "Imported Dolphin local source into runtime pack:\n- source: {}\n- output: {}\n- tensor_count: {}\n- vocab_size: {}",
        source_root.display(),
        result.output_path.display(),
        result.tensor_count,
        result.vocab_size
    );
    Ok(())
}

fn import_parakeet_tdt_local_command(
    source_root: &Path,
    output_root: &Path,
    package_id: &str,
    quantization: ImportParakeetQuantization,
) -> Result<()> {
    let request = openasr_core::ParakeetTdtImportRequest {
        source_root: source_root.to_path_buf(),
        output_root: output_root.to_path_buf(),
        model_id: package_id.to_string(),
        quantization: match quantization {
            ImportParakeetQuantization::Fp16 => openasr_core::ParakeetTdtQuantizationMode::Fp16,
            ImportParakeetQuantization::Q8_0 => openasr_core::ParakeetTdtQuantizationMode::Q8_0,
            ImportParakeetQuantization::Q4_K => openasr_core::ParakeetTdtQuantizationMode::Q4_K,
        },
    };

    ensure_ggml_package_output_suffix(output_root)?;
    let result = openasr_core::convert_local_parakeet_tdt_source_to_runtime_pack(&request)
        .map_err(anyhow::Error::new)?;
    println!(
        "Imported Parakeet-TDT local source into runtime pack:\n- source: {}\n- output: {}\n- tensor_count: {}\n- blank_token_id: {}",
        source_root.display(),
        result.output_path.display(),
        result.tensor_count,
        result.blank_token_id
    );
    Ok(())
}

fn import_nemotron_streaming_local_command(
    source_root: &Path,
    output_root: &Path,
    package_id: &str,
    quantization: ImportParakeetQuantization,
) -> Result<()> {
    let request = openasr_core::NemotronStreamingImportRequest {
        source_root: source_root.to_path_buf(),
        output_root: output_root.to_path_buf(),
        model_id: package_id.to_string(),
        quantization: match quantization {
            ImportParakeetQuantization::Fp16 => {
                openasr_core::NemotronStreamingQuantizationMode::Fp16
            }
            ImportParakeetQuantization::Q8_0 => {
                openasr_core::NemotronStreamingQuantizationMode::Q8_0
            }
            ImportParakeetQuantization::Q4_K => {
                openasr_core::NemotronStreamingQuantizationMode::Q4_K
            }
        },
    };

    ensure_ggml_package_output_suffix(output_root)?;
    let result = openasr_core::convert_local_nemotron_streaming_source_to_runtime_pack(&request)
        .map_err(anyhow::Error::new)?;
    println!(
        "Imported Nemotron Streaming local source into runtime pack:\n- source: {}\n- output: {}\n- tensor_count: {}\n- blank_token_id: {}",
        source_root.display(),
        result.output_path.display(),
        result.tensor_count,
        result.blank_token_id
    );
    Ok(())
}

fn import_parakeet_ctc_local_command(
    source_root: &Path,
    output_root: &Path,
    package_id: &str,
    quantization: ImportParakeetQuantization,
) -> Result<()> {
    let request = openasr_core::ParakeetCtcImportRequest {
        source_root: source_root.to_path_buf(),
        output_root: output_root.to_path_buf(),
        model_id: package_id.to_string(),
        quantization: match quantization {
            ImportParakeetQuantization::Fp16 => openasr_core::ParakeetCtcQuantizationMode::Fp16,
            ImportParakeetQuantization::Q8_0 => openasr_core::ParakeetCtcQuantizationMode::Q8_0,
            ImportParakeetQuantization::Q4_K => openasr_core::ParakeetCtcQuantizationMode::Q4_K,
        },
    };

    ensure_ggml_package_output_suffix(output_root)?;
    let result = openasr_core::convert_local_parakeet_ctc_source_to_runtime_pack(&request)
        .map_err(anyhow::Error::new)?;
    println!(
        "Imported Parakeet-CTC local source into runtime pack:\n- source: {}\n- output: {}\n- tensor_count: {}\n- blank_token_id: {}",
        source_root.display(),
        result.output_path.display(),
        result.tensor_count,
        result.blank_token_id
    );
    Ok(())
}

fn import_xasr_zipformer_local_command(
    source_root: &Path,
    output_root: &Path,
    package_id: &str,
    quantization: ImportXasrZipformerQuantization,
) -> Result<()> {
    let request = openasr_core::XasrZipformerImportRequest {
        source_root: source_root.to_path_buf(),
        output_root: output_root.to_path_buf(),
        model_id: package_id.to_string(),
        quantization: match quantization {
            ImportXasrZipformerQuantization::Fp16 => {
                openasr_core::XasrZipformerQuantizationMode::Fp16
            }
            ImportXasrZipformerQuantization::Q8_0 => {
                openasr_core::XasrZipformerQuantizationMode::Q8_0
            }
            ImportXasrZipformerQuantization::Q4_K => {
                openasr_core::XasrZipformerQuantizationMode::Q4_K
            }
        },
    };

    ensure_ggml_package_output_suffix(output_root)?;
    let result = openasr_core::convert_local_xasr_zipformer_source_to_runtime_pack(&request)
        .map_err(anyhow::Error::new)?;
    println!(
        "Imported X-ASR Zipformer local source into runtime pack:\n- source: {}\n- output: {}\n- tensor_count: {}\n- blank_token_id: {}",
        source_root.display(),
        result.output_path.display(),
        result.tensor_count,
        result.blank_token_id
    );
    Ok(())
}

fn import_s2t_local_command(
    source_root: &Path,
    output_root: &Path,
    package_id: &str,
    quantization: ImportS2tQuantization,
) -> Result<()> {
    let request = openasr_core::S2tImportRequest {
        source_root: source_root.to_path_buf(),
        output_root: output_root.to_path_buf(),
        model_id: package_id.to_string(),
        quantization: match quantization {
            ImportS2tQuantization::Fp16 => openasr_core::S2tQuantizationMode::Fp16,
            ImportS2tQuantization::Q8_0 => openasr_core::S2tQuantizationMode::Q8_0,
        },
    };
    ensure_ggml_package_output_suffix(output_root)?;
    let result = openasr_core::convert_local_s2t_source_to_runtime_pack(&request)
        .map_err(anyhow::Error::new)?;
    println!(
        "Imported s2t local source into runtime pack:\n- source: {}\n- output: {}\n- tensor_count: {}\n- vocab_size: {}",
        source_root.display(),
        result.output_path.display(),
        result.tensor_count,
        result.vocab_size
    );
    Ok(())
}

fn import_canary_local_command(
    source_root: &Path,
    output_root: &Path,
    package_id: &str,
    quantization: ImportCanaryQuantization,
) -> Result<()> {
    let request = openasr_core::CanaryImportRequest {
        source_root: source_root.to_path_buf(),
        output_root: output_root.to_path_buf(),
        model_id: package_id.to_string(),
        quantization: match quantization {
            ImportCanaryQuantization::Fp16 => openasr_core::CanaryQuantizationMode::Fp16,
            ImportCanaryQuantization::Q8_0 => openasr_core::CanaryQuantizationMode::Q8_0,
        },
    };
    ensure_ggml_package_output_suffix(output_root)?;
    let result = openasr_core::convert_local_canary_source_to_runtime_pack(&request)
        .map_err(anyhow::Error::new)?;
    println!(
        "Imported Canary local source into runtime pack:\n- source: {}\n- output: {}\n- tensor_count: {}\n- vocab_size: {}",
        source_root.display(),
        result.output_path.display(),
        result.tensor_count,
        result.vocab_size
    );
    Ok(())
}

fn import_wav2vec2_ctc_local_command(
    source_root: &Path,
    output_root: &Path,
    package_id: &str,
    quantization: ImportWav2Vec2Quantization,
) -> Result<()> {
    let request = openasr_core::Wav2Vec2CtcImportRequest {
        source_root: source_root.to_path_buf(),
        output_root: output_root.to_path_buf(),
        model_id: package_id.to_string(),
        quantization: match quantization {
            ImportWav2Vec2Quantization::Fp16 => openasr_core::Wav2Vec2CtcQuantizationMode::Fp16,
            ImportWav2Vec2Quantization::Q8_0 => openasr_core::Wav2Vec2CtcQuantizationMode::Q8_0,
            ImportWav2Vec2Quantization::Q4_K => openasr_core::Wav2Vec2CtcQuantizationMode::Q4_K,
        },
    };

    ensure_ggml_package_output_suffix(output_root)?;
    let result = openasr_core::convert_local_wav2vec2_ctc_source_to_runtime_pack(&request)
        .map_err(anyhow::Error::new)?;
    println!(
        "Imported wav2vec2-CTC local source into runtime pack:\n- source: {}\n- output: {}\n- tensor_count: {}\n- blank_token_id: {}",
        source_root.display(),
        result.output_path.display(),
        result.tensor_count,
        result.blank_token_id
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn import_moonshine_local_command(
    source_root: &Path,
    output_root: &Path,
    package_id: &str,
    package_variant: Option<&str>,
    source_name: &str,
    source_revision: &str,
    license_name: &str,
    license_source: &str,
    quantization: ImportMoonshineQuantization,
) -> Result<()> {
    let request = openasr_core::MoonshineLocalSourceImportRequest {
        source_root: source_root.to_path_buf(),
        output_root: output_root.to_path_buf(),
        package_id: package_id.to_string(),
        package_variant: package_variant.map(ToOwned::to_owned),
        source_name: source_name.to_string(),
        source_revision: source_revision.to_string(),
        license_name: license_name.to_string(),
        license_source: license_source.to_string(),
        quantization: match quantization {
            ImportMoonshineQuantization::Fp16 => {
                openasr_core::MoonshineRuntimeQuantizationMode::Fp16
            }
            ImportMoonshineQuantization::Q8_0 => {
                openasr_core::MoonshineRuntimeQuantizationMode::Q8_0
            }
            ImportMoonshineQuantization::Q4_K => {
                openasr_core::MoonshineRuntimeQuantizationMode::Q4_K
            }
        },
    };

    ensure_ggml_package_output_suffix(output_root)?;
    let result = openasr_core::convert_local_moonshine_source_to_runtime_pack(&request)
        .map_err(anyhow::Error::new)?;
    println!(
        "Imported Moonshine local source into runtime pack:\n- source: {}\n- output: {}\n- model.id: {}\n- tensor_count: {}",
        source_root.display(),
        result.output_path.display(),
        result.model_id,
        result.tensor_count
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn import_whisper_local_command(
    source_root: &Path,
    output_root: &Path,
    package_id: &str,
    package_variant: Option<&str>,
    model_language: &str,
    source_name: &str,
    source_revision: &str,
    license_name: &str,
    license_source: &str,
    quantization: ImportWhisperQuantization,
) -> Result<()> {
    let request = WhisperLocalSourceImportRequest {
        source_root: source_root.to_path_buf(),
        output_root: output_root.to_path_buf(),
        package_id: package_id.to_string(),
        package_variant: package_variant.map(ToOwned::to_owned),
        model_language: model_language.to_string(),
        source_name: source_name.to_string(),
        source_revision: source_revision.to_string(),
        license_name: license_name.to_string(),
        license_source: license_source.to_string(),
        quantization: match quantization {
            ImportWhisperQuantization::Fp16 => openasr_core::WhisperRuntimeQuantizationMode::Fp16,
            ImportWhisperQuantization::Q8_0 => openasr_core::WhisperRuntimeQuantizationMode::Q8_0,
            ImportWhisperQuantization::Q4_K => openasr_core::WhisperRuntimeQuantizationMode::Q4_K,
        },
    };

    ensure_ggml_package_output_suffix(output_root)?;
    let result =
        convert_local_whisper_hf_source_to_runtime_pack(&request).map_err(anyhow::Error::new)?;
    println!(
        "Imported Whisper local source into runtime pack:\n- source: {}\n- output: {}\n- model.id: {}\n- tensor_count: {}",
        source_root.display(),
        result.output_path.display(),
        result.model_id,
        result.tensor_count
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn import_qwen_local_command(
    source_root: &Path,
    output_root: &Path,
    package_id: &str,
    package_variant: Option<&str>,
    source_name: &str,
    source_revision: &str,
    license_name: &str,
    license_source: &str,
    quantization: ImportQwen3AsrQuantization,
) -> Result<()> {
    let request = Qwen3AsrLocalSourceImportRequest {
        source_root: source_root.to_path_buf(),
        output_root: output_root.to_path_buf(),
        package_id: package_id.to_string(),
        package_variant: package_variant.map(ToOwned::to_owned),
        source_name: source_name.to_string(),
        source_revision: source_revision.to_string(),
        license_name: license_name.to_string(),
        license_source: license_source.to_string(),
        quantization: match quantization {
            ImportQwen3AsrQuantization::Fp16 => openasr_core::Qwen3AsrRuntimeQuantizationMode::Fp16,
            ImportQwen3AsrQuantization::Q8_0 => openasr_core::Qwen3AsrRuntimeQuantizationMode::Q8_0,
            ImportQwen3AsrQuantization::Q3_K => openasr_core::Qwen3AsrRuntimeQuantizationMode::Q3_K,
            ImportQwen3AsrQuantization::Q4_K => openasr_core::Qwen3AsrRuntimeQuantizationMode::Q4_K,
        },
    };

    ensure_ggml_package_output_suffix(output_root)?;
    let result = convert_local_qwen_source_to_runtime_pack(&request).map_err(anyhow::Error::new)?;
    println!(
        "Imported Qwen local source into runtime pack:\n- source: {}\n- output: {}\n- model.id: {}\n- tensor_count: {}",
        source_root.display(),
        result.output_path.display(),
        result.model_id,
        result.tensor_count
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn import_qwen_forced_aligner_local_command(
    source_root: &Path,
    output_root: &Path,
    package_id: &str,
    package_variant: Option<&str>,
    source_name: &str,
    source_revision: &str,
    license_name: &str,
    license_source: &str,
    quantization: ImportQwenForcedAlignerQuantization,
) -> Result<()> {
    let package_variant = match quantization {
        ImportQwenForcedAlignerQuantization::Q4_K => {
            Some(package_variant.unwrap_or("q4_k").to_string())
        }
        _ => package_variant.map(ToOwned::to_owned),
    };
    let request = Qwen3ForcedAlignerLocalSourceImportRequest {
        source_root: source_root.to_path_buf(),
        output_root: output_root.to_path_buf(),
        package_id: package_id.to_string(),
        package_variant,
        source_name: source_name.to_string(),
        source_revision: source_revision.to_string(),
        license_name: license_name.to_string(),
        license_source: license_source.to_string(),
        quantization: match quantization {
            ImportQwenForcedAlignerQuantization::Fp16 => {
                openasr_core::Qwen3AsrRuntimeQuantizationMode::Fp16
            }
            ImportQwenForcedAlignerQuantization::Q8_0 => {
                openasr_core::Qwen3AsrRuntimeQuantizationMode::Q8_0
            }
            ImportQwenForcedAlignerQuantization::Q4_K => {
                openasr_core::Qwen3AsrRuntimeQuantizationMode::Q4_K
            }
        },
    };

    ensure_ggml_package_output_suffix(output_root)?;
    let result = convert_local_qwen_forced_aligner_source_to_runtime_pack(&request)
        .map_err(anyhow::Error::new)?;
    println!(
        "Imported Qwen3-ForcedAligner local source into runtime pack:\n- source: {}\n- output: {}\n- model.id: {}\n- tensor_count: {}",
        source_root.display(),
        result.output_path.display(),
        result.model_id,
        result.tensor_count
    );
    Ok(())
}

fn import_moss_local_command(
    source_root: &Path,
    output_root: &Path,
    package_id: &str,
    quantization: ImportMossQuantization,
) -> Result<()> {
    use openasr_core::models::pack_quant::PackQuant;

    let request = MossTdImportRequest {
        source_root: source_root.to_path_buf(),
        output_root: output_root.to_path_buf(),
        model_id: package_id.to_string(),
        quantization: match quantization {
            ImportMossQuantization::Fp16 => PackQuant::Fp16,
            ImportMossQuantization::Q8_0 => PackQuant::Q8_0,
            ImportMossQuantization::Q3_K => PackQuant::Q3_K,
            ImportMossQuantization::Q4_K => PackQuant::Q4_K,
        },
    };

    ensure_ggml_package_output_suffix(output_root)?;
    let result = convert_local_moss_transcribe_diarize_source_to_runtime_pack(&request)
        .map_err(anyhow::Error::new)?;
    println!(
        "Imported MOSS-Transcribe-Diarize local source into runtime pack:\n- source: {}\n- output: {}\n- model.id: {}\n- tensor_count: {}\n- vocab_size: {}",
        source_root.display(),
        result.output_path.display(),
        package_id,
        result.tensor_count,
        result.vocab_size
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn import_cohere_local_command(
    source_root: &Path,
    output_root: &Path,
    package_id: &str,
    package_variant: Option<&str>,
    source_name: &str,
    source_revision: &str,
    license_name: &str,
    license_source: &str,
    quantization: ImportCohereQuantization,
) -> Result<()> {
    let request = CohereLocalSourceImportRequest {
        source_root: source_root.to_path_buf(),
        output_root: output_root.to_path_buf(),
        package_id: package_id.to_string(),
        package_variant: package_variant.map(ToOwned::to_owned),
        source_name: source_name.to_string(),
        source_revision: source_revision.to_string(),
        license_name: license_name.to_string(),
        license_source: license_source.to_string(),
        quantization: match quantization {
            ImportCohereQuantization::Fp16 => openasr_core::CohereRuntimeQuantizationMode::Fp16,
            ImportCohereQuantization::Q8_0 => openasr_core::CohereRuntimeQuantizationMode::Q8_0,
            ImportCohereQuantization::Q4_K => openasr_core::CohereRuntimeQuantizationMode::Q4_K,
        },
    };

    ensure_ggml_package_output_suffix(output_root)?;
    let result =
        convert_local_cohere_source_to_runtime_pack(&request).map_err(anyhow::Error::new)?;
    println!(
        "Imported Cohere local source into runtime pack:\n- source: {}\n- output: {}\n- model.id: {}\n- tensor_count: {}",
        source_root.display(),
        result.output_path.display(),
        result.model_id,
        result.tensor_count
    );
    Ok(())
}

pub(super) fn validate_model_pack_path_command(path: &Path) -> Result<()> {
    let package_path = validate_local_ggml_package_cli_path(path)?;
    let probe = openasr_core::probe_ggml_package_path(&package_path).map_err(anyhow::Error::new)?;
    if probe.format != openasr_core::GgmlPackageFormat::GgufCompatible {
        bail!(
            "Model package '{}' uses a reserved non-GGUF container magic and is not accepted by ggml runtime.",
            package_path.display()
        );
    }
    println!(
        "Validated local ggml model package {}.",
        package_path.display()
    );
    // Quantization-strategy self-check: replay the current policy (the
    // semantic-role Q8_0 floor, plus the declared-tier ceiling when the
    // filename names a tier) against the pack's own tensor index. Header-only,
    // no inference -- a pack that fails its own audit never passes `verify`.
    let declared = pack_tier_from_pack_filename(&package_path);
    let audit = openasr_core::models::pack_quant_audit::audit_local_pack_quant_floor(
        &package_path,
        declared,
    )
    .map_err(anyhow::Error::new)?;
    print_quant_floor_report(&audit);
    fail_closed_on_quant_floor_violations(&audit, &package_path.display().to_string())?;
    println!("No downloads or inference were performed.");
    Ok(())
}

pub(super) fn audit_pack_quant_command(target: &str, quant: Option<AuditQuantTier>) -> Result<()> {
    let declared = quant.map(AuditQuantTier::to_pack_quant);
    let audit = if target.starts_with("http://") || target.starts_with("https://") {
        println!(
            "Fetching the pack's GGUF header via HTTP Range (read-only prefix, no full download)..."
        );
        openasr_core::models::pack_quant_audit::audit_remote_pack_quant_floor(target, declared)
            .map_err(anyhow::Error::new)?
    } else {
        let package_path = validate_local_ggml_package_cli_path(Path::new(target))?;
        openasr_core::models::pack_quant_audit::audit_local_pack_quant_floor(
            &package_path,
            declared,
        )
        .map_err(anyhow::Error::new)?
    };
    print_quant_floor_report(&audit);
    fail_closed_on_quant_floor_violations(&audit, target)?;
    println!("No downloads beyond the header prefix or inference were performed.");
    Ok(())
}

fn requant_model_pack_command(source: &Path, output: &Path, target: RequantTarget) -> Result<()> {
    let source = validate_local_ggml_package_cli_path(source)?;
    ensure_ggml_package_output_suffix(output)?;
    if output.exists() {
        bail!(
            "requant output '{}' already exists; choose a new destination",
            output.display()
        );
    }

    let result = openasr_core::models::pack_requant::requantize_oasr_pack(
        &source,
        output,
        target.to_pack_quant(),
    )
    .map_err(anyhow::Error::new)?;
    let verified = &result.verified_pack;
    println!(
        "Requantized ASR pack through the shared Rust/ggml seam:\n\
         - source: {}\n\
         - verified_path: {}\n\
         - content_id: {}\n\
         - converted_tensors: {}\n\
         - copied_tensors: {}",
        source.display(),
        verified.path().display(),
        verified.content_id(),
        result.converted_tensor_count,
        result.copied_tensor_count,
    );
    Ok(())
}

fn fail_closed_on_quant_floor_violations(
    audit: &openasr_core::models::pack_quant_audit::QuantFloorReport,
    target: &str,
) -> Result<()> {
    if audit.passed() {
        return Ok(());
    }
    bail!(
        "Quantization-strategy audit FAILED for '{target}': {} violation(s) -- \
         a precision-sensitive tensor below the Q8_0 floor \
         or a tensor outside the pack's declared tier. Rebuild the pack with the \
         current importer policy.",
        audit.violations.len()
    )
}

fn print_quant_floor_report(audit: &openasr_core::models::pack_quant_audit::QuantFloorReport) {
    use openasr_core::models::pack_quant_audit::ggml_type_name;
    println!(
        "Quantization-strategy audit: architecture={} build_commit={} tensors={} block_quant_tensors={} q8_floor_block_quant_tensors={}",
        audit
            .architecture
            .clone()
            .unwrap_or_else(|| "<missing>".to_string()),
        audit
            .build_commit
            .clone()
            .unwrap_or_else(|| "<not recorded>".to_string()),
        audit.tensor_count,
        audit.block_quant_tensors,
        audit.q8_floor_block_quant_tensors,
    );
    for violation in &audit.violations {
        let kind = match violation.kind {
            openasr_core::models::pack_quant_audit::QuantFloorViolationKind::BelowQ8Floor => {
                "precision-sensitive tensor below the Q8_0 floor"
            }
            openasr_core::models::pack_quant_audit::QuantFloorViolationKind::ExceedsDeclaredTier => {
                "exceeds the declared tier"
            }
        };
        println!(
            "- VIOLATION: tensor '{}' {:?} type {} ({kind})",
            violation.tensor,
            violation.dims,
            ggml_type_name(violation.ggml_type),
        );
    }
}

/// The quant tier a pack's own filename claims (`<model>-<tier>.oasr`), for
/// the audit's declared-tier ceiling. `None` when the name carries no known
/// tier suffix -- the semantic-role floor still applies unconditionally.
fn pack_tier_from_pack_filename(
    path: &Path,
) -> Option<openasr_core::models::pack_quant::PackQuant> {
    use openasr_core::models::pack_quant::PackQuant;
    let stem = path.file_stem()?.to_str()?;
    match stem.rsplit_once('-')?.1 {
        "fp16" => Some(PackQuant::Fp16),
        "q8_0" => Some(PackQuant::Q8_0),
        "q3_k" => Some(PackQuant::Q3_K),
        "q4_k" => Some(PackQuant::Q4_K),
        _ => None,
    }
}

pub(super) fn inspect_model_pack_path_command(path: &Path) -> Result<()> {
    let package_path = validate_local_ggml_package_cli_path(path)?;
    let probe = openasr_core::probe_ggml_package_path(&package_path).map_err(anyhow::Error::new)?;
    let mut rendered = render_ggml_package_inspection(&package_path, &probe);
    if probe.format == openasr_core::GgmlPackageFormat::GgufCompatible {
        rendered.push_str(&render_openasr_runtime_metadata_summary(&package_path));
        rendered.push_str(&render_native_transcription_capability_summary(
            &package_path,
        ));
        rendered.push_str(&render_native_runtime_capability_summary(&package_path));
        rendered.push_str(&render_gguf_tensor_index_summary(&package_path));
    }
    print!("{rendered}");
    Ok(())
}

fn render_ggml_package_inspection(path: &Path, probe: &openasr_core::GgmlPackageProbe) -> String {
    let format = match probe.format {
        openasr_core::GgmlPackageFormat::GgufCompatible => ".oasr (OpenASR native pack)",
        openasr_core::GgmlPackageFormat::UnsupportedOpenAsrContainerReserved => {
            "reserved-openasr-container"
        }
    };
    let extension = match probe.extension_hint {
        openasr_core::GgmlPackageExtensionHint::Oasr => ".oasr",
        openasr_core::GgmlPackageExtensionHint::Gguf => ".gguf",
        openasr_core::GgmlPackageExtensionHint::OtherOrMissing => "<other-or-missing>",
    };

    let mut output = String::new();
    output.push_str(&format!("Path: {}\n", path.display()));
    output.push_str(&format!("Format: {format}\n"));
    output.push_str(&format!("Extension hint: {extension}\n"));
    let identity = openasr_core::probe_ggml_package_model_identity(path);
    if let Some(model_id) = identity.model_id {
        let source_key = identity
            .source_key
            .unwrap_or_else(|| "unknown-metadata-key".to_string());
        output.push_str(&format!("Model identity: {model_id} ({source_key})\n"));
    } else {
        output.push_str("Model identity: <missing>\n");
        if let Some(error) = identity.metadata_read_error {
            output.push_str(&format!("Model identity warning: {error}\n"));
        }
    }
    output.push_str("Runtime contract: ggml package probe only (no manifest decode)\n");
    output.push_str("Warnings:");
    if probe.format == openasr_core::GgmlPackageFormat::GgufCompatible {
        output.push_str(" none\n");
    } else {
        output.push_str(
            "\n- reserved OASR container magic is not accepted on the ggml runtime path\n",
        );
    }
    output
}

fn render_openasr_runtime_metadata_summary(path: &Path) -> String {
    let mut output = String::new();
    output.push_str("OpenASR runtime metadata:\n");
    match openasr_core::read_gguf_metadata(path) {
        Ok(metadata) => output.push_str(&render_openasr_runtime_metadata_values(metadata.values())),
        Err(error) => output.push_str(&format!("- unavailable: {error}\n")),
    }
    output
}

fn render_openasr_runtime_metadata_values(
    values: &BTreeMap<String, openasr_core::GgufMetadataValue>,
) -> String {
    let keys = [
        openasr_core::models::oasr_metadata::OASR_METADATA_KEY_PACKAGE_VERSION,
        openasr_core::models::oasr_metadata::OASR_METADATA_KEY_MODEL_FAMILY,
        openasr_core::models::oasr_metadata::OASR_METADATA_KEY_MODEL_ARCHITECTURE,
        openasr_core::models::oasr_metadata::OASR_METADATA_KEY_AUDIO_FRONTEND,
        openasr_core::models::oasr_metadata::OASR_METADATA_KEY_DECODE_POLICY,
        openasr_core::models::oasr_metadata::OASR_METADATA_KEY_FEATURE_DIARIZATION,
        openasr_core::models::oasr_metadata::OASR_METADATA_KEY_BUILD_COMMIT,
    ];
    keys.iter()
        .map(|key| {
            let value = values
                .get(*key)
                .map(render_gguf_metadata_value)
                .unwrap_or_else(|| "<missing>".to_string());
            format!("- {key}: {value}\n")
        })
        .collect()
}

fn render_gguf_metadata_value(value: &openasr_core::GgufMetadataValue) -> String {
    match value {
        openasr_core::GgufMetadataValue::String(value) => value.clone(),
        openasr_core::GgufMetadataValue::U32(value) => value.to_string(),
        openasr_core::GgufMetadataValue::U64(value) => value.to_string(),
        openasr_core::GgufMetadataValue::Bool(value) => value.to_string(),
        openasr_core::GgufMetadataValue::F32(value) => value.to_string(),
        openasr_core::GgufMetadataValue::StringArray(values) => {
            format!("[{}]", values.join(", "))
        }
        openasr_core::GgufMetadataValue::U32Array(values) => {
            let joined = values
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            format!("[{joined}]")
        }
    }
}

fn render_native_runtime_capability_summary(path: &Path) -> String {
    render_realtime_capabilities(openasr_core::native_runtime_realtime_capabilities_for_path(
        path,
    ))
}

fn render_native_transcription_capability_summary(path: &Path) -> String {
    render_transcription_capabilities(
        openasr_core::native_runtime_transcription_capabilities_for_path(path),
    )
}

fn render_transcription_capabilities(
    capabilities: openasr_core::api::backend::TranscriptionBackendCapabilities,
) -> String {
    let mut output = String::new();
    output.push_str("Native transcription capability:\n");
    output.push_str(&format!("- backend: {}\n", capabilities.backend));
    output.push_str(&render_feature_capability(
        "segment_timestamps",
        capabilities.segment_timestamps,
    ));
    output.push_str(&render_feature_capability(
        "word_timestamps",
        capabilities.word_timestamps,
    ));
    output.push_str(&render_feature_capability(
        "diarization",
        capabilities.diarization,
    ));
    output.push_str(&render_feature_capability(
        "phrase_bias",
        capabilities.phrase_bias,
    ));
    output.push_str(&render_feature_capability(
        "inference_threads",
        capabilities.inference_threads,
    ));
    output.push_str(&render_language_capability(capabilities.language));
    output
}

fn render_language_capability(
    capability: openasr_core::api::backend::LanguageCapability,
) -> String {
    let mut line = format!(
        "- language: mode={} auto={} specify={}",
        capability.mode, capability.auto_supported, capability.specify_supported
    );
    if let Some(default) = capability.default_language {
        line.push_str(&format!(" default={default}"));
    }
    if !capability.fixed_languages.is_empty() {
        line.push_str(&format!(
            " languages={}",
            capability.fixed_languages.join(",")
        ));
    }
    if let Some(reason) = capability.reason {
        line.push_str(&format!(" ({reason})"));
    }
    line.push('\n');
    line
}

fn render_feature_capability(
    name: &str,
    capability: openasr_core::api::backend::BackendFeatureCapability,
) -> String {
    let behavior = match capability.behavior {
        openasr_core::api::backend::BackendCapabilityBehavior::Supported => "supported",
        openasr_core::api::backend::BackendCapabilityBehavior::RejectRequest => "reject_request",
        openasr_core::api::backend::BackendCapabilityBehavior::MetadataOnly => "metadata_only",
    };
    let mut output = format!(
        "- {name}: supported={}, behavior={behavior}",
        capability.supported
    );
    if let Some(reason) = capability.reason {
        output.push_str(&format!(", reason={reason}"));
    }
    output.push('\n');
    output
}

fn render_realtime_capabilities(capabilities: openasr_core::RealtimeBackendCapabilities) -> String {
    let mode = match capabilities.mode {
        openasr_core::RealtimeBackendMode::Unsupported => "unsupported",
        openasr_core::RealtimeBackendMode::FilePerUtteranceFallback => {
            "file_per_utterance_fallback"
        }
        openasr_core::RealtimeBackendMode::TrueStreaming => "true_streaming",
    };
    let mut output = String::new();
    output.push_str("Native realtime capability:\n");
    output.push_str(&format!("- mode: {mode}\n"));
    output.push_str(&format!(
        "- supports_realtime_sessions: {}\n",
        capabilities.supports_realtime_sessions
    ));
    output.push_str(&format!(
        "- supports_partial_results: {}\n",
        capabilities.supports_partial_results
    ));
    output.push_str(&format!(
        "- is_true_streaming: {}\n",
        capabilities.is_true_streaming
    ));
    output.push_str(&format!(
        "- requires_vad_utterance_boundaries: {}\n",
        capabilities.requires_vad_utterance_boundaries
    ));
    output
}

fn render_gguf_tensor_index_summary(path: &Path) -> String {
    let mut output = String::new();
    output.push_str("Tensor index:\n");
    let index = match openasr_core::read_gguf_tensor_index(path) {
        Ok(index) => index,
        Err(error) => {
            output.push_str(&format!("- unavailable: {error}\n"));
            return output;
        }
    };

    let mut per_type: BTreeMap<String, (usize, u128)> = BTreeMap::new();
    let mut total_bytes: u128 = 0;
    for tensor in index.tensors() {
        total_bytes = total_bytes.saturating_add(u128::from(tensor.size_bytes));
        let entry = per_type
            .entry(tensor.type_name.clone())
            .or_insert((0_usize, 0_u128));
        entry.0 = entry.0.saturating_add(1);
        entry.1 = entry.1.saturating_add(u128::from(tensor.size_bytes));
    }

    output.push_str(&format!("- tensors: {}\n", index.tensors().len()));
    output.push_str(&format!("- payload_bytes_total: {total_bytes}\n"));
    output.push_str("- tensor_types:\n");
    for (tensor_type, (count, bytes)) in per_type {
        output.push_str(&format!(
            "  - {tensor_type}: count={count}, bytes={bytes}\n"
        ));
    }
    output
}

pub(super) fn validate_local_ggml_package_cli_path(path: &Path) -> Result<PathBuf> {
    let rendered = path.as_os_str().to_string_lossy();
    if !path.exists() {
        if looks_like_remote_model_pack_path(&rendered) {
            bail!(
                "Model package path must be a local filesystem path; remote URLs are not supported: {rendered}"
            );
        }
        bail!("Model package path '{rendered}' does not exist.");
    }

    let metadata = fs::metadata(path)
        .with_context(|| format!("Could not inspect model package path '{rendered}'"))?;
    if !metadata.is_file() {
        bail!("Model package path '{rendered}' must be a local .oasr file.");
    }

    let canonical = fs::canonicalize(path).with_context(|| {
        format!(
            "Could not resolve local model package path '{}' for suffix validation",
            path.display()
        )
    })?;
    // Two accepted shapes: a user-named `.oasr` file, or the object file of an
    // installed content-addressed pack (`objects/sha256/<digest>/content`),
    // which by construction has no extension. Rejecting the second made every
    // `verify`/`inspect` against an installed pack fail after the store moved
    // to content addressing.
    if !path_has_ggml_package_suffix(&canonical)
        && !openasr_core::is_content_addressed_object_path(&canonical)
    {
        bail!(
            "Model package path '{rendered}' must end with .oasr, or be an installed pack object."
        );
    }

    Ok(path.to_path_buf())
}

pub(super) fn looks_like_remote_model_pack_path(value: &str) -> bool {
    let Some((scheme, _)) = value.split_once("://") else {
        return false;
    };
    !scheme.is_empty()
        && scheme.chars().all(|character| {
            character.is_ascii_alphanumeric() || matches!(character, '+' | '-' | '.')
        })
}

pub(super) fn path_has_ggml_package_suffix(path: &Path) -> bool {
    // .oasr is OpenASR's sole native runtime-pack format. The legacy .gguf
    // extension is no longer accepted (the on-disk container remains gguf-
    // structured internally, but it is presented and supported only as .oasr).
    // Delegates to core so the CLI and the library converters share one
    // definition of the user-facing pack-extension contract.
    openasr_core::has_openasr_runtime_pack_extension(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::{OsStr, OsString};

    struct EnvVarRestore {
        name: &'static str,
        previous: Option<OsString>,
    }

    impl EnvVarRestore {
        fn set(name: &'static str, value: &OsStr) -> Self {
            let previous = std::env::var_os(name);
            unsafe { std::env::set_var(name, value) };
            Self { name, previous }
        }

        fn remove(name: &'static str) -> Self {
            let previous = std::env::var_os(name);
            unsafe { std::env::remove_var(name) };
            Self { name, previous }
        }
    }

    impl Drop for EnvVarRestore {
        fn drop(&mut self) {
            match self.previous.take() {
                Some(value) => unsafe { std::env::set_var(self.name, value) },
                None => unsafe { std::env::remove_var(self.name) },
            }
        }
    }

    #[test]
    fn pack_filename_tier_recognizes_q4_k_suffix() {
        use openasr_core::models::pack_quant::PackQuant;
        assert_eq!(
            pack_tier_from_pack_filename(Path::new("forced-aligner-q4_k.oasr")),
            Some(PackQuant::Q4_K)
        );
    }

    #[test]
    fn runtime_metadata_summary_renders_streaming_feature_gate() {
        let mut values = BTreeMap::new();
        values.insert(
            openasr_core::models::oasr_metadata::OASR_METADATA_KEY_PACKAGE_VERSION.to_string(),
            openasr_core::GgufMetadataValue::String(
                openasr_core::models::oasr_metadata::OASR_PACKAGE_VERSION_V1.to_string(),
            ),
        );
        values.insert(
            openasr_core::models::oasr_metadata::OASR_METADATA_KEY_MODEL_FAMILY.to_string(),
            openasr_core::GgufMetadataValue::String(
                openasr_core::QWEN3_ASR_MODEL_FAMILY.to_string(),
            ),
        );
        let rendered = render_openasr_runtime_metadata_values(&values);

        assert!(rendered.contains("- openasr.package.version: 1"));
        assert!(rendered.contains("- openasr.model.family: qwen3-asr"));
        assert!(rendered.contains("- openasr.features.diarization: <missing>"));
    }

    #[test]
    fn realtime_capability_summary_renders_true_streaming_gate() {
        let rendered = render_realtime_capabilities(
            openasr_core::RealtimeBackendCapabilities::true_streaming_local(),
        );

        assert!(rendered.contains("- mode: true_streaming"));
        assert!(rendered.contains("- supports_realtime_sessions: true"));
        assert!(rendered.contains("- supports_partial_results: true"));
        assert!(rendered.contains("- is_true_streaming: true"));
        assert!(rendered.contains("- requires_vad_utterance_boundaries: false"));
    }

    #[test]
    fn transcription_capability_summary_renders_pack_feature_gates() {
        let mut capabilities =
            openasr_core::api::backend::TranscriptionBackendCapabilities::for_backend_kind(
                openasr_core::BackendKind::Native,
            );
        capabilities.diarization =
            openasr_core::api::backend::BackendFeatureCapability::supported();

        let rendered = render_transcription_capabilities(capabilities);

        assert!(rendered.contains("Native transcription capability:"));
        assert!(rendered.contains("- backend: native"));
        assert!(rendered.contains("- segment_timestamps: supported=true, behavior=supported"));
        assert!(rendered.contains("- word_timestamps: supported=true, behavior=supported"));
        assert!(rendered.contains("- diarization: supported=true, behavior=supported"));
        assert!(rendered.contains("- phrase_bias: supported=true, behavior=supported"));
        assert!(rendered.contains("- inference_threads: supported=true, behavior=supported"));
    }

    #[test]
    fn transcription_capability_summary_offers_voice_id_once_a_source_is_installed() {
        let temp = tempfile::tempdir().unwrap();
        let _home = EnvVarRestore::set("OPENASR_HOME", temp.path().as_os_str());
        let redimnet_pack = temp.path().join("redimnet.oasr");
        let segmenter_pack = temp.path().join("segmenter.oasr");
        std::fs::write(&redimnet_pack, b"GGUF\x00\x00\x00\x00").unwrap();
        std::fs::write(&segmenter_pack, b"GGUF\x00\x00\x00\x00").unwrap();
        let _redimnet_pack = EnvVarRestore::set("OPENASR_REDIMNET_PACK", redimnet_pack.as_os_str());
        let _segmenter_pack =
            EnvVarRestore::set("OPENASR_PYANNOTE_PACK", segmenter_pack.as_os_str());
        let runtime_path = temp.path().join("whisper-runtime.oasr");
        let spec = openasr_core::testing::TinyGgufFixtureSpec::whisper_oasr_v1_non_streaming_cpu(
            "whisper-runtime-fixture",
        );
        openasr_core::testing::write_tiny_gguf_runtime_source(&runtime_path, &spec).unwrap();

        let rendered = render_native_transcription_capability_summary(&runtime_path);

        assert!(rendered.contains("- diarization: supported=true, behavior=supported"));
    }

    #[test]
    fn transcription_capability_summary_rejects_voice_id_without_a_source() {
        let temp = tempfile::tempdir().unwrap();
        let _redimnet_pack = EnvVarRestore::remove("OPENASR_REDIMNET_PACK");
        let _home = EnvVarRestore::set("OPENASR_HOME", temp.path().as_os_str());
        let runtime_path = temp.path().join("whisper-runtime.oasr");
        let spec = openasr_core::testing::TinyGgufFixtureSpec::whisper_oasr_v1_non_streaming_cpu(
            "whisper-runtime-fixture",
        );
        openasr_core::testing::write_tiny_gguf_runtime_source(&runtime_path, &spec).unwrap();

        let rendered = render_native_transcription_capability_summary(&runtime_path);

        assert!(rendered.contains("- diarization: supported=false, behavior=reject_request"));
    }

    #[test]
    fn preflight_stage_verifies_exact_copy_and_seals_it() {
        let temp = tempfile::tempdir().unwrap();
        let source = temp.path().join("source.oasr");
        let destination = temp.path().join("stage").join("pack.oasr");
        let spec =
            openasr_core::testing::TinyGgufFixtureSpec::whisper_oasr_v1_encoder_graph_one_layer(
                "staged-whisper",
            )
            .with_whisper_minimal_tokenizer();
        openasr_core::testing::write_tiny_gguf_runtime_source(&source, &spec).unwrap();

        preflight_model_pack_command(&source, Some(&destination), true).unwrap();

        assert_eq!(
            std::fs::read(&destination).unwrap(),
            std::fs::read(&source).unwrap()
        );
        assert!(
            std::fs::metadata(&destination)
                .unwrap()
                .permissions()
                .readonly()
        );
    }

    #[test]
    fn preflight_stage_removes_the_new_destination_when_verification_fails() {
        let temp = tempfile::tempdir().unwrap();
        let source = temp.path().join("broken.oasr");
        let destination = temp.path().join("stage").join("pack.oasr");
        std::fs::write(&source, b"not a GGUF pack").unwrap();

        let error = preflight_model_pack_command(&source, Some(&destination), true).unwrap_err();

        assert!(error.to_string().contains("preflight"));
        assert!(!destination.exists());
    }
}
