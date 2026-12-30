use super::*;

pub(super) fn normalize_and_validate_model_id(
    request: &TranscriptionRequest,
) -> Result<&str, BackendError> {
    let requested_model_id = request.model_id.trim();
    if requested_model_id == NATIVE_RUNTIME_MODEL_ID_AUTO {
        return Ok(requested_model_id);
    }
    if let Err(error) = parse_model_ref(requested_model_id) {
        return Err(BackendError::NativeFailClosed {
            reason: format!(
                "model '{}' is not a valid model id: {error}",
                request.model_id
            ),
        });
    }
    Ok(requested_model_id)
}

pub(super) fn validate_runtime_source_and_select_adapter(
    requested_model_id: &str,
    verified_pack: &VerifiedPack,
    metadata: &BTreeMap<String, String>,
) -> Result<GgmlFamilyAdapterDescriptor, BackendError> {
    let normalized_model_id =
        super::super::native_model_id::resolve_native_runtime_model_identity_from_string_metadata(
            metadata,
            verified_pack.preflight().runtime_source().path(),
            None,
        )
        .map_err(|error| BackendError::NativeFailClosed {
            reason: error.to_string(),
        })?
        .model_id;
    let selected = OpenAsrArchitectureRegistry::with_builtins()
        .select_ggml_adapter_from_gguf_metadata_v1(metadata)
        .map(|descriptor| descriptor.ggml_family_adapter_descriptor())
        .map_err(map_family_selection_error)?;
    if requested_model_id != NATIVE_RUNTIME_MODEL_ID_AUTO
        && !super::super::native_runtime_model_ref_matches_verified_pack(
            requested_model_id,
            &normalized_model_id,
            verified_pack,
            &selected,
        )
    {
        return Err(BackendError::NativeModelSelectionMismatch {
            requested: requested_model_id.to_string(),
            local: normalized_model_id,
        });
    }
    Ok(selected)
}

/// Whether a requested model ref names the same native pack as a local runtime
/// source id. This is the single tolerant matcher for the "bare id contract":
/// packs burn no quant tag into `openasr.model.id`, so a quant-pinned request
/// (`family:quant`) matches a bare runtime id (`family`) -- the
/// `(Some(_), None) => true` arm below is load-bearing. Quant tags on both
/// sides compare through `canonical_quant_tag` so catalog aliases (`q8` vs
/// `q8_0`) match. Verified-pack gates use this as their ordinary spelling
/// check before considering a narrowly content-bound published compatibility.
pub fn native_runtime_model_refs_match(requested: &str, runtime_source_id: &str) -> bool {
    let requested = requested.trim();
    let runtime_source_id = runtime_source_id.trim();
    if requested == runtime_source_id {
        return true;
    }
    let Ok(requested_ref) = parse_model_ref(requested) else {
        return false;
    };
    let Some(runtime_ref) = parse_native_runtime_source_ref(runtime_source_id) else {
        return false;
    };
    if requested_ref.family != runtime_ref.family {
        return false;
    }
    match (requested_ref.tag.as_deref(), runtime_ref.tag.as_deref()) {
        (Some(requested_quant), Some(runtime_quant)) => {
            crate::canonical_quant_tag(requested_quant) == crate::canonical_quant_tag(runtime_quant)
        }
        (Some(_), None) => true,
        _ => false,
    }
}

/// Renders a diagnostic string for a native model mismatch error: the
/// requested ref's normalized `family:canonical_quant` form (when parseable)
/// and the loaded runtime source id's normalized form, computed with the same
/// legacy-hyphen-aware parsing `native_runtime_model_refs_match` uses. Lets an
/// operator see *why* two apparently-similar ids failed to match (a genuinely
/// different family, vs. an unrecognized quant alias spelling) instead of
/// only the raw strings, which are often identical-looking after truncation
/// or already differ only in a quant suffix that a human cannot canonicalize
/// by eye.
pub fn describe_native_runtime_model_mismatch(requested: &str, runtime_source_id: &str) -> String {
    let requested_normalized = parse_model_ref(requested.trim())
        .map(|r| normalized_model_ref_display(&r))
        .unwrap_or_else(|_| requested.trim().to_string());
    let runtime_normalized = parse_native_runtime_source_ref(runtime_source_id.trim())
        .map(|r| normalized_model_ref_display(&r))
        .unwrap_or_else(|| runtime_source_id.trim().to_string());
    format!(
        "requested model normalizes to '{requested_normalized}', loaded native runtime source normalizes to '{runtime_normalized}'"
    )
}

fn normalized_model_ref_display(model_ref: &crate::registry::ModelRef) -> String {
    match &model_ref.tag {
        Some(tag) => format!("{}:{}", model_ref.family, crate::canonical_quant_tag(tag)),
        None => model_ref.family.clone(),
    }
}

/// Parses a native runtime pack's source id for matching purposes.
///
/// Prefers the standard `family:quant` colon form used everywhere else in the
/// catalog/registry contract. Falls back to splitting a legacy hyphen-joined
/// `family-quant` id when the trailing hyphen segment is a recognized quant
/// alias token (`crate::registry::is_recognized_quant_alias_token`, the same
/// table `canonical_quant_tag` uses -- no separate mapping is maintained
/// here). That hyphen form is not the catalog convention, but it is what an
/// older conversion tool (`tooling/mimo-asr/convert_mimo_asr.py`, fixed to
/// emit colon-joined ids going forward) baked into `openasr.model.id`
/// metadata for already-published packs; this keeps those packs matchable
/// without requiring every shipped asset to be reconverted and republished.
fn parse_native_runtime_source_ref(runtime_source_id: &str) -> Option<crate::registry::ModelRef> {
    let parsed = parse_model_ref(runtime_source_id).ok()?;
    if parsed.tag.is_some() {
        return Some(parsed);
    }
    if let Some((family, tag)) = parsed.family.rsplit_once('-').filter(|(family, alias)| {
        !family.is_empty() && crate::registry::is_recognized_quant_alias_token(alias)
    }) {
        return Some(crate::registry::ModelRef {
            family: family.to_string(),
            tag: Some(tag.to_string()),
        });
    }
    Some(parsed)
}

fn map_family_selection_error(error: GgmlFamilyAdapterSelectionError) -> BackendError {
    match error {
        GgmlFamilyAdapterSelectionError::InvalidMetadata(OasrV1MetadataError::MissingKey(key)) => {
            BackendError::NativeFailClosed {
                reason: format!(
                    "gguf metadata is missing required OASR v1 key '{key}' for family adapter selection"
                ),
            }
        }
        GgmlFamilyAdapterSelectionError::InvalidMetadata(OasrV1MetadataError::EmptyValue(key)) => {
            BackendError::NativeFailClosed {
                reason: format!(
                    "gguf metadata key '{key}' must be non-empty for family adapter selection"
                ),
            }
        }
        GgmlFamilyAdapterSelectionError::Ambiguous { adapter_ids } => {
            BackendError::NativeFailClosed {
                reason: format!(
                    "gguf metadata matched multiple family adapters: {}",
                    adapter_ids.join(", ")
                ),
            }
        }
        _ => BackendError::NativeFailClosed {
            reason: "gguf metadata does not match any registered family adapter".to_string(),
        },
    }
}
