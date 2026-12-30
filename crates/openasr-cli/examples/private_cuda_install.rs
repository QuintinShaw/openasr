//! Private installation and optional scoped hardware probe. Not shipped.
use std::{env, fs, path::Path};

use anyhow::{Result, ensure};
use openasr_core::{
    BackendHostAbi, CatalogBackendFileRole, CatalogBackendVendor, ModelCatalog,
    ResolvedCatalogBackendPull, backend_artifact_fingerprint, backend_pack_download_plan,
    backend_plugin_status, install_backend_pack_from_local_path, list_installed_backend_packs,
    parse_model_catalog, resolve_catalog_backend_pull_for_host, verify_catalog_signature_manifest,
};
use serde_json::json;

// Never accept a production catalog replay or a local-development signature.
const IDENTITY: &str = "https://candidate.openasr.invalid/v1/catalog.json";
const VERSION: &str = env!("CARGO_PKG_VERSION");

fn resolve(catalog: &ModelCatalog, host: &BackendHostAbi) -> Result<ResolvedCatalogBackendPull> {
    ensure!(catalog.catalog_url == IDENTITY, "wrong private identity");
    ensure!(
        catalog.backends.len() == 1 && catalog.execution_approvals.is_none(),
        "expected one inert candidate without approvals"
    );
    let pack = resolve_catalog_backend_pull_for_host(catalog, CatalogBackendVendor::Cuda, host)?;
    ensure!(host.has_valid_provenance(), "invalid host build provenance");
    ensure!(
        pack.host_abi.matches_build_metadata(host),
        "host metadata mismatch"
    );
    ensure!(
        pack.version == VERSION
            && pack.min_cli_version == VERSION
            && pack.targets == ["sm_86"]
            && pack.min_driver_api.as_deref() == Some("12.8.0")
            && pack.activation == Default::default(),
        "wrong version, target, driver floor or activation"
    );
    ensure!(pack.files.len() == 2, "expected plugin and runtime archive");
    for role in [
        CatalogBackendFileRole::Plugin,
        CatalogBackendFileRole::Archive,
    ] {
        ensure!(
            pack.files.iter().any(|f| f.role == role),
            "missing {role:?}"
        );
    }
    for file in &pack.files {
        ensure!(
            file.mirrors.is_empty()
                && file.url
                    == format!(
                        "https://candidate.openasr.invalid/artifacts/{}",
                        file.filename
                    ),
            "unexpected artifact origin"
        );
    }
    Ok(pack)
}

fn verify(contents: &str, signature: &str, expected: &str) -> Result<ModelCatalog> {
    let verified = verify_catalog_signature_manifest(contents, signature, IDENTITY)?;
    ensure!(
        verified.catalog_sha256 == expected,
        "reviewed catalog digest mismatch"
    );
    parse_candidate(contents)
}

fn parse_candidate(contents: &str) -> Result<ModelCatalog> {
    // Count before forward-compatibility filtering can hide an extra entry.
    let doc: serde_json::Value = serde_json::from_str(contents)?;
    ensure!(
        doc["backends"]
            .as_array()
            .is_some_and(|rows| rows.len() == 1)
            && doc["backends"][0]["activation"] == json!({"state":"published-inert"}),
        "expected one explicitly inert backend"
    );
    Ok(parse_model_catalog(contents, IDENTITY)?)
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    if let [mode, directory, abi] = args.as_slice()
        && mode == "review"
    {
        let contents = fs::read_to_string(Path::new(directory).join("catalog.json"))?;
        let host: BackendHostAbi = serde_json::from_slice(&fs::read(abi)?)?;
        let pack = resolve(&parse_candidate(&contents)?, &host)?;
        println!(
            "{}",
            json!({"event":"unsigned_review_only", "catalog_sha256":openasr_core::sha256_hex_bytes(contents.as_bytes()), "candidate":pack.backend_id, "files":pack.files, "host_abi":host})
        );
        return Ok(());
    }
    let [mode, directory, digest, payloads] = args.as_slice() else {
        anyhow::bail!(
            "usage: private_cuda_install review CATALOG_DIR HOST_ABI | (install|probe) CATALOG_DIR REVIEWED_SHA256 PAYLOAD_DIR"
        );
    };
    ensure!(mode == "install" || mode == "probe", "unknown operation");
    let root = Path::new(directory);
    let digest = digest
        .to_str()
        .ok_or_else(|| anyhow::anyhow!("invalid digest"))?;
    let contents = fs::read_to_string(root.join("catalog.json"))?;
    let signature = fs::read_to_string(root.join("catalog.signature.json"))?;
    let catalog = verify(&contents, &signature, digest)?;
    ensure!(
        cfg!(all(
            target_os = "windows",
            target_arch = "x86_64",
            target_env = "msvc"
        )) && openasr_core::ggml_runtime::backend_plugin_host_available(),
        "requires the neutral Windows x64 MSVC build"
    );
    let pack = resolve(&catalog, &BackendHostAbi::current())?;
    let scratch = tempfile::tempdir()?;
    let home = scratch.path();
    let fingerprint = backend_artifact_fingerprint(&pack);
    let installed = install_backend_pack_from_local_path(&pack, payloads, home, |_| {})?;
    let listed = list_installed_backend_packs(home)?;
    ensure!(
        installed.backend_id == pack.backend_id
            && installed.artifact_fingerprint == fingerprint
            && listed.len() == 1
            && listed[0].artifact_fingerprint == fingerprint
            && backend_pack_download_plan(home, &pack)?.required_download_bytes == 0,
        "installed content does not match candidate"
    );
    let status = backend_plugin_status(home)?;
    ensure!(
        status.activated.is_none() && status.qualification.is_none(),
        "unexpected selector"
    );
    if mode == "probe" {
        ensure!(
            env::var("OPENASR_OFFLINE").as_deref() == Ok("1"),
            "probe requires offline mode"
        );
        // Only the verified bytes go into this new home. The runtime rechecks
        // the signed catalog and the scoped selector in every child process.
        fs::write(home.join("catalog.json"), contents)?;
        fs::write(home.join("catalog.signature.json"), signature)?;
        let scope = format!("private-cuda-{digest}");
        let record = openasr_core::prepare_backend_pack_for_qualification(
            &catalog,
            &pack.backend_id,
            Some("sm_86"),
            digest,
            &scope,
            home,
            |_| {},
        )?;
        ensure!(
            record.artifact_fingerprint == fingerprint
                && record.device_target == "sm_86"
                && !record.driver_version.is_empty()
                && backend_plugin_status(home)?.activated.is_none(),
            "unexpected probe binding"
        );
        println!(
            "{}",
            json!({"event":"private_probe_verified", "home":scratch.keep(),
            "scope":scope, "record":record, "activated":false, "hardware_qualified":false})
        );
        return Ok(());
    }
    scratch.close()?;
    println!(
        "{}",
        json!({"event":"private_install_verified", "catalog_sha256":digest,
        "backend_id":pack.backend_id, "artifact_fingerprint":fingerprint, "host_abi":pack.host_abi.fingerprint,
        "activated":false,"hardware_qualified":false})
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    const PUBLIC: &str = include_str!("../../../model-registry/catalog.public.json");
    const SIGNATURE: &str = include_str!("../../../model-registry/catalog.public.signature.json");

    #[test]
    fn real_public_signature_is_not_a_candidate_signature() {
        let signed = verify_catalog_signature_manifest(
            PUBLIC,
            SIGNATURE,
            "https://catalog.openasr.org/v1/catalog.json",
        )
        .unwrap();
        assert!(verify(PUBLIC, SIGNATURE, &signed.catalog_sha256).is_err());
        assert!(verify(PUBLIC, "{}", &signed.catalog_sha256).is_err());
    }

    #[test]
    fn only_exact_inert_shared_cell_is_eligible() {
        let mut catalog: ModelCatalog = serde_json::from_str(PUBLIC).unwrap();
        let mut entry = catalog
            .backends
            .iter()
            .find(|e| {
                e.vendor == CatalogBackendVendor::Cuda
                    && e.targets == ["sm_86"]
                    && e.files.len() == 2
            })
            .unwrap()
            .clone();
        let host = BackendHostAbi::current();
        entry.host_abi = host.clone();
        entry.host_abi.ggml_revision = "d".repeat(40);
        entry.version = VERSION.into();
        entry.min_cli_version = VERSION.into();
        entry.activation = Default::default();
        entry.min_driver_api = Some("12.8.0".into());
        for file in &mut entry.files {
            file.url = format!(
                "https://candidate.openasr.invalid/artifacts/{}",
                file.filename
            );
            file.mirrors.clear();
        }
        catalog.catalog_url = IDENTITY.into();
        catalog.backends = vec![entry.clone()];
        resolve(&catalog, &host).unwrap();
        catalog.backends[0].activation.state =
            openasr_core::CatalogBackendActivationState::LocalTrial;
        assert!(resolve(&catalog, &host).is_err());
        catalog.backends[0] = entry.clone();
        catalog.backends[0]
            .host_abi
            .ggml_host_surface_sha256
            .clear();
        assert!(resolve(&catalog, &host).is_err());
        catalog.backends[0] = entry.clone();
        catalog.backends[0].host_abi.toolchain.clear();
        assert!(resolve(&catalog, &host).is_err());
        catalog.backends[0] = entry.clone();
        catalog.backends[0].targets = vec!["sm_80".into()];
        assert!(resolve(&catalog, &host).is_err());
        catalog.backends[0] = entry.clone();
        catalog.backends[0].files[0].url.clear();
        assert!(resolve(&catalog, &host).is_err());
        catalog.backends = vec![entry.clone(), entry];
        assert!(resolve(&catalog, &host).is_err());
    }
}
