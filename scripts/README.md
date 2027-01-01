# Repository scripts

Run these from the repository root unless the script's usage says otherwise. See the [release guide](../docs/RELEASING.md) for release procedures and authorization.

- [`activate-windows-backend-catalog-release.sh`](activate-windows-backend-catalog-release.sh) — Prepare a signed Windows backend activation for an already published release.
- [`build-xcframework.sh`](build-xcframework.sh) — Build the static OpenASR XCFramework for Apple SDK targets.
- [`bump-version.sh`](bump-version.sh) — Set the workspace version and create its annotated release tag.
- [`deploy-catalog-edgeone.sh`](deploy-catalog-edgeone.sh) — Deploy the signed public catalog to the EdgeOne replica.
- [`docker-cuda-entrypoint.sh`](docker-cuda-entrypoint.sh) — Fail closed when the CUDA image cannot use its GPU.
- [`finalize-core-release.sh`](finalize-core-release.sh) — Verify the live catalog and release evidence before publishing the draft.
- [`gate-backend-catalog-compatibility.sh`](gate-backend-catalog-compatibility.sh) — Check the signed candidate against both live catalog replicas.
- [`gate-catalog-against-released-binary.sh`](gate-catalog-against-released-binary.sh) — Check that an already released stable CLI accepts the catalog.
- [`generate-ffi-header.sh`](generate-ffi-header.sh) — Regenerate or check the committed C API header.
- [`gpu-weight-placement-gate.sh`](gpu-weight-placement-gate.sh) — Check GPU weight placement rules for model integration.
- [`install-git-hooks.sh`](install-git-hooks.sh) — Enable the repository-managed Git hooks for this checkout.
- [`prepare-windows-backend-catalog-release.sh`](prepare-windows-backend-catalog-release.sh) — Prepare the exact model/backend catalog update for a draft release.
- [`qualification-release-lock.sh`](qualification-release-lock.sh) — Serialize mutations to draft qualification manifests and signatures.
- [`render-install-verify.sh`](render-install-verify.sh) — Render release-specific installation and verification instructions.
- [`revoke-windows-backend-catalog-release.sh`](revoke-windows-backend-catalog-release.sh) — Prepare a signed catalog epoch revoking a Windows backend.
- [`sign-and-verify-qualification-manifests.sh`](sign-and-verify-qualification-manifests.sh) — Sign and verify a draft release's qualification manifests.
- [`sign-private-cuda-candidate.sh`](sign-private-cuda-candidate.sh) — Sign an isolated CUDA candidate regenerated from fixed inputs.
- [`splice-install-verify.py`](splice-install-verify.py) — Replace the Install & Verify section of a release body.
- [`sync-main-to-cnb.sh`](sync-main-to-cnb.sh) — Fast-forward the CNB source mirror to GitHub main.
- [`sync-release-to-cnb.sh`](sync-release-to-cnb.sh) — Mirror GitHub release assets to CNB.
- [`sync-windows-backend-cdn.sh`](sync-windows-backend-cdn.sh) — Stage signed CUDA, HIP and Vulkan release assets on the CDN.
- [`update-homebrew-formula.py`](update-homebrew-formula.py) — Update version and target digests in the Homebrew formula.
- [`verify-catalog-endpoints.sh`](verify-catalog-endpoints.sh) — Verify the public catalog and signature across HTTPS replicas.
- [`verify-release-completeness.sh`](verify-release-completeness.sh) — Check that a release contains all required assets.
