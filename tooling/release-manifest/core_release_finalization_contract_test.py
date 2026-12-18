from __future__ import annotations

import os
import re
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


class CoreReleaseFinalizationContractTests(unittest.TestCase):
    def test_catalog_epoch_skips_retired_signed_candidate(self) -> None:
        source = (ROOT / "scripts/prepare-windows-backend-catalog-release.sh").read_text()
        start = source.index('new_epoch="$((old_epoch + 1))"')
        end = source.index('cp "$workdir/catalog.merged.json"', start)
        command = 'set -eu; old_epoch=$1\n' + source[start:end] + 'echo "$new_epoch"'
        for old, expected in [(2026081514, 2026081516), (2026081516, 2026081517)]:
            output = subprocess.check_output(["bash", "-c", command, "_", str(old)], text=True)
            self.assertEqual(int(output), expected)

    def test_retired_parallel_release_binding_authority_is_absent(self) -> None:
        self.assertFalse(
            (ROOT / "tooling/release-manifest/release_correctness_binding.py").exists(),
            "deploy-catalog-binding.json is the sole release/deploy binding",
        )

    def test_historical_recovery_reuses_the_protected_dispatch(self) -> None:
        release = (ROOT / ".github/workflows/release-core.yml").read_text(encoding="utf-8")
        deploy = (ROOT / ".github/workflows/deploy-catalog.yml").read_text(encoding="utf-8")
        self.assertFalse((ROOT / ".github/workflows/recover-backend-catalog-0493.yml").exists())
        self.assertIn("recovery_catalog_sha256:", release)
        recovery = release.split("\n  recover-catalog:\n", 1)[1].split("\n  finalize-notes:\n", 1)[0]
        self.assertIn("needs: [resolve, authorize-publication]", recovery)
        self.assertIn("activation_transition: recover-0493", recovery)
        self.assertIn("!cancelled()", recovery)
        self.assertIn("needs.resolve.result == 'success'", recovery)
        self.assertIn("needs.authorize-publication.result == 'success'", recovery)
        self.assertNotIn("success()", recovery)
        self.assertIn('git diff --exit-code "$recovery" HEAD -- model-registry', deploy)
        self.assertIn('verify-recovery "$recovery^"', deploy)
        self.assertIn('"$CALLER_STAGE" = recover-0493', deploy)

    def test_release_caller_grants_every_permission_requested_by_reusable_jobs(self) -> None:
        release = (ROOT / ".github/workflows/release-core.yml").read_text(encoding="utf-8")
        permission_rank = {"read": 1, "write": 2}
        cases = (
            (
                "binaries",
                "\n  binaries:\n",
                "\n  sync-backend-cdn:\n",
                ROOT / ".github/workflows/release-binaries.yml",
            ),
            (
                "prepublication-family",
                "\n  prepublication-family:\n",
                "\n  deploy-catalog:\n",
                ROOT / ".github/workflows/family-regression.yml",
            ),
            (
                "deploy-catalog",
                "\n  deploy-catalog:\n",
                "\n  finalize-notes:\n",
                ROOT / ".github/workflows/deploy-catalog.yml",
            ),
        )
        for name, start, end, path in cases:
            caller = release.split(start, maxsplit=1)[1].split(end, maxsplit=1)[0]
            called = path.read_text(encoding="utf-8")
            caller_permissions = dict(
                re.findall(r"(?m)^      ([a-z-]+): (read|write)$", caller)
            )
            requested_permissions = re.findall(
                r"(?m)^(?:  |      )([a-z-]+): (read|write)$", called
            )
            for scope, requested in requested_permissions:
                granted = caller_permissions.get(scope)
                self.assertIsNotNone(
                    granted,
                    f"{name} caller does not grant requested {scope}: {requested}",
                )
                self.assertGreaterEqual(
                    permission_rank[granted],
                    permission_rank[requested],
                    f"{name} caller grants {scope}: {granted}, below {requested}",
                )

    def test_draft_release_readers_request_contents_write(self) -> None:
        release = (ROOT / ".github/workflows/release-core.yml").read_text(encoding="utf-8")
        family = (ROOT / ".github/workflows/family-regression.yml").read_text(
            encoding="utf-8"
        )
        deploy = (ROOT / ".github/workflows/deploy-catalog.yml").read_text(
            encoding="utf-8"
        )
        binaries = (ROOT / ".github/workflows/release-binaries.yml").read_text(
            encoding="utf-8"
        )
        completeness = (ROOT / "scripts/verify-release-completeness.sh").read_text(
            encoding="utf-8"
        )
        self.assertIn("scripts/verify-release-completeness.sh", release)
        self.assertIn("scripts/verify-release-completeness.sh", binaries)
        self.assertIn("verify-draft-completeness:", release)
        self.assertIn("needs: [resolve, verify-draft-completeness]", release)
        completeness_job = binaries.split("\n  verify-completeness:\n", 1)[1]
        self.assertIn("contents: write", completeness_job.split("\n    steps:", 1)[0])
        self.assertIn("contents: write", family.split("jobs:", 1)[0])
        self.assertNotIn("\npermissions:\n", deploy.split("jobs:", 1)[0])
        family_caller = release.split("\n  prepublication-family:\n", 1)[1].split(
            "\n  deploy-catalog:\n", 1
        )[0]
        deploy_caller = release.split("\n  deploy-catalog:\n", 1)[1].split(
            "\n  finalize-notes:\n", 1
        )[0]
        self.assertIn("contents: write", family_caller)
        self.assertIn("contents: write", deploy_caller)
        self.assertIn("gh_release.py download-packs", completeness)
        self.assertIn("gh release view", completeness)

    def test_release_readers_do_not_call_gh_release_download(self) -> None:
        offenders: list[str] = []
        roots = (
            ROOT / "scripts",
            ROOT / ".github" / "workflows",
            ROOT / "tooling" / "release-manifest",
        )
        skip_names = {
            "gh_release.py",
            "gh_release_test.py",
            "core_release_finalization_contract_test.py",
            # 64-hex lock token; fake-gh mutex test intercepts this argv.
            "qualification-release-lock.sh",
        }
        for root in roots:
            for path in root.rglob("*"):
                if not path.is_file() or path.name in skip_names:
                    continue
                if path.suffix not in {".sh", ".py", ".yml", ".yaml"}:
                    continue
                for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                    stripped = line.lstrip()
                    if stripped.startswith("#") or stripped.startswith("//"):
                        continue
                    if "gh release download" in line:
                        offenders.append(f"{path.relative_to(ROOT)}:{line_number}:{stripped}")
        self.assertEqual(offenders, [])

    def test_reusable_release_declares_every_referenced_input(self) -> None:
        binaries = (ROOT / ".github/workflows/release-binaries.yml").read_text(
            encoding="utf-8"
        )
        workflow_call = re.search(
            r"(?ms)^  workflow_call:\n(?P<body>.*?)(?=^  # Formal releases)",
            binaries,
        )
        self.assertIsNotNone(workflow_call)
        declared = set(
            re.findall(r"(?m)^      ([a-z][a-z0-9_]*):$", workflow_call.group("body"))
        )
        referenced = set(re.findall(r"\binputs\.([a-z][a-z0-9_]*)", binaries))

        self.assertEqual(
            referenced - declared,
            set(),
            "workflow_call must declare every inputs.* value used by the reusable workflow",
        )
        self.assertNotIn(
            "github.event.inputs.",
            binaries,
            "shared dispatch/call inputs must use the typed inputs context",
        )

    @unittest.skipIf(os.name == "nt", "the workflow runs bash on Ubuntu")
    def test_draft_sync_and_publish_are_disjoint_on_repeated_dispatch(self) -> None:
        release = (ROOT / ".github/workflows/release-core.yml").read_text(encoding="utf-8")
        self.assertIn("default: draft", release)
        self.assertIn("STAGE: ${{ inputs.stage }}", release)
        body = release.split('          case "$STAGE" in', 1)[1].split("      - id: highlights", 1)[0]
        script = """
            set -euo pipefail
            gh() { [ "$EXISTING" != missing ] || return 1; echo "$EXISTING"; }
            git() {
                case "$1" in
                    merge-base) [ "$ANCESTOR" != no ] ;;
                    diff) [ "$ANCESTOR" != matrix-drift ] && [ "$6" = tooling/release-manifest/release_binaries_matrix.json ] ;;
                    *) return 1 ;;
                esac
            }
            tag=v1.2.3
            tag_commit=abc
            GITHUB_SHA=abc
            GITHUB_REPOSITORY=owner/project
            case "$STAGE" in
        """ + body
        for stage, existing, ancestor, expected in [
            ("draft", "missing", "yes", "should_build=true"),
            ("draft", "true", "yes", ""),
            ("draft", "false", "yes", ""),
            ("sync-cdn", "true", "yes", "should_sync=true"),
            ("publish", "true", "yes", "should_finalize=true"),
            ("other", "true", "yes", ""),
            *((stage, state, ancestor, "")
              for stage in ("sync-cdn", "publish")
              for state, ancestor in [("missing", "yes"), ("false", "yes"), ("true", "no"), ("true", "matrix-drift")]),
        ]:
            with self.subTest(stage=stage, existing=existing, ancestor=ancestor), tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp) / "out"
                output.touch()
                result = subprocess.run(
                    ["bash", "-c", textwrap.dedent(script)], capture_output=True, text=True,
                    env={**os.environ, "GITHUB_OUTPUT": str(output), "STAGE": stage,
                         "EXISTING": existing, "ANCESTOR": ancestor},
                )
                self.assertEqual(result.returncode == 0, bool(expected), result.stderr)
                self.assertEqual(output.read_text().strip(), expected)

    def test_core_release_stays_draft_until_signed_backend_catalog_is_live(self) -> None:
        release = (ROOT / ".github/workflows/release-core.yml").read_text(encoding="utf-8")
        prepare = (ROOT / "scripts/prepare-windows-backend-catalog-release.sh").read_text(
            encoding="utf-8"
        )
        finalize = (ROOT / "scripts/finalize-core-release.sh").read_text(encoding="utf-8")
        sync = (ROOT / "scripts/sync-windows-backend-cdn.sh").read_text(encoding="utf-8")
        deploy = (ROOT / ".github/workflows/deploy-catalog.yml").read_text(encoding="utf-8")
        publish = (
            ROOT / "tooling/publish-model/scripts/publish_catalog.sh"
        ).read_text(encoding="utf-8")

        self.assertIn("gh release create", release)
        self.assertIn("--draft", release)
        self.assertNotRegex(release, r"(?m)^  push:")
        self.assertIn("workflow_dispatch:", release)
        self.assertIn("WANT: ${{ inputs.version }}", release)
        self.assertNotIn('want="${{ inputs.version }}"', release)
        self.assertIn("should_build", release)
        self.assertIn("should_finalize", release)
        self.assertIn('tag_commit="$(git rev-parse "${tag}^{}")"', release)
        self.assertIn('[ "$tag_commit" = "${GITHUB_SHA}" ]', release)
        self.assertIn('refs/remotes/origin/main', release)
        self.assertIn('git merge-base --is-ancestor "$tag_commit"', release)
        self.assertIn("release ${tag} is a draft", release)
        self.assertIn("uses: ./.github/workflows/family-regression.yml", release)
        self.assertIn("uses: ./.github/workflows/deploy-catalog.yml", release)
        self.assertIn("verify-draft-completeness:", release)
        self.assertIn("scripts/verify-release-completeness.sh", release)
        self.assertNotIn("correctness_sources_artifact", release)
        self.assertNotIn("correctness_matrix_artifact", release)
        self.assertIn("orchestrator_run_id: ${{ github.run_id }}", release)
        self.assertIn("activation_transition: ${{ needs.resolve.outputs.catalog_transition }}", release)
        approval, deployment = release.split("\n  authorize-publication:\n", 1)[1].split("\n  deploy-catalog:\n", 1)
        self.assertIn("needs: [resolve, prepublication-family]", approval)
        self.assertIn("environment: core-release", approval)
        self.assertIn("needs: [resolve, authorize-publication]", deployment.split("\n  finalize-notes:", 1)[0])
        self.assertIn("sync-backend-cdn:", release)
        self.assertIn("environment: core-release", release)
        self.assertIn("sync-windows-backend-cdn.sh", release)
        self.assertIn("--allow-ci", release)
        sync_job = release.split("\n  sync-backend-cdn:\n", 1)[1].split("\n  verify-draft-completeness:\n", 1)[0]
        self.assertIn("needs: [resolve, verify-draft-completeness]", sync_job)
        self.assertIn("if: needs.resolve.outputs.should_sync == 'true' && needs.resolve.outputs.backend_version == needs.resolve.outputs.version && success()", sync_job)
        self.assertIn("environment: core-release", sync_job)
        self.assertIn("publish-release:", release)
        self.assertIn("finalize-core-release.sh", release)
        self.assertIn("OPENASR_DEPLOY_CATALOG_RUN_ID: ${{ github.run_id }}", release)
        self.assertIn("needs: [resolve, finalize-notes, deploy-catalog]", release)
        self.assertIn("verify-assets", prepare)
        self.assertIn("gh_release.py download-packs", prepare)
        for script in [sync, prepare]:
            self.assertIn("release_completeness.verified_backend_payloads", script)
        self.assertLess(sync.index("qualification-release-lock.sh acquire"), sync.index("verified_backend_payloads"))
        self.assertLess(sync.index("verified_backend_payloads"), sync.index("gh_release.download_assets"))
        self.assertLess(sync.index("backend_catalog.verify_release_assets"), sync.index("b2_sync.py sync"))
        self.assertGreater(sync.rindex("qualification-release-lock.sh release"), sync.index("b2_sync.py sync"))
        self.assertIn("gh_release.download_url", prepare)
        self.assertIn("publish_catalog.sh", prepare)
        self.assertIn("verify-catalog", prepare)
        self.assertIn("verify-cdn", prepare)
        self.assertIn("backend_hardware_evidence.py", prepare)
        self.assertNotIn("backend-hardware-audit-*.json", prepare)
        self.assertNotIn("--raw-audit", prepare)
        self.assertIn("qualification is post-publication", prepare)
        self.assertNotIn("mapfile -t", prepare)
        self.assertNotIn("mapfile -t", finalize)
        self.assertIn('source.read_text(encoding="utf-8")', publish)
        self.assertIn("path.write_bytes", prepare)
        self.assertIn("target.write_bytes", publish)
        self.assertLess(
            prepare.index("preflighting local catalog signer toolchain"),
            prepare.index("downloading backend entries"),
        )
        self.assertLess(prepare.index("verify-cdn"), prepare.index("publish_catalog.sh"))
        self.assertLess(
            prepare.index("verify-cdn"),
            prepare.index('old_epoch="$(tr -d'),
        )
        self.assertIn("prepare-windows-backend-catalog-release.sh", sync)
        self.assertIn("--allow-ci", sync)
        self.assertIn("refusing to use B2 write credentials in CI without --allow-ci", sync)
        self.assertNotIn("backend-hardware-evidence-*.json", sync)
        self.assertNotIn("backend-hardware-audit-*.json", sync)
        self.assertNotIn("backend_hardware_evidence.py", sync)
        self.assertIn("hardware/token qualification is post-publication", sync)
        self.assertIn("verify-cdn", deploy)
        self.assertIn("workflow_call:", deploy)
        self.assertNotIn("push:\n", deploy)
        self.assertIn("gate-activation:", deploy)
        self.assertNotIn("actions/download-artifact@v8", deploy)
        self.assertIn("needs: [gate-activation, gate-released-binary-compat]", deploy)
        self.assertIn("Verify initial catalog state against exact release entries", deploy)
        self.assertIn("gate-backend-catalog-compatibility.sh", deploy)
        self.assertIn("verify-catalog-transition", deploy)
        self.assertIn("verify-revocation-transition", deploy)
        self.assertIn("qualification-signer-workflow", deploy)
        self.assertGreaterEqual(
            deploy.count("check_catalog_consistency.py"),
            4,
            "candidate and live catalogs must be checked under production trust roots",
        )
        self.assertIn("Verify candidate public catalog", deploy)
        self.assertIn("Record immutable deploy binding", deploy)
        self.assertIn("deploy-catalog-binding-${{ github.run_id }}", deploy)
        self.assertIn('"release_tag": os.environ["RELEASE_TAG"]', deploy)
        self.assertIn('"source_commit": os.environ["GITHUB_SHA"]', deploy)
        self.assertIn('"catalog_signature_sha256"', deploy)
        self.assertLess(deploy.index("verify-cdn"), deploy.index("Deploy to Cloudflare"))
        self.assertIn("catalog.openasr.org/v1/catalog.json", finalize)
        self.assertNotIn("backends-manifest", finalize)
        self.assertIn("verify-catalog", finalize)
        self.assertIn("verify-cdn", finalize)
        self.assertIn("backend_hardware_evidence.py", finalize)
        self.assertNotIn("backend-hardware-audit-*.json", finalize)
        self.assertNotIn("gpu-correctness-matrix.v1.json", finalize)
        self.assertNotIn("gpu-correctness-source-inventory.json", finalize)
        self.assertNotIn("gpu-correctness-source-model-catalog.json", finalize)
        self.assertNotIn("gpu-correctness-source-backend-catalog.json", finalize)
        self.assertNotIn("gpu_correctness_gate.py validate", finalize)
        self.assertIn("resolve_tag_commit", finalize)
        self.assertIn("git/tags/${object_sha}", finalize)
        self.assertIn("gh attestation verify", finalize)
        self.assertIn("--source-digest \"$backend_commit\"", finalize)
        self.assertIn("OPENASR_DEPLOY_CATALOG_RUN_ID", finalize)
        self.assertIn("gh run view", finalize)
        self.assertIn('"Deploy PublishedInert candidate catalog"', finalize)
        self.assertIn('"Deploy initial release catalog"', finalize)
        self.assertIn("GITHUB_RUN_ID", finalize)
        self.assertIn("in_progress", finalize)
        self.assertIn("retrying in 30s", finalize)
        self.assertIn('value.get("headSha") != sys.argv[2]', finalize)
        self.assertIn('deploy-catalog-binding-${deploy_run_id}', finalize)
        self.assertIn('"release_tag": tag', finalize)
        self.assertIn('"activation_transition": transition', finalize)
        self.assertIn('"source_commit": commit', finalize)
        self.assertIn('"catalog_signature_sha256": digest(signature_path)', finalize)
        self.assertIn("check_catalog_consistency.py", finalize)
        self.assertIn("live catalog bytes differ", finalize)
        self.assertIn('gh release edit "$tag" --repo "$repository" --draft=false --latest', finalize)
        self.assertIn("RELEASE-PUBLISHED-INERT", finalize)
        self.assertIn("qualification-release-lock.sh acquire", finalize)
        self.assertIn("qualification-release-lock.sh release", finalize)
        self.assertIn("qualification-index.tsv", finalize)
        self.assertIn("__openasr-verify-qualification-manifest", finalize)
        self.assertIn("release_completeness.verify_publication_subjects", finalize)
        self.assertIn("release_completeness.verified_subjects", finalize)
        self.assertIn('--bundle "$workdir/$qualification_bundle"', finalize)
        self.assertIn('--deny-self-hosted-runners', finalize)
        self.assertEqual(finalize.count("gh attestation verify"), 1)
        self.assertIn("gh attestation verify", finalize)
        self.assertIn("git/tags/${remote_tag_object}", finalize)
        self.assertIn("done < <(tr -d '\\r' < \"$checksums\")", finalize)
        self.assertNotIn('for subject in "$workdir"/*', finalize)
        self.assertIn("tr -d '\\r'", finalize)
        self.assertIn("did not succeed", finalize)
        self.assertLess(finalize.index("verify-cdn"), finalize.index("--draft=false"))
        publish = finalize.index(
            'gh release edit "$tag" --repo "$repository" --draft=false --latest'
        )
        self.assertLess(finalize.index("qualification-release-lock.sh acquire"), publish)
        self.assertGreater(finalize.rindex("qualification-release-lock.sh release"), publish)
        self.assertLess(
            finalize.index("stopped being a draft before publication"), publish
        )
        self.assertNotIn("scripts/sync-release-to-cnb.sh", finalize)
        self.assertIn("sync-release-to-cnb.yml", finalize)

    def test_finalizer_never_publishes_before_all_gpu_provider_entries(self) -> None:
        finalize = (ROOT / "scripts/finalize-core-release.sh").read_text(encoding="utf-8")
        self.assertIn("backend-pack-*.json", finalize)
        gate = "release_completeness.require_backend_packs(dest, packs)"
        self.assertIn("release_completeness.backend_pack_names(", finalize)
        self.assertLess(finalize.index("gh_release.download_qualifications"), finalize.index(gate))
        self.assertLess(finalize.index(gate), finalize.index("verify-catalog"))
        self.assertLess(finalize.index("verify-catalog"), finalize.index("--draft=false"))

    def test_release_matrix_has_one_formal_entrypoint_and_channels_wait_for_publish(self) -> None:
        release = (ROOT / ".github/workflows/release-core.yml").read_text(encoding="utf-8")
        binaries = (ROOT / ".github/workflows/release-binaries.yml").read_text(encoding="utf-8")
        channels = (ROOT / ".github/workflows/publish-core-channels.yml").read_text(
            encoding="utf-8"
        )

        self.assertNotIn("push:\n    tags:", binaries)
        self.assertIn("uses: ./.github/workflows/release-binaries.yml", release)
        self.assertIn("formal_release: true", release)
        self.assertNotIn("docker-images:", release)
        self.assertNotIn("update-homebrew-tap:", release)
        self.assertIn("types: [published]", channels)
        self.assertIn("uses: ./.github/workflows/docker-release.yml", channels)
        self.assertIn("releases/latest", channels)
        self.assertIn("distribution-gate:", channels)
        self.assertIn("backend_hardware_evidence.py", channels)
        self.assertNotIn("backend-hardware-audit-*.json", channels)
        self.assertNotIn("--raw-audit", channels)
        self.assertIn("gate-catalog-against-released-binary.sh", channels)
        self.assertIn("verify-catalog", channels)
        self.assertIn("verify-cdn", channels)
        self.assertIn("needs: [resolve, distribution-gate]", channels)
        self.assertIn("git push origin main", channels)
        self.assertNotIn("sync-release-to-cnb.sh", channels)
        gate = channels.split("\n  distribution-gate:\n", 1)[1].split(
            "\n  docker-images:\n", 1
        )[0]
        self.assertIn("github.event.repository.default_branch", gate)
        self.assertNotIn("needs.resolve.outputs.tag", gate.split("Download release trust metadata", 1)[0])
        brew = channels.split("\n  update-homebrew-tap:\n", 1)[1]
        brew_checkout = brew.split("\n      - name: Check for tap credentials\n", 1)[0]
        self.assertIn("github.event.repository.default_branch", brew_checkout)
        self.assertNotIn("needs.resolve.outputs.tag", brew_checkout)
        self.assertIn("ref: ${{ needs.resolve.outputs.tag }}", channels)

    def test_token_publication_explicitly_dispatches_channels_after_publish(self) -> None:
        release = (ROOT / ".github/workflows/release-core.yml").read_text(encoding="utf-8")
        dispatch = release.split("\n  dispatch-channels:\n", 1)[1]
        self.assertIn("needs: [resolve, publish-release]", dispatch)
        self.assertIn("if: needs.resolve.outputs.should_finalize == 'true' && success()", dispatch)
        self.assertIn("actions: write", dispatch)
        self.assertIn("contents: read", dispatch)
        self.assertNotIn("contents: write", dispatch)
        self.assertNotIn("secrets.", dispatch)
        self.assertIn("fail-fast: false", dispatch)
        self.assertIn("workflow: [publish-core-channels.yml, sync-release-to-cnb.yml]", dispatch)
        self.assertIn("RELEASE_TAG: ${{ needs.resolve.outputs.tag }}", dispatch)
        self.assertIn("DEFAULT_BRANCH: ${{ github.event.repository.default_branch }}", dispatch)
        self.assertIn("WORKFLOW: ${{ matrix.workflow }}", dispatch)
        self.assertIn(
            'gh workflow run "$WORKFLOW" --repo "$GITHUB_REPOSITORY" '
            '--ref "$DEFAULT_BRANCH" -f "tag=$RELEASE_TAG"',
            dispatch,
        )

    def test_china_asset_mirror_runs_on_github_after_publish_not_on_the_finalizer_host(self) -> None:
        cnb = (ROOT / ".github/workflows/sync-release-to-cnb.yml").read_text(
            encoding="utf-8"
        )
        main_sync = (ROOT / ".github/workflows/sync-main-to-cnb.yml").read_text(
            encoding="utf-8"
        )
        script = (ROOT / "scripts/sync-release-to-cnb.sh").read_text(encoding="utf-8")
        finalize = (ROOT / "scripts/finalize-core-release.sh").read_text(encoding="utf-8")

        self.assertIn("types: [published]", cnb)
        self.assertIn("workflow_dispatch:", cnb)
        self.assertIn("scripts/sync-release-to-cnb.sh", cnb)
        self.assertIn("OPENASR_CNB_STRICT", cnb)
        self.assertIn("timeout-minutes: 360", cnb)
        self.assertNotIn("releases/latest", cnb)
        self.assertIn("secrets.CNB_TOKEN", cnb)
        guard = (
            "github.event_name != 'release' || "
            "startsWith(github.event.release.tag_name, 'v')"
        )
        self.assertIn(guard, cnb)
        self.assertNotIn("scripts/sync-release-to-cnb.sh", finalize)
        self.assertIn("sync-release-to-cnb.yml", main_sync)
        self.assertIn("Do not download them onto a maintainer laptop", main_sync)
        self.assertIn(".github/workflows/sync-release-to-cnb.yml", script)

    def test_family_regression_reuses_published_assets_instead_of_racing_raw_tag(self) -> None:
        family = (ROOT / ".github/workflows/family-regression.yml").read_text(
            encoding="utf-8"
        )

        self.assertIn("types: [published]", family)
        self.assertNotIn('tags: ["v*"]', family)
        self.assertIn("releases/latest", family)
        self.assertIn("refusing a duplicate local build", family)
        self.assertEqual(family.count("release_asset_verifier.py"), 3)
        self.assertEqual(family.count("gh_release.py download"), 3)
        self.assertGreaterEqual(family.count("SHA256SUMS"), 3)
        self.assertNotIn("--pattern", family)
        self.assertEqual(family.count("gh attestation verify"), 3)
        self.assertEqual(family.count("--signer-workflow"), 3)
        self.assertIn("attestations: read", family)
        self.assertIn("workflow_call:", family)
        self.assertIn("pre_publication", family)
        self.assertIn("release_tag", family)
        self.assertNotIn("candidate_cli_artifact", family)
        self.assertNotIn("correctness_matrix_artifact", family)
        self.assertIn("CPU-only/post-release", family)
        qwen = (ROOT / ".github/workflows/qwen-gpu-parity.yml").read_text(encoding="utf-8")
        self.assertIn("expected_provider", qwen)
        self.assertNotIn("candidate_plugin_artifact", qwen)
        self.assertNotIn("correctness_matrix_artifact", qwen)
        self.assertNotIn("correctness_receipt_artifact", qwen)
        self.assertNotIn("gpu-correctness-receipt-", qwen)
        self.assertNotIn("gpu-correctness-trace-", qwen)
        self.assertIn("qwen-gpu-parity-diagnostic-output", qwen)
        self.assertIn("not release authority", qwen)
        self.assertIn("$candidates.Count -ne 1", qwen)
        self.assertIn("$packs.Count -ne 1", qwen)
        self.assertIn("$LASTEXITCODE -ne 0", qwen)
        self.assertNotIn("no-op", qwen)
        self.assertNotIn("exit 0", qwen)

    def test_post_publication_activation_is_explicit_attested_and_two_step(self) -> None:
        qualify = (ROOT / ".github/workflows/qualify-windows-backend.yml").read_text(
            encoding="utf-8"
        )
        activate = (ROOT / ".github/workflows/activate-backend-catalog.yml").read_text(
            encoding="utf-8"
        )
        prepare = (
            ROOT / "scripts/activate-windows-backend-catalog-release.sh"
        ).read_text(encoding="utf-8")
        gate = (ROOT / "tooling/release-manifest/gpu_correctness_gate.py").read_text(
            encoding="utf-8"
        )

        self.assertIn("GITHUB_REF", qualify)
        self.assertIn("gh release view $tag", qualify)
        self.assertIn("--json isDraft,isPrerelease,tagName,publishedAt", qualify)
        self.assertIn("$release.isDraft", qualify)
        self.assertIn("$release.isPrerelease", qualify)
        self.assertIn("$release.tagName -ne $tag", qualify)
        self.assertIn("-not $release.publishedAt", qualify)
        public_release_guard = "qualification requires already-public stable release bytes"
        self.assertIn(public_release_guard, qualify)
        self.assertIn("gh_release.py", qualify)
        self.assertLess(
            qualify.index(public_release_guard),
            qualify.index("gh_release.py"),
        )
        self.assertIn('"backend-pack-*.json"', qualify)
        self.assertIn('"catalog.backends.candidate.json"', qualify)
        self.assertIn('"SHA256SUMS"', qualify)
        self.assertIn('"openasr-$version-windows-x86_64-neutral.zip"', qualify)
        self.assertIn("catalog.openasr.org/v1/catalog.json", qualify)
        self.assertIn("actions/attest-build-provenance@v4", qualify)
        self.assertIn("subject-checksums", qualify)
        self.assertIn("generate_backend_hardware_evidence.py", qualify)
        self.assertIn("--release-preflight-only", qualify)
        self.assertLess(
            qualify.index("--release-preflight-only"),
            qualify.index("Expand-Archive"),
        )
        self.assertNotIn("$home =", qualify.lower())
        self.assertIn("list --json", qualify)
        self.assertIn("OPENASR_QUAL_PACK=$($packs[0].path)", qualify)
        self.assertIn("--model $env:OPENASR_QUAL_PULL", qualify)
        self.assertIn("__openasr-backend-plugin install $env:QUAL_BACKEND_ID", qualify)
        self.assertIn("windows-backend-qualification/run.ps1", qualify)
        self.assertNotIn("gh release upload", qualify)
        self.assertIn("authorization", activate)
        self.assertIn('activate:${BACKEND_ID}', activate)
        self.assertIn("activation_transition: activated", activate)
        self.assertIn("qualify-catalog", prepare)
        self.assertIn("activate-catalog", prepare)
        self.assertIn("verify-catalog-transition", prepare)
        self.assertLess(prepare.index("qualify-catalog"), prepare.index("activate-catalog"))
        self.assertIn("--json isDraft,isPrerelease,tagName,publishedAt", prepare)
        self.assertIn("qualification requires an already-public stable release", prepare)
        self.assertLess(
            prepare.index("qualification requires an already-public stable release"),
            prepare.index("gh run download"),
        )
        self.assertIn("gh_release.py download-packs", prepare)
        self.assertIn("qualification-signer-workflow", prepare)
        self.assertIn("must be independently qualified", gate)

        revoke_workflow = (
            ROOT / ".github/workflows/revoke-backend-catalog.yml"
        ).read_text(encoding="utf-8")
        revoke_prepare = (
            ROOT / "scripts/revoke-windows-backend-catalog-release.sh"
        ).read_text(encoding="utf-8")
        self.assertIn('revoke:${BACKEND_ID}', revoke_workflow)
        self.assertIn("activation_transition: revoked", revoke_workflow)
        self.assertIn("revoke-catalog", revoke_prepare)
        self.assertIn("verify-revocation-transition", revoke_prepare)
        self.assertIn("preserving its former qualification bindings", revoke_prepare)

    def test_family_regression_ignores_non_core_release_tags(self) -> None:
        family = (ROOT / ".github/workflows/family-regression.yml").read_text(
            encoding="utf-8"
        )
        jobs = family.split("\njobs:\n", maxsplit=1)[1]
        starts = list(re.finditer(r"(?m)^  ([a-z0-9-]+):\n", jobs))
        self.assertGreater(len(starts), 0)

        guard = (
            "github.event_name != 'release' || "
            "startsWith(github.event.release.tag_name, 'v')"
        )
        for index, match in enumerate(starts):
            end = starts[index + 1].start() if index + 1 < len(starts) else len(jobs)
            block = jobs[match.start() : end]
            self.assertIn(
                guard,
                block,
                f"family-regression job {match.group(1)!r} accepts desktop-v* releases",
            )

    def test_push_ci_cannot_be_bypassed_with_a_commit_message_prefix(self) -> None:
        ci = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")

        self.assertNotIn("github.event.head_commit.message", ci)


if __name__ == "__main__":
    unittest.main()
