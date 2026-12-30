import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import backend_reference as ref
import hosted_backend as hosted
import release_completeness as release
import select_release_matrix as matrix


def digest(data):
    return hashlib.sha256(data).hexdigest()


def host_abi(fingerprint="a" * 64):
    return {"schema_version": 3, "fingerprint": fingerprint}


def signed_packs(version, abi, activation="local-trial"):
    packs = []
    for row in release.load_matrix():
        if not isinstance(row, dict) or row.get("experimental"):
            continue
        provider = row.get("provider")
        if provider not in ("cuda", "hip", "vulkan"):
            continue
        if provider == "vulkan":
            targets = []
        elif provider == "cuda":
            targets = [f"sm_{row['cuda_gpu_target']}"]
        else:
            targets = [row["hip_gpu_target"]]
        packs.append({
            "id": f"{provider}-{version}-{targets[0] if targets else 'generic'}",
            "vendor": provider,
            "version": version,
            "targets": targets,
            "host_abi": abi,
            "activation": {"state": activation},
        })
    return packs


class HostedBackendTests(unittest.TestCase):
    def run_probe(self, version, abi, packs, policy):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "Cargo.toml").write_text(
                f'[workspace.package]\nversion = "{version}"\n', encoding="utf-8"
            )
            host = root / "host-abi.json"
            host.write_text(json.dumps(abi), encoding="utf-8")
            previous = os.getcwd()
            os.chdir(root)
            try:
                with contextlib.redirect_stdout(io.StringIO()), \
                        mock.patch.object(ref, "policy", side_effect=lambda target: policy.get(target)), \
                        mock.patch.object(ref, "_verified_catalog", return_value={"backends": packs}), \
                        mock.patch.object(ref.metadata, "_read", return_value=abi):
                    hosted.probe(host)
            finally:
                os.chdir(previous)

    def test_probe_skips_unreleased_version_without_signed_packs(self):
        self.run_probe("0.3.1", host_abi(), [], {})

    def test_probe_checks_current_version_packs_without_reuse_policy(self):
        abi = host_abi()
        packs = signed_packs("0.3.1", abi)
        self.run_probe("0.3.1", abi, packs, {})
        with self.assertRaisesRegex(ValueError, "signed pack ABI or activation mismatch"):
            self.run_probe("0.3.1", host_abi("b" * 64), packs, {})
        with self.assertRaisesRegex(ValueError, "signed pack ABI or activation mismatch"):
            self.run_probe("0.3.1", abi, signed_packs("0.3.1", abi, "published-inert"), {})

    def test_v4_probe_and_plan_bind_signed_surface_not_revision(self):
        abi = dict(host_abi(), schema_version=4, ggml_host_surface_sha256="b" * 64,
                   ggml_revision="1" * 40, ggml_headers_sha256="2" * 64,
                   compile_flags_sha256="3" * 64, openasr_ffi_sha256="4" * 64,
                   openasr_extension_sha256="5" * 64, ggml_backend_api_version=1,
                   target="x86_64-pc-windows-msvc", crt="msvc-md", toolchain="msvc-v143")
        packs = signed_packs("0.3.0", dict(abi, ggml_revision="6" * 40))
        row = {"source": "0.3.0"}
        policy = {"0.3.1": row}
        self.run_probe("0.3.1", abi, packs, policy)
        with self.assertRaisesRegex(ValueError, "signed pack ABI"):
            self.run_probe("0.3.1", dict(abi, ggml_host_surface_sha256="7" * 64), packs, policy)
        with mock.patch.object(ref, "policy", return_value=row), \
                mock.patch.object(hosted, "tag_commit", return_value="a" * 40), \
                mock.patch.object(ref, "_verified_catalog", return_value={"backends": packs}), \
                mock.patch.object(ref, "check_inputs") as check:
            self.assertEqual(hosted.plan("0.3.1"), "0.3.0")
            self.assertEqual(check.call_args.kwargs["host_surface"], "b" * 64)
            packs[-1]["host_abi"] = dict(abi, ggml_host_surface_sha256="8" * 64)
            with self.assertRaisesRegex(ValueError, "inconsistent source ABI"):
                hosted.plan("0.3.1")
            packs[-1]["host_abi"] = dict(abi, ggml_revision="invalid")
            with self.assertRaisesRegex(ValueError, "ggml_revision"):
                hosted.plan("0.3.1")

    def test_probe_checks_reuse_source_packs(self):
        abi = host_abi()
        packs = signed_packs("0.3.0", abi)
        policy = {"0.3.1": {"source": "0.3.0"}}
        self.run_probe("0.3.1", abi, packs, policy)
        with self.assertRaisesRegex(ValueError, "signed pack ABI or activation mismatch"):
            self.run_probe("0.3.1", host_abi("b" * 64), packs, policy)
        with self.assertRaisesRegex(ValueError, "incomplete source catalog"):
            self.run_probe("0.3.1", abi, packs[:1], policy)

    def test_only_windows_plugins_removed(self):
        rows = matrix.select_matrix(matrix.load_matrix(), "")
        kept = hosted.select(rows)
        self.assertEqual([r for r in rows if r["archive_ext"] != "dll"], kept)
        self.assertEqual(len(rows) - len(kept), 3)
        with self.assertRaises(ValueError):
            hosted.select(kept)
        with self.assertRaises(ValueError):
            hosted.select([r for r in rows if r["asset"] != "windows-x86_64-neutral"])

    def test_reference_layout_accepts_each_optional_subset(self):
        version = "0.2.4"
        optional = sorted(release.optional_experimental_archives(version, release.load_matrix()))
        for mask in range(1 << len(optional)):
            included = {name for i, name in enumerate(optional) if mask & (1 << i)}
            names = release.required_cli_archives(version, release.load_matrix()) | included | {ref.REFERENCE}
            subjects = {n: digest(n.encode()) for n in names}
            actual = names | {"SHA256SUMS", f"openasr-{version}-build-provenance.bundle.json"}
            sums = "".join(f"{sha}  {n}\n" for n, sha in subjects.items())
            hosted.verify_set(version, actual, subjects, sums)
            for wrong in [actual - {ref.REFERENCE}, actual | {"extra.dll"}, actual | {"catalog.backends.candidate.json"}]:
                with self.assertRaises(ValueError):
                    hosted.verify_set(version, wrong, subjects, sums)
            for changed in [sums + sums, sums[:-8]]:
                with self.assertRaises(ValueError):
                    hosted.verify_set(version, actual, subjects, changed)
            with self.assertRaises(ValueError):
                hosted.verify_set(version, actual, {}, sums)

    def test_locked_reference_checks_token_and_optional_assets(self):
        version = "0.2.4"
        lock = f"openasr-{version}{release.LOCK_ASSET_SUFFIX}"
        optional = release.optional_experimental_archives(version, release.load_matrix())
        names = hosted.expected(version, optional) | {"SHA256SUMS", f"openasr-{version}-build-provenance.bundle.json"}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(hosted, "plan", return_value="0.2.3"):
            root = Path(tmp)
            token = root / "token"
            token.write_bytes(b"locked")
            assets = []
            for name in names | {lock}:
                data = b"locked" if name == lock else name.encode()
                if name != lock:
                    (root / name).write_bytes(data)
                assets.append(dict(name=name, digest="sha256:" + digest(data), size=len(data)))

            def check(layout):
                with mock.patch.object(hosted.gh, "list_assets", return_value=layout):
                    release.check_locked_layout("v" + version, "repo", root, token, publishing=True)

            check(assets)
            for missing in optional | {lock}:
                with self.assertRaises(ValueError):
                    check([a for a in assets if a["name"] != missing])
            token.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                check(assets)

    def test_input_drift_never_falls_back_to_rebuild(self):
        commits = {"0.2.3": "a" * 40, "0.2.4": "b" * 40}
        row = dict(source="0.2.3", source_commit=commits["0.2.3"], review=None)
        with mock.patch.object(ref, "inputs", return_value="same"):
            self.assertEqual(ref.check_inputs(*commits, commits, row), ("same", "same", None))
            with self.assertRaises(ValueError):
                ref.check_inputs(*commits, commits, dict(row, source_commit="d" * 40))
        for rule in [None, row]:
            with mock.patch.object(ref, "inputs", side_effect=["original", "changed"]):
                with self.assertRaisesRegex(ValueError, "without reviewed"):
                    ref.check_inputs(*commits, commits, rule)

    def test_review_binds_device_receipts_and_pack(self):
        inputs = digest(b"inputs")
        commit = "c" * 40
        entries = {}
        review = dict(inputs_sha256=inputs, host_abi=digest(b"abi"), runs={})
        for provider in ("cuda", "hip", "vulkan"):
            files = {role: digest((provider + role).encode()) for role in ("plugin", "archive")}
            entries[provider] = dict(id=provider, vendor=provider, activation={"state": "local-trial"},
                                     host_abi={"fingerprint": review["host_abi"]},
                                     files=[dict(role=k, sha256=v) for k, v in files.items()])
            receipt = dict(inputs_sha256=inputs, source_commit=commit, target="0.2.4", backend_id=provider,
                           files=files, device="Test adapter", driver="1.2", tested_exe_sha256=digest(b"exe"),
                           transcript_sha256=digest(b"text"), log_sha256=digest(provider.encode()),
                           checks=["load", "local-check", "transcribe", "reuse-installed", "reject-tamper"])
            review["runs"][provider] = dict(receipt=receipt, sha256=digest(ref.catalog.json_bytes(receipt)))

        def verify():
            ref.validate_review(review, inputs, commit, "0.2.4", entries)

        verify()
        run = review["runs"]["hip"]
        with mock.patch.dict(run, sha256="a" * 64), self.assertRaises(ValueError):
            verify()
        for key, wrong in [("checks", []), ("target", "0.2.5"), ("files", {}), ("device", "?"),
                           ("driver", "?"), ("backend_id", "cuda"), ("source_commit", "d" * 40)]:
            with mock.patch.dict(run["receipt"], {key: wrong}):
                with mock.patch.dict(run, sha256=digest(ref.catalog.json_bytes(run["receipt"]))):
                    with self.assertRaises(ValueError):
                        verify()
        entries["hip"]["activation"]["state"] = "revoked"
        with self.assertRaises(ValueError):
            verify()
