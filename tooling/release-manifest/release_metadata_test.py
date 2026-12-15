"""Release transport must preserve each original signed cell."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import backend_catalog
import gh_release
import qualification_manifest as compiler
import release_completeness as completeness
import release_metadata as metadata


class QualificationIndexTests(unittest.TestCase):
    version = "0.2.2"

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.output = self.root / "download"
        self.output.mkdir()
        self.manifests = {}
        for provider, target in compiler.expected_artifact_cells(completeness.load_matrix()):
            name = compiler.manifest_asset_name(self.version, provider, target)
            raw = backend_catalog.json_bytes({
                "schema_version": compiler.SCHEMA_VERSION,
                "release_subject": "v0.2.2",
                "provider_target": {"provider": provider, "target": target},
                "nested": {"label": "原始字节"},
            })
            self.manifests[name] = raw
            self.manifests[name.replace(".json", ".signature.json")] = backend_catalog.json_bytes({
                "manifest_url": f"https://dl.openasr.org/core/v0.2.2/{name}",
                "manifest_sha256": hashlib.sha256(raw).hexdigest(),
            })
        for name, raw in self.manifests.items():
            (self.root / name).write_bytes(raw)
        self.index = metadata.write_index(self.root, self.version)
        self.signatures = metadata.write_index(self.root, self.version, signatures=True)

    def download(self, signed=True):
        def fetch(tag, names, dest, *, repository):
            self.assertEqual(tag, "v0.2.2")
            expected = [self.index.name]
            if signed:
                expected.append(self.signatures.name)
            self.assertEqual(names, expected)
            for name in names:
                (dest / name).write_bytes((self.root / name).read_bytes())

        with (patch.object(gh_release, "download_assets", side_effect=fetch),
              patch.object(gh_release, "list_asset_names", return_value=[self.index.name, self.signatures.name])):
            gh_release.download_qualifications("v0.2.2", self.output, repository="example/test", signed=signed)

    def test_download_rejects_mixed_draft_even_under_lock(self):
        names = [self.index.name, self.signatures.name, next(iter(self.manifests))]
        with (patch.object(gh_release, "list_asset_names", return_value=names),
              self.assertRaisesRegex(gh_release.DownloadError, "mixes")):
            gh_release.download_qualifications("v0.2.2", self.output, repository="example/test", signed=True)

    def test_legacy_tags_still_download_individual_records(self):
        name = "openasr-0.2.1-qualification-vulkan-generic.json"
        with (patch.object(gh_release, "list_asset_names", return_value=[name, "SHA256SUMS"]),
              patch.object(gh_release, "download_assets") as fetch):
            gh_release.download_qualifications("v0.2.1", self.output, repository="example/test", signed=True)
            fetch.assert_called_once_with("v0.2.1", [name], self.output, repository="example/test")

    def test_build_rejects_unexpected_or_noncanonical_members(self):
        other = self.root / "openasr-0.2.2-qualification-hip-unknown.json"
        other.write_text("{}")
        with self.assertRaisesRegex(ValueError, "exact"):
            metadata.write_index(self.root, self.version)
        other.unlink()
        member = self.root / next(iter(self.manifests))
        member.write_bytes(member.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "noncanonical"):
            metadata.write_index(self.root, self.version)

    def test_signed_round_trip_is_lossless(self):
        self.download()
        for name, raw in self.manifests.items():
            self.assertEqual((self.output / name).read_bytes(), raw)

    def test_build_does_not_need_the_signing_key_or_signatures(self):
        self.signatures.unlink()
        self.download(signed=False)
        self.assertFalse(list(self.output.glob("*.signature.json")))

    def test_missing_extra_or_misbound_cells_fail_closed(self):
        source = self.index.read_bytes()
        for action in ("missing", "extra", "wrong cell", "wrong version", "wrong digest"):
            with self.subTest(action=action):
                data = json.loads(source)
                cell = next(iter(data["cells"]))
                if action == "missing":
                    del data["cells"][cell]
                elif action == "extra":
                    data["cells"]["../unexpected"] = {}
                elif action == "wrong cell":
                    data["cells"][cell]["provider_target"]["target"] = "wrong"
                elif action == "wrong version":
                    data["release_subject"] = "v0.2.1"
                else:
                    data["cells"][cell]["nested"]["label"] = "changed"
                self.index.write_bytes(backend_catalog.json_bytes(data))
                with self.assertRaises(ValueError):
                    self.download()
                self.assertFalse((self.root / "unexpected").exists())

    def test_duplicate_key_and_swapped_signatures_fail_closed(self):
        sig = json.loads(self.signatures.read_bytes())
        first, second, *_ = sig["cells"]
        sig["cells"][first] = sig["cells"][second]
        self.signatures.write_bytes(backend_catalog.json_bytes(sig))
        with self.assertRaisesRegex(ValueError, "identity"):
            self.download()
        self.index.write_bytes(b'{"cells": {}, "cells": {}}')
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.download(signed=False)

    def test_locked_check_rejects_changes_before_publication(self):
        tag = f"v{self.version}"
        lock = f"openasr-{self.version}{completeness.LOCK_ASSET_SUFFIX}"
        token = self.root / "token"
        token.write_bytes(b"owned")
        entries = []
        for provider, target in compiler.expected_artifact_cells(completeness.load_matrix()):
            entry = {"vendor": provider, "targets": [] if provider == "vulkan" else [target],
                     "files": [{"filename": f"{provider}.dll"}]}
            entries.append(entry)
            path = self.root / f"backend-pack-{provider}-{target}.json"
            path.write_bytes(backend_catalog.json_bytes(entry))
        names = completeness.required_assets(self.version, completeness.load_matrix(), entries)
        names.update([self.index.name, self.signatures.name, lock])
        records = []
        for name in names:
            path = token if name == lock else self.root / name
            if not path.exists():
                path.write_bytes(b"{}")
            digest, size = backend_catalog.sha256_size(path)
            records.append({"name": name, "size": size, "digest": f"sha256:{digest}"})
        with patch.object(gh_release, "list_assets", return_value=records):
            def verify():
                completeness.check_locked_layout(tag, "example/test", self.root, token, publishing=True)

            verify()
            records.append({"name": next(iter(self.manifests))})
            with self.assertRaisesRegex(completeness.CompletenessError, "layout"):
                verify()
            records.pop()
            token.write_bytes(b"theirs")
            with self.assertRaisesRegex(completeness.CompletenessError, "changed"):
                verify()
            token.write_bytes(b"owned")
            self.signatures.write_bytes(b"replacement")
            with self.assertRaisesRegex(completeness.CompletenessError, "changed"):
                verify()
            records[:] = [r for r in records if r["name"] != self.signatures.name]
            with self.assertRaisesRegex(completeness.CompletenessError, "missing qualification"):
                verify()

    def test_completeness_rejects_mixed_layouts(self):
        matrix = completeness.load_matrix()
        entries = [{"vendor": "cuda", "targets": ["sm_86"], "files": [{"filename": "cuda.dll"}]}]
        required = completeness.required_assets(self.version, matrix, entries)
        self.assertIn(self.index.name, required)
        self.assertNotIn(self.signatures.name, required)
        self.assertFalse(any(name.startswith("openasr-0.2.2-qualification-") for name in required))
        actual = required | {self.signatures.name, next(iter(self.manifests))}
        missing, extra, lock = completeness.compare_assets(
            version=self.version, matrix=matrix, actual=actual, pack_entries=entries
        )
        self.assertEqual((missing, extra, lock), ([], [next(iter(self.manifests))], None))
