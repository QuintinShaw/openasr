"""Physical release files must reproduce every attested Windows subject."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import backend_catalog as catalog
import backend_hardware_evidence as evidence
import gh_release
import qualification_manifest as compiler
import release_completeness as gate
import release_metadata as metadata


class ReleasePackTransportTests(unittest.TestCase):
    version = "0.2.3"
    host = "openasr-0.2.3-windows-x86_64-neutral.zip"
    tag = "v0.2.3"

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dest = self.root / "download"
        self.sums = self.root / "SHA256SUMS"
        self.candidate = self.root / metadata.CANDIDATE
        self.canonical = {}
        entries = [{"version": "0.2.2"}]
        matrix = gate.load_matrix()
        for vendor, target in sorted(compiler.expected_artifact_cells(matrix)):
            entry = {"vendor": vendor, "targets": [] if vendor == "vulkan" else [target],
                     "activation": {"state": "published-inert"}, "version": self.version,
                     "files": [{"filename": f"{vendor}.dll"}]}
            entries.append(entry)
            name = f"backend-pack-{vendor}-{target}.json"
            data = catalog.json_bytes(entry)
            self.canonical[name] = data
            (self.root / name).write_bytes(data)
            manifest = compiler.manifest_asset_name(self.version, vendor, target)
            (self.root / manifest).write_bytes(catalog.json_bytes({
                "schema_version": compiler.SCHEMA_VERSION, "release_subject": self.tag,
                "provider_target": {"provider": vendor, "target": target},
            }))
        self.assertEqual(set(self.canonical), set(gate.backend_pack_names(matrix)))
        self.candidate.write_bytes(catalog.json_bytes({"backends": entries}))
        (self.root / self.host).write_bytes(b"host")
        self.subjects = {n: catalog.sha256_size(self.root / n)[0]
                         for n in [*self.canonical, self.host, metadata.CANDIDATE]}
        self.sums.write_bytes("".join(f"{d}  {n}\n" for n, d in self.subjects.items()).encode())

    def test_transport_preserves_all_digests_without_phantom_downloads(self):
        metadata.stage(self.root, self.version)
        self.assertNotIn("backend-pack-", self.sums.read_text())
        self.assertEqual(evidence._read_checksums(self.sums), self.subjects)
        required = gate.required_assets(self.version, gate.load_matrix(), gate.load_pack_entries(self.root))
        self.assertFalse(set(self.canonical) & required)
        self.assertIn(metadata.CANDIDATE, required)
        self.assertIn(metadata.index_name(self.version), required)
        self.assertEqual(len(self.sums.read_text().splitlines()), 2)

    def download(self, names, extra=None):
        received = []

        def fetch(url, dest, *, headers):
            received.append(dest.name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes((self.root / dest.name).read_bytes())

        rows = [{"name": metadata.CANDIDATE, "apiUrl": "https://api.github.com/repos/test/asset"}]
        if extra:
            rows.append({"name": extra, "apiUrl": "https://api.github.com/repos/test/other"})
        with (patch.object(gh_release, "list_assets", return_value=rows),
              patch.object(gh_release, "_auth_token", return_value="test"),
              patch.object(gh_release, "curl_download", side_effect=fetch)):
            gh_release.download_assets(self.tag, names, self.dest)
        return received

    def test_single_fetch_recovers_all_cells_and_supports_repeated_audit(self):
        for _ in range(2):
            self.assertEqual(self.download([*self.canonical, metadata.CANDIDATE]), [metadata.CANDIDATE])
            for name, data in self.canonical.items():
                self.assertEqual((self.dest / name).read_bytes(), data)
        first = next(iter(self.canonical))
        (self.dest / first).write_bytes(b"foreign")
        with self.assertRaisesRegex(gh_release.DownloadError, "conflicting"):
            self.download([first])

    def test_mixed_physical_packs_and_unknown_cells_are_rejected(self):
        first = next(iter(self.canonical))
        with self.assertRaisesRegex(gh_release.DownloadError, "mixed"):
            self.download([first], extra=first)
        with self.assertRaisesRegex(gh_release.DownloadError, "outside"):
            self.download(["backend-pack-hip-gfx9999.json"])
        with self.assertRaisesRegex(ValueError, "unsafe"):
            self.download(["backend-pack-../../escape"])

    def test_tampered_candidates_and_duplicate_members_fail(self):
        source = self.candidate.read_bytes()
        for mutation in ("duplicate", "missing", "activated", "wrong target"):
            with self.subTest(mutation=mutation):
                obj = json.loads(source)
                entries = obj["backends"]
                if mutation == "duplicate":
                    entries.append(entries[-1])
                elif mutation == "missing":
                    entries.pop()
                elif mutation == "activated":
                    entries[-1]["activation"]["state"] = "activated"
                else:
                    entries[-1]["targets"] = ["../escape"]
                self.candidate.write_bytes(catalog.json_bytes(obj))
                with self.assertRaises(ValueError):
                    metadata.pack_bytes(self.candidate, self.version)

    def test_mismatched_attested_input_or_changed_candidate_fails(self):
        first = next(iter(self.canonical))
        original = self.sums.read_bytes()
        (self.root / first).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "differs"):
            metadata.stage(self.root, self.version)
        self.assertEqual(original, self.sums.read_bytes())
        (self.root / first).write_bytes(self.canonical[first])
        metadata.stage(self.root, self.version)
        self.candidate.write_bytes(self.candidate.read_bytes() + b" ")
        with self.assertRaisesRegex(evidence.EvidenceError, "does not match"):
            evidence._read_checksums(self.sums)

    def test_finalizer_requires_one_exact_complete_attested_build(self):
        matrix = gate.load_matrix()
        entries = gate.load_pack_entries(self.root)
        physical = gate.required_assets(self.version, matrix, entries)
        physical.update(gate.optional_experimental_archives(self.version, matrix))
        payloads = physical - {metadata.index_name(self.version), "SHA256SUMS",
                               f"openasr-{self.version}-build-provenance.bundle.json"}
        for name in payloads:
            path = self.root / name
            if not path.exists():
                path.write_bytes(name.encode())
        sums = {n: catalog.sha256_size(self.root / n)[0] for n in payloads}
        raw = "".join(f"{d}  {n}\r\n" for n, d in sums.items()).encode()
        self.sums.write_bytes(raw)
        subjects = [{"name": n, "digest": {"sha256": d}} for n, d in (self.subjects | sums).items()]
        statement = {"predicateType": compiler.ATTESTATION_PREDICATE_TYPE, "subject": subjects}
        verified = [{"verificationResult": {"statement": statement}}]

        def verify():
            gate.verify_publication_subjects(self.version, self.root, verified, physical)

        verify()
        dropped = subjects.pop()
        with self.assertRaisesRegex(ValueError, "attested subject"):
            verify()
        subjects.append(dropped)
        self.sums.write_bytes(raw + raw.splitlines(keepends=True)[0])
        with self.assertRaisesRegex(ValueError, "exactly once"):
            verify()
        self.sums.write_bytes(raw)
        for name in (next(iter(self.canonical)), metadata.CANDIDATE, self.host):
            with self.subTest(subject=name):
                path = self.root / name
                original = path.read_bytes()
                path.write_bytes(original + b" ")
                with self.assertRaises(ValueError):
                    verify()
                path.write_bytes(original)

    def test_invalid_or_duplicate_remote_assets_cannot_be_selected(self):
        candidate = {"name": metadata.CANDIDATE}
        for extra in [candidate, None, {}, {"name": "../outside"}]:
            with self.subTest(extra=extra), patch.object(
                gh_release.subprocess, "check_output",
                return_value=json.dumps({"assets": [candidate, extra]}),
            ), self.assertRaises((gh_release.DownloadError, ValueError)):
                gh_release.list_asset_names(self.tag)

    def test_legacy_checksum_lists_remain_literal(self):
        original = self.sums.read_bytes().replace(b"openasr-0.2.3-", b"openasr-0.2.2-")
        self.sums.write_bytes(original)
        self.candidate.unlink()
        self.assertEqual(len(evidence._read_checksums(self.sums)), len(self.subjects))
        self.assertFalse(metadata.indexed_packs("0.2.2"))
        self.assertTrue(metadata.indexed_packs("0.2.3"))
        self.assertIn("backend-pack-", self.sums.read_text())
