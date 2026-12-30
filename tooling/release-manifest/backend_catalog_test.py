import argparse
import copy
import hashlib
import json
import struct
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import backend_catalog


def minimal_pe(marker: bytes, certificate: bytes = b"") -> bytes:
    optional = 0x98
    security = optional + 112 + 4 * 8
    certificate_offset = 0x200
    data = bytearray(certificate_offset)
    data[:2] = b"MZ"
    data[0x3C:0x40] = struct.pack("<I", 0x80)
    data[0x80:0x84] = b"PE\0\0"
    data[0x94:0x96] = struct.pack("<H", 0xF0)
    data[optional : optional + 2] = struct.pack("<H", 0x20B)
    data[optional + 108 : optional + 112] = struct.pack("<I", 16)
    data[0x1F0 : 0x1F0 + min(len(marker), 16)] = marker[:16]
    if certificate:
        data[security : security + 8] = struct.pack(
            "<II", certificate_offset, len(certificate)
        )
        data.extend(certificate)
    return bytes(data)


class BackendCatalogTest(unittest.TestCase):
    def test_fingerprint_matches_native_fixture_for_null_and_absent_optionals(self):
        fixture_path = Path(__file__).resolve().parents[2] / "crates/openasr-core/tests/fixtures/backend_artifact_fingerprint.json"
        fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
        for omit in (False, True):
            with self.subTest(omit=omit):
                entry = copy.deepcopy(fixture["entry"])
                if omit:
                    entry.pop("min_driver_api", None)
                else:
                    entry["min_driver_api"] = None
                for file in entry["files"]:
                    for key in ("extract_subdir", "extracted_tree_sha256"):
                        if file.get(key) is None:
                            if omit:
                                file.pop(key, None)
                            else:
                                file[key] = None
                self.assertEqual(backend_catalog.artifact_fingerprint(entry), fixture["fingerprint"])
                entry["min_driver_api"] = "1.3.0"
                self.assertNotEqual(backend_catalog.artifact_fingerprint(entry), fixture["fingerprint"])

    def test_fingerprint_rejects_non_string_optional_metadata(self):
        entry = {"min_driver_api": True}
        with self.assertRaises(backend_catalog.BackendCatalogError):
            backend_catalog.artifact_fingerprint(entry)
        for key in ("extract_subdir", "extracted_tree_sha256"):
            with self.subTest(key=key), self.assertRaises(backend_catalog.BackendCatalogError):
                backend_catalog.artifact_fingerprint({"files": [{key: 1}]})

    def test_json_writer_is_utf8_with_lf_on_every_host(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "catalog.json"
            backend_catalog._write_utf8_lf(output, {"label": "粤语", "items": [1, 2]})
            payload = output.read_bytes()
            self.assertNotIn(b"\r", payload)
            self.assertTrue(payload.endswith(b"\n"))
            self.assertEqual(json.loads(payload), {"label": "粤语", "items": [1, 2]})

    def test_vendor_tree_digest_sorts_posix_paths_not_filesystem_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "B.bin").write_bytes(b"upper")
            (root / "a.bin").write_bytes(b"lower")
            digest = backend_catalog.materialized_tree_sha256(root, "vendor")
            rows = [("vendor/B.bin", 5, hashlib.sha256(b"upper").hexdigest()),
                    ("vendor/a.bin", 5, hashlib.sha256(b"lower").hexdigest())]
            rows.sort(key=lambda item: item[0])
            expected = hashlib.sha256(b"openasr-backend-tree-v1\0")
            for relative, size, sha256 in rows:
                encoded = relative.encode("utf-8")
                expected.update(struct.pack("<Q", len(encoded)))
                expected.update(encoded)
                expected.update(struct.pack("<Q", size))
                expected.update(sha256.encode("ascii"))
            self.assertEqual(digest, expected.hexdigest())
            self.assertEqual([item[0] for item in rows], ["vendor/B.bin", "vendor/a.bin"])

    def test_vendor_tree_rows_reject_nonportable_collisions_and_file_prefixes(
        self,
    ):
        digest = hashlib.sha256(b"payload").hexdigest()
        invalid_rows = (
            [("vendor/A.dll", 7, digest), ("vendor/a.dll", 7, digest)],
            [("vendor/runtime", 7, digest), ("vendor/runtime/a.dll", 7, digest)],
            [("vendor/bad?.dll", 7, digest)],
            [("vendor/caf\u00e9.dll", 7, digest)],
            [("vendor/oversized.dll", 1 << 64, digest)],
            [("vendor/type.dll", 7, None)],
        )
        for rows in invalid_rows:
            with self.subTest(rows=rows), self.assertRaises(
                backend_catalog.BackendCatalogError
            ):
                backend_catalog.materialized_tree_sha256_rows(rows)

    def _compile_fixture(self, root):
        plugin = root / "openasr-1.2.3-windows-x86_64-cuda-sm_86-plugin.dll"
        plugin.write_bytes(b"MZ-plugin")
        vendor = root / "vendor"
        vendor.mkdir()
        (vendor / "cudart64_13.dll").write_bytes(b"runtime")
        archive = root / "vendor.zip"
        with zipfile.ZipFile(archive, "w") as output:
            output.write(vendor / "cudart64_13.dll", "cudart64_13.dll")
        build = root / "build.json"
        cmake_contract = {
            "schema_version": 1,
            "cmake_version": "cmake version 4.0.0",
            "entries": {
                "CMAKE_BUILD_TYPE": "Release",
                "BUILD_SHARED_LIBS": "ON",
                "GGML_BACKEND_DL": "ON",
                "OPENASR_VERIFIED_BACKEND_LOADING_ONLY": "ON",
                "GGML_NATIVE": "OFF",
            },
            "compilers": {
                role: {
                    "filename": filename,
                    "sha256": character * 64,
                    "size_bytes": 1,
                }
                for role, filename, character in (
                    ("c", "cl.exe", "1"),
                    ("cxx", "cl.exe", "1"),
                    ("cuda", "nvcc.exe", "2"),
                )
            },
        }
        cmake_contract_sha256 = hashlib.sha256(
            json.dumps(
                cmake_contract, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
        ).hexdigest()
        build.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "topology": "neutral-backend-dl",
                    "host_abi": {"schema_version": 1, "fingerprint": "a" * 64},
                    "providers": {"cuda": True},
                    "backend_targets": {"cuda": ["sm_86"]},
                    "build_flags": {
                        "backend_dl": True,
                        "shared": True,
                        "verified_backend_loading_only": True,
                    },
                    "cmake_contract": cmake_contract,
                    "cmake_contract_sha256": cmake_contract_sha256,
                }
            ),
            encoding="utf-8",
        )
        args = argparse.Namespace(
            build_manifest=build,
            provider="cuda",
            plugin=plugin,
            vendor_archive=archive,
            vendor_tree=vendor,
            vendor_extract_subdir="vendor",
            version="1.2.3",
            minimum_cli_version="1.2.3",
            minimum_driver_api="13.0.0",
            base_url="https://dl.example/v1.2.3",
            mirror_base_url=None,
            backend_id=None,
            display_name=None,
            require_single_target=True,
        )
        return args

    @staticmethod
    def _v4_abi(revision):
        return dict(
            schema_version=4, fingerprint="a" * 64, ggml_host_surface_sha256="c" * 64,
            ggml_revision=revision, ggml_headers_sha256="2" * 64,
            compile_flags_sha256="3" * 64, openasr_ffi_sha256="4" * 64,
            openasr_extension_sha256="5" * 64, ggml_backend_api_version=1,
            target="x86_64-pc-windows-msvc", crt="msvc-md", toolchain="msvc-v143",
        )

    def test_compile_v4_requires_et_disabled_and_valid_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = self._compile_fixture(Path(tmp))
            build = json.loads(args.build_manifest.read_bytes())
            build["host_abi"] = self._v4_abi("f" * 40)
            contract = build["cmake_contract"]
            for value in (None, "ON", "OFF"):
                if value is not None:
                    contract["entries"]["GGML_ET"] = value
                build["cmake_contract_sha256"] = hashlib.sha256(
                    json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()
                ).hexdigest()
                args.build_manifest.write_text(json.dumps(build))
                if value != "OFF":
                    with self.assertRaisesRegex(backend_catalog.BackendCatalogError, "GGML_ET"):
                        backend_catalog.compile_entry(args)
                else:
                    self.assertEqual(backend_catalog.compile_entry(args)["host_abi"], build["host_abi"])
            del build["host_abi"]["ggml_revision"]
            args.build_manifest.write_text(json.dumps(build))
            with self.assertRaisesRegex(backend_catalog.BackendCatalogError, "ggml_revision"):
                backend_catalog.compile_entry(args)

    def test_compile_binds_actual_plugin_vendor_tree_and_host_abi(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = self._compile_fixture(Path(tmp))
            build, plugin = args.build_manifest, args.plugin
            entry = backend_catalog.compile_entry(args)
            self.assertEqual(entry["id"], "cuda-windows-x86_64-aaaaaaaaaaaa-sm_86")
            self.assertEqual(entry["targets"], ["sm_86"])
            self.assertEqual(entry["min_driver_api"], "13.0.0")
            self.assertEqual(entry["files"][0]["sha256"], backend_catalog.sha256_size(plugin)[0])
            self.assertEqual(entry["files"][1]["extract_subdir"], "vendor")
            self.assertEqual(len(entry["files"][1]["extracted_tree_sha256"]), 64)

            build_data = json.loads(build.read_text(encoding="utf-8"))
            build_data["build_flags"]["verified_backend_loading_only"] = False
            build.write_text(json.dumps(build_data), encoding="utf-8")
            with self.assertRaises(backend_catalog.BackendCatalogError):
                backend_catalog.compile_entry(args)

    def test_two_shared_builds_produce_twenty_independent_local_trial_cells(self):
        import windows_shared_plugin as shared

        rows = json.loads(shared.MATRIX.read_bytes())
        entries = {}
        for provider, prefix, count, driver in [
            ("cuda", "cuda", 6, "12.0.0"),
            ("hip", "rocm", 14, "7.2.0"),
        ]:
            with self.subTest(provider=provider), tempfile.TemporaryDirectory() as tmp:
                args = self._compile_fixture(Path(tmp))
                args.provider = provider
                args.require_single_target = False
                args.minimum_driver_api = driver
                args.plugin = args.plugin.rename(
                    Path(tmp) / f"openasr-1.2.3-windows-x86_64-{prefix}-shared-plugin.dll"
                )
                physical = shared.build_targets(provider, shared.plan(provider, rows))
                build = json.loads(args.build_manifest.read_bytes())
                build["providers"] = {provider: True}
                build["backend_targets"] = {provider: physical}
                args.build_manifest.write_text(json.dumps(build))
                cells = backend_catalog.compile_shared_entries(args)
                self.assertEqual(len(cells), count)
                self.assertEqual(len({c["id"] for c in cells.values()}), count)
                self.assertEqual(len({backend_catalog.artifact_fingerprint(c) for c in cells.values()}), count)
                self.assertEqual({c["files"][0]["filename"] for c in cells.values()}, {args.plugin.name})
                for name, cell in cells.items():
                    target, = cell["targets"]
                    self.assertEqual(name, f"backend-pack-{provider}-{target}.json")
                    self.assertEqual(cell["activation"], {"state": "local-trial"})
                    self.assertEqual(cell["min_driver_api"], "12.8.0" if target == "sm_120" else driver)
                    self.assertTrue(cell["id"].endswith("-" + target))
                entries.update(cells)
                for bad in [physical[:-1], physical + ["unreviewed"], [physical[0]]]:
                    build["backend_targets"][provider] = bad
                    args.build_manifest.write_text(json.dumps(build))
                    with self.assertRaises(backend_catalog.BackendCatalogError):
                        backend_catalog.compile_shared_entries(args)
        self.assertEqual(len(entries), 20)
        self.assertEqual(len({c["files"][0]["filename"] for c in entries.values()}), 2)

    def test_release_payloads_probe_six_objects_but_verify_all_21_bindings(self):
        import release_completeness as release
        import windows_shared_plugin as shared

        rows = release.load_matrix()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = []
            for provider, suffix in [
                ("cuda", "cuda-shared"), ("hip", "rocm-shared"), ("vulkan", "vulkan"),
            ]:
                folder = root / provider
                folder.mkdir()
                args = self._compile_fixture(folder)
                args.provider = provider
                args.require_single_target = False
                args.base_url = "https://dl.openasr.org/core/v1.2.3"
                args.mirror_base_url = "https://github.com/QuintinShaw/openasr/releases/download/v1.2.3"
                args.plugin = args.plugin.rename(root / f"openasr-1.2.3-windows-x86_64-{suffix}-plugin.dll")
                args.vendor_archive = args.vendor_archive.rename(root / f"openasr-vendor-{provider}.zip")
                build = json.loads(args.build_manifest.read_bytes())
                build["host_abi"]["ggml_revision"] = "f" * 40
                build["providers"] = {provider: True}
                build["backend_targets"] = {
                    provider: [] if provider == "vulkan" else shared.build_targets(provider, shared.plan(provider, rows))
                }
                args.build_manifest.write_text(json.dumps(build))
                cells = ({"backend-pack-vulkan-generic.json": backend_catalog.compile_entry(args)}
                         if provider == "vulkan" else backend_catalog.compile_shared_entries(args))
                for name, cell in cells.items():
                    path = root / name
                    path.write_text(json.dumps(cell))
                    paths.append(path)

            self.assertEqual(len(paths), 21)
            candidate = root / "catalog.backends.candidate.json"
            candidate.write_bytes(backend_catalog.json_bytes({"backends": [json.loads(p.read_bytes()) for p in paths]}))
            subjects = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir() if p.is_file()}
            with self.assertRaisesRegex(ValueError, "catalog.backends.candidate"):
                release.backend_payload_names("1.2.3", root, {n: d for n, d in subjects.items() if n != candidate.name})
            names = release.backend_payload_names("1.2.3", root, subjects)
            self.assertEqual(len(names), 6)
            with mock.patch.object(backend_catalog, "sha256_size", wraps=backend_catalog.sha256_size) as hash_file:
                report = backend_catalog.verify_release_assets(paths, root, "1.2.3")
                self.assertEqual(hash_file.call_count, 6)
                self.assertEqual(report["verified_bytes"], sum((root / n).stat().st_size for n in names))
            hints = root / "hints.json"
            backend_catalog.compile_update_hints(paths, hints)
            providers = json.loads(hints.read_bytes())["windows-x86_64"]["providers"]
            self.assertEqual({k: len(v["targets"]) for k, v in providers.items()}, {"cuda": 6, "hip": 14, "vulkan": 1})
            catalog = root / "catalog.json"
            catalog.write_text(json.dumps({"backends": release.load_pack_entries(root)}))
            def head(url):
                return 200, (root / url.rsplit("/", 1)[1]).stat().st_size
            self.assertEqual(len(backend_catalog.verify_catalog_cdn(catalog, "1.2.3", head)["verified_urls"]), 6)

            last = root / "backend-pack-cuda-sm_120.json"
            entry = json.loads(last.read_bytes())
            entry["files"][0]["sha256"] = "e" * 64
            last.write_text(json.dumps(entry))
            with self.assertRaisesRegex(release.qualification_manifest.QualificationManifestError, "attestation"):
                release.backend_payload_names("1.2.3", root, subjects)
            subjects[last.name] = hashlib.sha256(last.read_bytes()).hexdigest()
            with self.assertRaisesRegex(release.CompletenessError, "conflicting|provenance"):
                release.backend_payload_names("1.2.3", root, subjects)
            with self.assertRaisesRegex(backend_catalog.BackendCatalogError, "does not match"):
                backend_catalog.verify_release_assets(paths, root, "1.2.3")

    def test_merge_retains_old_abi_and_rejects_ambiguous_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = {
                "id": "cuda-old",
                "vendor": "cuda",
                "version": "0.2.2",
                "host_abi": {"schema_version": 3, "fingerprint": "1" * 64},
                "targets": ["sm_86"],
            }
            catalog = root / "catalog.json"
            catalog.write_text(json.dumps({"backends": [old]}), encoding="utf-8")
            new = dict(old, id="cuda-new", host_abi={"schema_version": 3, "fingerprint": "2" * 64})
            entry = root / "entry.json"
            entry.write_text(json.dumps(new), encoding="utf-8")
            out = root / "out.json"
            backend_catalog.merge_catalog(catalog, [entry], out)
            self.assertEqual(
                [item["id"] for item in json.loads(out.read_text())["backends"]],
                ["cuda-new", "cuda-old"],
            )
            duplicate = root / "duplicate.json"
            duplicate.write_text(json.dumps(dict(old, id="cuda-duplicate")), encoding="utf-8")
            with self.assertRaises(backend_catalog.BackendCatalogError):
                backend_catalog.merge_catalog(catalog, [duplicate], out)

    def test_merge_rejects_overwriting_published_slot_and_allows_exact_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = {
                "id": "hip-windows-x86_64-aaaaaaaaaaaa-gfx1200",
                "vendor": "hip",
                "version": "0.1.41",
                "min_cli_version": "0.1.41",
                "activation": {"state": "published-inert"},
                "host_abi": {"schema_version": 3, "fingerprint": "a" * 64},
                "targets": ["gfx1200"],
                "files": [{"filename": "old.dll", "sha256": "1" * 64}],
            }
            cuda = {
                "id": "cuda-windows-x86_64-aaaaaaaaaaaa-sm_90",
                "vendor": "cuda",
                "version": "0.1.34",
                "host_abi": {"schema_version": 3, "fingerprint": "a" * 64},
                "targets": ["sm_90"],
                "files": [{"filename": "cuda.dll", "sha256": "2" * 64}],
            }
            catalog = root / "catalog.json"
            catalog.write_text(json.dumps({"backends": [old, cuda]}), encoding="utf-8")
            new = dict(
                old,
                version="0.2.0",
                min_cli_version="0.2.0",
                files=[{"filename": "new.dll", "sha256": "3" * 64}],
            )
            entry = root / "entry.json"
            entry.write_text(json.dumps(new), encoding="utf-8")
            out = root / "out.json"
            with self.assertRaisesRegex(backend_catalog.BackendCatalogError, "changed its published lookup"):
                backend_catalog.merge_catalog(catalog, [entry], out)
            self.assertFalse(out.exists())

            conflict = root / "conflict.json"
            conflict.write_text(json.dumps(dict(new, files=[{"filename": "other.dll"}])), encoding="utf-8")
            with self.assertRaises(backend_catalog.BackendCatalogError):
                backend_catalog.merge_catalog(catalog, [entry, conflict], out)
            entry.write_text(json.dumps(old), encoding="utf-8")
            backend_catalog.merge_catalog(catalog, [entry], out)
            self.assertEqual(backend_catalog.backend_entries(json.loads(out.read_text())), {
                old["id"]: old, cuda["id"]: cuda,
            })

    def test_compatibility_rejects_removal_ambiguity_and_reopening_revocations(self):
        old = {
            "id": "cuda-existing",
            "vendor": "cuda",
            "version": "0.2.2",
            "min_cli_version": "0.2.2",
            "host_abi": {"schema_version": 3, "fingerprint": "a" * 64},
            "targets": ["sm_86"],
            "activation": {"state": "revoked"},
        }
        previous = {"backends": [old]}
        base_new = dict(old, version="0.2.3", min_cli_version="0.2.3",
                        activation={"state": "local-trial"})
        cases = [
            ([], "removed historical"),
            ([old, dict(base_new, id="duplicate")], "ambiguous"),
            ([old, dict(base_new, id="new", targets=["sm_90"])], "already published host ABI"),
            ([dict(old, min_cli_version="0.2.3")], "changed its published lookup"),
            ([dict(old, activation={"state": "local-trial"})], "cannot change revoked"),
        ]
        for rows, error in cases:
            with self.subTest(error=error), self.assertRaisesRegex(backend_catalog.BackendCatalogError, error):
                backend_catalog.verify_backend_compatibility(previous, {"backends": rows})
        candidate = dict(base_new, id="new", host_abi={"schema_version": 3, "fingerprint": "b" * 64})
        backend_catalog.verify_backend_compatibility(previous, {"backends": [old, candidate]})
        revoked = dict(candidate, activation={"state": "revoked"})
        backend_catalog.verify_backend_compatibility({"backends": [candidate]}, {"backends": [revoked]})

    def test_verify_catalog_cdn_requires_live_canonical_urls_for_the_release_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            catalog = Path(tmp) / "catalog.json"
            plugin_url = "https://dl.openasr.org/core/v0.1.35/hip.dll"
            vendor_url = "https://dl.openasr.org/core/v0.1.35/vendor.zip"
            catalog.write_text(
                json.dumps(
                    {
                        "backends": [
                            {
                                "id": "hip-gfx1200",
                                "vendor": "hip",
                                "version": "0.1.35",
                                "files": [
                                    {
                                        "filename": "hip.dll",
                                        "url": plugin_url,
                                        "size_bytes": 70,
                                        "sha256": "a" * 64,
                                    },
                                    {
                                        "filename": "vendor.zip",
                                        "url": vendor_url,
                                        "size_bytes": 200,
                                        "sha256": "b" * 64,
                                    },
                                ],
                            },
                            {
                                "id": "cuda-sm90",
                                "vendor": "cuda",
                                "version": "0.1.34",
                                "files": [
                                    {
                                        "filename": "cuda.dll",
                                        "url": "https://dl.openasr.org/core/v0.1.34/cuda.dll",
                                        "size_bytes": 10,
                                        "sha256": "c" * 64,
                                    }
                                ],
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            heads = {plugin_url: (200, 70), vendor_url: (200, 200)}
            result = backend_catalog.verify_catalog_cdn(
                catalog, "0.1.35", head=lambda url: heads[url]
            )
            self.assertEqual(result["versions"], ["0.1.35"])
            self.assertEqual(result["verified_urls"], [plugin_url, vendor_url])

            heads[vendor_url] = (404, None)
            with self.assertRaises(backend_catalog.BackendCatalogError):
                backend_catalog.verify_catalog_cdn(
                    catalog, "0.1.35", head=lambda url: heads[url]
                )

    def test_verify_catalog_cdn_without_version_gates_every_backend_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            catalog = Path(tmp) / "catalog.json"
            urls = {
                "https://dl.openasr.org/core/v0.1.34/cuda.dll": (200, 10),
                "https://dl.openasr.org/core/v0.1.35/hip.dll": (200, 20),
            }
            catalog.write_text(
                json.dumps(
                    {
                        "backends": [
                            {
                                "vendor": "cuda",
                                "version": "0.1.34",
                                "files": [
                                    {
                                        "filename": "cuda.dll",
                                        "url": next(iter(urls)),
                                        "size_bytes": 10,
                                        "sha256": "a" * 64,
                                    }
                                ],
                            },
                            {
                                "vendor": "hip",
                                "version": "0.1.35",
                                "files": [
                                    {
                                        "filename": "hip.dll",
                                        "url": "https://dl.openasr.org/core/v0.1.35/hip.dll",
                                        "size_bytes": 20,
                                        "sha256": "b" * 64,
                                    }
                                ],
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            result = backend_catalog.verify_catalog_cdn(
                catalog, head=lambda url: urls[url]
            )
            self.assertEqual(result["versions"], ["0.1.34", "0.1.35"])
            self.assertEqual(result["verified_urls"], sorted(urls))

    def test_verify_catalog_cdn_rejects_conflicting_duplicate_url_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            catalog = Path(tmp) / "catalog.json"
            url = "https://dl.openasr.org/core/v0.1.35/shared.zip"
            catalog.write_text(
                json.dumps(
                    {
                        "backends": [
                            {
                                "vendor": "cuda",
                                "version": "0.1.35",
                                "files": [
                                    {
                                        "filename": "shared.zip",
                                        "url": url,
                                        "size_bytes": 10,
                                        "sha256": "a" * 64,
                                    }
                                ],
                            },
                            {
                                "vendor": "hip",
                                "version": "0.1.35",
                                "files": [
                                    {
                                        "filename": "shared.zip",
                                        "url": url,
                                        "size_bytes": 999,
                                        "sha256": "a" * 64,
                                    }
                                ],
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(
                backend_catalog.BackendCatalogError, "conflicting signed metadata"
            ):
                backend_catalog.verify_catalog_cdn(catalog, head=lambda _: (200, 10))

    def test_verify_catalog_cdn_rejects_same_size_duplicate_with_different_sha256(self):
        with tempfile.TemporaryDirectory() as tmp:
            catalog = Path(tmp) / "catalog.json"
            url = "https://dl.openasr.org/core/v0.1.35/shared.zip"
            catalog.write_text(
                json.dumps(
                    {
                        "backends": [
                            {
                                "vendor": vendor,
                                "version": "0.1.35",
                                "files": [
                                    {
                                        "filename": "shared.zip",
                                        "url": url,
                                        "size_bytes": 10,
                                        "sha256": digest * 64,
                                    }
                                ],
                            }
                            for vendor, digest in (("cuda", "a"), ("hip", "b"))
                        ]
                    }
                ),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(
                backend_catalog.BackendCatalogError, "conflicting signed metadata"
            ):
                backend_catalog.verify_catalog_cdn(catalog, head=lambda _: (200, 10))

    def test_verify_catalog_cdn_probes_identical_duplicate_metadata_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            catalog = Path(tmp) / "catalog.json"
            url = "https://dl.openasr.org/core/v0.1.35/shared.zip"
            record = {
                "filename": "shared.zip",
                "url": url,
                "size_bytes": 10,
                "sha256": "a" * 64,
            }
            catalog.write_text(
                json.dumps(
                    {
                        "backends": [
                            {"vendor": vendor, "version": "0.1.35", "files": [record]}
                            for vendor in ("cuda", "hip")
                        ]
                    }
                ),
                encoding="utf-8",
            )
            calls = []

            backend_catalog.verify_catalog_cdn(
                catalog, head=lambda candidate: calls.append(candidate) or (200, 10)
            )

            self.assertEqual(calls, [url])

    def test_verify_catalog_cdn_requires_filename_exactly_in_canonical_url(self):
        with tempfile.TemporaryDirectory() as tmp:
            catalog = Path(tmp) / "catalog.json"
            catalog.write_text(
                json.dumps(
                    {
                        "backends": [
                            {
                                "vendor": "cuda",
                                "version": "0.1.35",
                                "files": [
                                    {
                                        "filename": "signed-name.zip",
                                        "url": "https://dl.openasr.org/core/v0.1.35/other-name.zip",
                                        "size_bytes": 10,
                                        "sha256": "a" * 64,
                                    }
                                ],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(
                backend_catalog.BackendCatalogError, "not the canonical CDN URL"
            ):
                backend_catalog.verify_catalog_cdn(catalog, head=lambda _: (200, 10))

    def test_head_cdn_url_bounds_and_retries_curl(self):
        completed = backend_catalog.subprocess.CompletedProcess(
            args=[], returncode=0, stdout="HTTP/2 200\ncontent-length: 42\n", stderr=""
        )
        with mock.patch.object(backend_catalog.subprocess, "run", return_value=completed) as run:
            self.assertEqual(backend_catalog.head_cdn_url("https://example.invalid/file"), (200, 42))

        command = run.call_args.args[0]
        self.assertIn("--http1.1", command)
        self.assertIn("--connect-timeout", command)
        self.assertIn("--max-time", command)
        self.assertIn("--retry", command)
        self.assertIn("--retry-all-errors", command)

    def test_update_hints_bind_target_scoped_provider_candidates_to_one_host_abi(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = []
            for provider, target in (
                ("cuda", "sm_86"),
                ("cuda", "sm_89"),
                ("hip", "gfx1100"),
                ("vulkan", "generic"),
            ):
                entry = {
                    "id": f"{provider}-pack-{target}",
                    "vendor": provider,
                    "version": "1.2.3",
                    "host_abi": {
                        "fingerprint": "a" * 64,
                        "ggml_revision": "f" * 40,
                    },
                    "targets": [] if provider == "vulkan" else [target],
                    "min_driver_api": "1.0",
                    "files": [
                        {
                            "filename": f"ggml-{provider}.dll",
                            "sha256": "b" * 64,
                            "size_bytes": 10,
                            "role": "plugin",
                        },
                        {
                            "filename": f"{provider}-vendor.zip",
                            "sha256": "c" * 64,
                            "size_bytes": 20,
                            "role": "archive",
                            "extract_subdir": "vendor",
                            "extracted_tree_sha256": "d" * 64,
                        },
                    ],
                }
                path = root / f"{provider}-{target}.json"
                path.write_text(json.dumps(entry), encoding="utf-8")
                paths.append(path)
            out = root / "hints.json"
            backend_catalog.compile_update_hints(paths, out)
            hints = json.loads(out.read_text(encoding="utf-8"))["windows-x86_64"]
            self.assertEqual(hints["core_version"], "1.2.3")
            self.assertEqual(hints["host_abi_fingerprint"], "a" * 64)
            self.assertEqual(hints["ggml_revision"], "f" * 40)
            self.assertEqual(len(hints["catalog_entries_sha256"]), 64)
            self.assertEqual(
                list(hints["providers"]["cuda"]["targets"]),
                ["sm_86", "sm_89"],
            )
            self.assertEqual(
                hints["providers"]["cuda"]["targets"]["sm_86"]["size_bytes"], 30
            )
            self.assertEqual(
                len(
                    hints["providers"]["hip"]["targets"]["gfx1100"]
                    ["artifact_fingerprint"]
                ),
                64,
            )
            self.assertEqual(
                hints["providers"]["cuda"]["vendor"]["filename"], "cuda-vendor.zip"
            )
            self.assertEqual(
                hints["providers"]["vulkan"]["targets"]["generic"]["backend_id"],
                "vulkan-pack-generic",
            )

            bad = json.loads(paths[-1].read_text(encoding="utf-8"))
            bad["host_abi"]["fingerprint"] = "e" * 64
            paths[-1].write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(backend_catalog.BackendCatalogError):
                backend_catalog.compile_update_hints(paths, out)

            for index, path in enumerate(paths):
                row = json.loads(path.read_text(encoding="utf-8"))
                row["host_abi"] = self._v4_abi(str(index) * 40)
                path.write_text(json.dumps(row), encoding="utf-8")
            backend_catalog.compile_update_hints(paths[::-1], out)
            hints = json.loads(out.read_text(encoding="utf-8"))["windows-x86_64"]
            self.assertEqual(hints["ggml_revision"], "0" * 40)
            self.assertEqual(hints["ggml_host_surface_sha256"], "c" * 64)
            original = paths[-1].read_text(encoding="utf-8")
            for field, value in (("ggml_host_surface_sha256", "d" * 64), ("ggml_revision", "bad"),
                                 ("ggml_headers_sha256", ""), ("schema_version", 3)):
                bad = json.loads(original)
                bad["host_abi"][field] = value
                paths[-1].write_text(json.dumps(bad), encoding="utf-8")
                with self.subTest(field=field), self.assertRaises(backend_catalog.BackendCatalogError):
                    backend_catalog.compile_update_hints(paths, out)

    def test_update_hints_allow_content_addressed_cuda_vendor_families(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = []
            for provider, target, vendor_name in (
                ("cuda", "sm_86", "cuda-12-6.zip"),
                ("cuda", "sm_120", "cuda-12-8.zip"),
                ("hip", "gfx1100", "hip-vendor.zip"),
                ("vulkan", "generic", "vulkan-loader.zip"),
            ):
                entry = {
                    "id": f"{provider}-pack-{target}",
                    "vendor": provider,
                    "version": "1.2.3",
                    "host_abi": {
                        "fingerprint": "a" * 64,
                        "ggml_revision": "f" * 40,
                    },
                    "targets": [] if provider == "vulkan" else [target],
                    "min_driver_api": "1.0",
                    "files": [
                        {
                            "filename": f"ggml-{provider}-{target}.dll",
                            "sha256": "b" * 64,
                            "size_bytes": 10,
                            "role": "plugin",
                        },
                        {
                            "filename": vendor_name,
                            "sha256": "c" * 64,
                            "size_bytes": 20,
                            "role": "archive",
                            "extract_subdir": "vendor",
                            "extracted_tree_sha256": "d" * 64,
                        },
                    ],
                }
                path = root / f"{provider}-{target}.json"
                path.write_text(json.dumps(entry), encoding="utf-8")
                paths.append(path)
            out = root / "hints.json"
            backend_catalog.compile_update_hints(paths, out)
            hints = json.loads(out.read_text(encoding="utf-8"))["windows-x86_64"]
            self.assertNotIn("vendor", hints["providers"]["cuda"])
            self.assertEqual(
                hints["providers"]["cuda"]["targets"]["sm_86"]["vendor"]["filename"],
                "cuda-12-6.zip",
            )
            self.assertEqual(
                hints["providers"]["cuda"]["targets"]["sm_120"]["vendor"]["filename"],
                "cuda-12-8.zip",
            )
            self.assertEqual(
                hints["providers"]["hip"]["vendor"]["filename"], "hip-vendor.zip"
            )

    def test_release_asset_and_published_catalog_gates_bind_exact_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entries = []
            expected_entries = []
            for provider, marker, targets in (
                ("cuda", b"cuda", ["sm_86"]),
                ("hip", b"hip", ["gfx1100"]),
                ("vulkan", b"vulkan", []),
            ):
                plugin = root / f"ggml-{provider}.dll"
                vendor = root / f"{provider}-vendor.zip"
                plugin.write_bytes(marker + b"-plugin")
                vendor.write_bytes(marker + b"-vendor")
                files = []
                for asset, role in ((plugin, "plugin"), (vendor, "archive")):
                    digest, size = backend_catalog.sha256_size(asset)
                    record = {
                        "filename": asset.name,
                        "url": f"https://dl.openasr.org/core/v1.2.3/{asset.name}",
                        "mirrors": [
                            {
                                "source": "github",
                                "url": "https://github.com/QuintinShaw/openasr/"
                                f"releases/download/v1.2.3/{asset.name}",
                            }
                        ],
                        "sha256": digest,
                        "size_bytes": size,
                        "role": role,
                    }
                    if role == "archive":
                        record.update(
                            extract_subdir="vendor", extracted_tree_sha256="d" * 64
                        )
                    files.append(record)
                entry = {
                    "id": f"{provider}-release",
                    "vendor": provider,
                    "version": "1.2.3",
                    "host_abi": {"schema_version": 3, "fingerprint": "a" * 64},
                    "targets": targets,
                    "files": files,
                }
                path = root / f"entry-{provider}.json"
                path.write_text(json.dumps(entry), encoding="utf-8")
                entries.append(path)
                expected_entries.append(entry)

            report = backend_catalog.verify_release_assets(entries, root, "1.2.3")
            self.assertEqual(report["verified_files"], 6)
            self.assertEqual(set(report["providers"]), {"cuda", "hip", "vulkan"})

            catalog = root / "catalog.json"
            catalog.write_text(
                json.dumps({"schema_version": 1, "models": [], "backends": expected_entries}),
                encoding="utf-8",
            )
            catalog_report = backend_catalog.verify_catalog_entries(catalog, entries)
            self.assertEqual(
                catalog_report["verified_backend_ids"],
                ["cuda-release", "hip-release", "vulkan-release"],
            )
            with self.assertRaisesRegex(backend_catalog.BackendCatalogError, "unattested release"):
                backend_catalog.verify_catalog_entries(catalog, entries[:-1])

            plugin = root / "ggml-cuda.dll"
            plugin.write_bytes(b"tampered")
            with self.assertRaises(backend_catalog.BackendCatalogError):
                backend_catalog.verify_release_assets(entries, root, "1.2.3")
            with self.assertRaises(backend_catalog.BackendCatalogError):
                backend_catalog.verify_release_assets(entries, root, "9.9.9")

            bad_catalog = json.loads(catalog.read_text(encoding="utf-8"))
            bad_catalog["backends"][0]["targets"] = ["sm_89"]
            catalog.write_text(json.dumps(bad_catalog), encoding="utf-8")
            with self.assertRaises(backend_catalog.BackendCatalogError):
                backend_catalog.verify_catalog_entries(catalog, entries)

    def test_release_asset_gate_rejects_path_and_version_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entries = []
            for provider in ("cuda", "hip"):
                entry = {
                    "id": provider,
                    "vendor": provider,
                    "version": "9.9.9",
                    "host_abi": {"fingerprint": "a" * 64},
                    "targets": [provider],
                    "files": [
                        {
                            "filename": "../escape.dll",
                            "url": "https://example.invalid/escape.dll",
                            "sha256": "b" * 64,
                            "size_bytes": 1,
                            "role": "plugin",
                        }
                    ],
                }
                path = root / f"{provider}.json"
                path.write_text(json.dumps(entry), encoding="utf-8")
                entries.append(path)
            with self.assertRaises(backend_catalog.BackendCatalogError):
                backend_catalog.verify_release_assets(entries, root, "1.2.3")
            with self.assertRaises(backend_catalog.BackendCatalogError):
                backend_catalog.verify_release_assets(entries, root, "9.9.9")

    def test_artifact_fingerprint_binds_target_driver_and_payload(self):
        entry = {
            "id": "cuda-pack",
            "vendor": "cuda",
            "version": "1.2.3",
            "host_abi": {"fingerprint": "a" * 64},
            "targets": ["sm_86"],
            "min_driver_api": "13.0",
            "files": [
                {
                    "filename": "ggml-cuda.dll",
                    "sha256": "b" * 64,
                    "size_bytes": 10,
                    "role": "plugin",
                }
            ],
        }
        baseline = backend_catalog.artifact_fingerprint(entry)
        for field, value in (
            ("targets", ["sm_89"]),
            ("min_driver_api", "13.1"),
        ):
            changed = dict(entry, **{field: value})
            self.assertNotEqual(
                backend_catalog.artifact_fingerprint(changed), baseline
            )
        changed_file = json.loads(json.dumps(entry))
        changed_file["files"][0]["sha256"] = "c" * 64
        self.assertNotEqual(
            backend_catalog.artifact_fingerprint(changed_file), baseline
        )

    def test_bundle_manifest_hashes_final_bytes_and_roles(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fingerprint = "a" * 64
            host_abi = root / "openasr-backend-host-abi-v1.json"
            host_abi.write_text(
                json.dumps({"schema_version": 1, "fingerprint": fingerprint}),
                encoding="utf-8",
            )
            payloads = {
                "ggml.dll": minimal_pe(b"host"),
                "ggml-base.dll": minimal_pe(b"base"),
                "ggml-cpu-avx2.dll": minimal_pe(b"cpu"),
            }
            for name, payload in payloads.items():
                (root / name).write_bytes(payload)

            out = root / "openasr-backend-bundle-v1.json"
            backend_catalog.compile_bundled_manifest(root, host_abi, out)
            result = json.loads(out.read_text(encoding="utf-8"))

            self.assertEqual(result["host_abi_fingerprint"], fingerprint)
            self.assertEqual(result["schema_version"], 4)
            self.assertEqual(len(result["bundle_contract_sha256"]), 64)
            self.assertEqual(
                result["cpu_contract_sha256"],
                backend_catalog.provider_bundle_contract_sha256(
                    fingerprint, result["files"], "cpu"
                ),
            )
            self.assertEqual(
                {entry["provider"] for entry in result["files"]},
                {"host", "cpu"},
            )
            for entry in result["files"]:
                payload = payloads[entry["filename"]]
                self.assertEqual(entry["size_bytes"], len(payload))
                self.assertEqual(entry["sha256"], hashlib.sha256(payload).hexdigest())
                image_sha256, image_size = backend_catalog.pe_image_identity(
                    root / entry["filename"]
                )
                self.assertEqual(entry["image_sha256"], image_sha256)
                self.assertEqual(entry["image_size_bytes"], image_size)

    def test_pe_image_identity_is_stable_across_authenticode_certificate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            unsigned = root / "unsigned.dll"
            signed = root / "signed.dll"
            unsigned.write_bytes(minimal_pe(b"same"))
            signed.write_bytes(minimal_pe(b"same", b"certificate"))
            self.assertEqual(
                backend_catalog.pe_image_identity(unsigned),
                backend_catalog.pe_image_identity(signed),
            )

    def test_neutral_bundle_rejects_optional_vulkan_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            host_abi = root / "abi.json"
            host_abi.write_text(json.dumps({"fingerprint": "b" * 64}), encoding="utf-8")
            for name in (
                "ggml.dll",
                "ggml-base.dll",
                "ggml-cpu.dll",
                "ggml-vulkan.dll",
                "vulkan-1.dll",
            ):
                (root / name).write_bytes(minimal_pe(name.encode("ascii")))
            with self.assertRaises(backend_catalog.BackendCatalogError):
                backend_catalog.compile_bundled_manifest(root, host_abi, root / "bundle.json")


if __name__ == "__main__":
    unittest.main()
