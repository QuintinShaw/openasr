#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import os
import struct
import tempfile
import unittest
from pathlib import Path

from _catalog import load
from materialize_result_sidecars import (
    ResultSidecarError,
    build_sidecar,
    materialize_model,
)


MODEL = "qwen3-asr-0.6b"


class MaterializeResultSidecarsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        self.catalog = self.root / "models.toml"
        self.catalog.write_text(
            f'["{MODEL}"]\n'
            'quants = ["fp16", "q8_0"]\n'
        )
        self.packs = self.root / "tmp" / "publish" / MODEL / "packs"
        self.packs.mkdir(parents=True)

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def write_pack(
        self,
        quant: str,
        contents: bytes = b"general.architecture\0qwen3-asr\0oasr-pack",
    ) -> Path:
        if b"general.architecture" not in contents:
            contents = b"general.architecture\0qwen3-asr\0" + contents
        path = self.packs / f"{MODEL}-{quant}.oasr"
        path.write_bytes(contents)
        return path

    def read_result(self, quant: str) -> dict:
        return json.loads((self.packs / f"{MODEL}.{quant}.result.json").read_text())

    def test_writes_standard_sidecars_from_existing_packs(self) -> None:
        fp16 = self.write_pack("fp16", b"fp16-data")
        q8 = self.write_pack("q8_0", b"q8-data")

        results = materialize_model(repo_root=self.root, catalog_path=self.catalog, model=MODEL)

        self.assertEqual(
            results,
            [
                self.packs / f"{MODEL}.fp16.result.json",
                self.packs / f"{MODEL}.q8_0.result.json",
            ],
        )
        self.assertEqual(
            self.read_result("fp16"),
            {
                "model": MODEL,
                "quant": "fp16",
                "cli_token": "fp16",
                "pack": str(fp16),
                "size_bytes": fp16.stat().st_size,
                "sha256": hashlib.sha256(fp16.read_bytes()).hexdigest(),
            },
        )
        self.assertEqual(self.read_result("q8_0")["pack"], str(q8))

    def test_existing_matching_sidecar_is_accepted(self) -> None:
        pack = self.write_pack("fp16", b"stable")
        expected = {
            "model": MODEL,
            "quant": "fp16",
            "cli_token": "fp16",
            "pack": str(pack),
            "size_bytes": pack.stat().st_size,
            "sha256": hashlib.sha256(pack.read_bytes()).hexdigest(),
        }
        (self.packs / f"{MODEL}.fp16.result.json").write_text(json.dumps(expected, separators=(",", ":")) + "\n")

        materialize_model(
            repo_root=self.root,
            catalog_path=self.catalog,
            model=MODEL,
            quants=["fp16"],
        )

        self.assertEqual(self.read_result("fp16"), expected)

    def test_rewrites_relocated_sidecar_pack_path_when_bytes_match(self) -> None:
        pack = self.write_pack("fp16", b"stable")
        expected = {
            "model": MODEL,
            "quant": "fp16",
            "cli_token": "fp16",
            "pack": str(pack),
            "size_bytes": pack.stat().st_size,
            "sha256": hashlib.sha256(pack.read_bytes()).hexdigest(),
        }
        stale = {
            **expected,
            "pack": "/old/checkout/tmp/publish/qwen3-asr-0.6b/packs/qwen3-asr-0.6b-fp16.oasr",
        }
        (self.packs / f"{MODEL}.fp16.result.json").write_text(json.dumps(stale, separators=(",", ":")) + "\n")

        materialize_model(
            repo_root=self.root,
            catalog_path=self.catalog,
            model=MODEL,
            quants=["fp16"],
        )

        self.assertEqual(self.read_result("fp16"), expected)

    def test_rejects_existing_mismatched_sidecar(self) -> None:
        self.write_pack("fp16", b"actual")
        (self.packs / f"{MODEL}.fp16.result.json").write_text(
            json.dumps(
                {
                    "model": MODEL,
                    "quant": "fp16",
                    "cli_token": "fp16",
                    "pack": "wrong",
                    "size_bytes": 1,
                    "sha256": "0" * 64,
                }
            )
        )

        with self.assertRaisesRegex(ResultSidecarError, "mismatch"):
            materialize_model(
                repo_root=self.root,
                catalog_path=self.catalog,
                model=MODEL,
                quants=["fp16"],
            )

    def test_rejects_missing_pack(self) -> None:
        with self.assertRaisesRegex(ResultSidecarError, "pack missing"):
            materialize_model(
                repo_root=self.root,
                catalog_path=self.catalog,
                model=MODEL,
                quants=["fp16"],
            )

    def test_rejects_non_oasr_pack_path(self) -> None:
        pack = self.packs / f"{MODEL}-fp16.gguf"
        pack.write_bytes(b"not-oasr")

        with self.assertRaisesRegex(ResultSidecarError, ".oasr"):
            build_sidecar(MODEL, "fp16", pack)

    def test_rejects_legacy_qwen_architecture_metadata(self) -> None:
        pack = self.write_pack("fp16", b"general.architecture\0qwen3asr\0oasr-pack")

        with self.assertRaisesRegex(ResultSidecarError, "legacy qwen"):
            build_sidecar(MODEL, "fp16", pack)

    def test_nemotron_sidecar_binds_candidate_provenance(self) -> None:
        model = "nemotron-3-diarization"
        entry = load()[model]
        fields = {
            "general.architecture": model,
            "openasr.model.id": model,
            "openasr.model.family": "nemotron-diarization",
            "openasr.quantization": "fp16",
            "openasr.source.name": entry["upstream_repo"],
            "openasr.source.revision": entry["source_revision"],
            "openasr.source.sha256": entry["source_sha256"],
            "openasr.license.name": "OpenMDW-1.1",
            "openasr.license.source": entry["license_source"],
        }
        candidate = self.root / f"{model}.oasr"
        header = b"GGUF" + struct.pack("<IQQ", 3, 360, len(fields))
        for key, value in fields.items():
            header += struct.pack("<Q", len(key)) + key.encode()
            header += struct.pack("<IQ", 8, len(value)) + value.encode()
        candidate.write_bytes(header)
        self.assertEqual(build_sidecar(model, "fp16", candidate)["model"], model)
        with self.assertRaises(ResultSidecarError):
            build_sidecar(model, "q8_0", candidate)
        # Quant metadata alone must not let the FP16 upstream pass as Q8.
        renamed = header.replace(b"fp16", b"q8_0")
        candidate.write_bytes(renamed)
        with self.assertRaises(ResultSidecarError):
            build_sidecar(model, "q8_0", candidate)
        source, revision = entry["extra_sources"][0].split(":")[0].split("@")
        q8 = renamed
        for old, new in [(entry["upstream_repo"], source),
                         (entry["source_revision"], revision),
                         (entry["source_sha256"], entry["q8_source_sha256"])]:
            q8 = q8.replace(struct.pack("<Q", len(old)) + old.encode(),
                            struct.pack("<Q", len(new)) + new.encode())
        candidate.write_bytes(q8)
        self.assertEqual(build_sidecar(model, "q8_0", candidate)["quant"], "q8_0")
        for field in ("openasr.source.sha256", "openasr.license.name", "openasr.quantization"):
            value = fields[field].encode()
            candidate.write_bytes(header.replace(value, b"x" * len(value)) + value)
            with self.assertRaisesRegex(ResultSidecarError, field):
                build_sidecar(model, "fp16", candidate)

        # All of the original pairs still occur as bytes in these forged
        # headers. Only top-level, unique and correctly typed values count.
        key = b"openasr.source.sha256"
        prefix = struct.pack("<Q", len(key)) + key
        digest = entry["source_sha256"].encode()
        pair = prefix + struct.pack("<IQ", 8, len(digest)) + digest
        nested = struct.pack("<Q", 4) + b"note" + struct.pack("<IQ", 8, len(pair)) + pair
        extra = header[:16] + struct.pack("<Q", len(fields) + 1) + header[24:]
        cases = {
            "duplicate": extra + pair,
            "nested": header.replace(pair, nested),
            "wrong_type": extra.replace(pair, prefix + struct.pack("<II", 4, 0)) + nested,
            "array": header.replace(pair, prefix + struct.pack("<I", 9) + pair),
            "trailing": header.replace(pair, b"") + nested + pair,
            "truncated": header[:-1],
            "key_length": header[:24] + struct.pack("<Q", 2**64 - 1) + header[32:],
            "count": header[:16] + struct.pack("<Q", 2**64 - 1) + header[24:],
            "version": header[:4] + struct.pack("<I", 2) + header[8:],
        }
        for label, malformed in cases.items():
            with self.subTest(label=label), self.assertRaises(ResultSidecarError):
                candidate.write_bytes(malformed)
                build_sidecar(model, "fp16", candidate)

    @unittest.skipUnless(os.getenv("OPENASR_NEMOTRON_PACK"), "local FP16 candidate required")
    def test_nemotron_real_candidate_sidecar(self) -> None:
        candidate = Path(os.environ["OPENASR_NEMOTRON_PACK"])
        result = build_sidecar("nemotron-3-diarization", "fp16", candidate)
        self.assertEqual(result["size_bytes"], candidate.stat().st_size)
        self.assertEqual(result["quant"], "fp16")

    def test_diarizen_sidecar_requires_pinned_license_provenance(self) -> None:
        model = "diarizen-large-s80-v2"
        packs = self.root / "tmp" / "publish" / model / "packs"
        packs.mkdir(parents=True)
        pack = packs / f"{model}-fp16.oasr"
        pack.write_bytes(
            b"general.architecture\0diarizen-wavlm-conformer-segmentation\0"
            b"openasr.source.name\0BUT-FIT/diarizen-wavlm-large-s80-md-v2\0"
            b"openasr.source.revision\0f27b9ffbedcf422856d104ecee9b94be37ea578e\0"
            b"openasr.license.name\0CC BY-NC 4.0\0"
        )

        with self.assertRaisesRegex(ResultSidecarError, "openasr.license.source"):
            build_sidecar(model, "fp16", pack)

        pack.write_bytes(
            pack.read_bytes()
            + b"openasr.license.source\0"
            + b"https://huggingface.co/BUT-FIT/diarizen-wavlm-large-s80-md-v2/blob/"
            + b"f27b9ffbedcf422856d104ecee9b94be37ea578e/README.md\0"
        )
        sidecar = build_sidecar(model, "fp16", pack)
        self.assertEqual(sidecar["model"], model)

    def test_cohere_v2_sidecar_requires_v2_runtime_architecture(self) -> None:
        model = "cohere-transcribe-2.0-nano"
        pack = self.root / f"{model}-q8_0.oasr"
        pack.write_bytes(b"general.architecture\0cohere\0oasr-pack")

        with self.assertRaisesRegex(ResultSidecarError, "expected cohere_asr_v2"):
            build_sidecar(model, "q8_0", pack)

        pack.write_bytes(b"general.architecture\0cohere_asr_v2\0oasr-pack")
        sidecar = build_sidecar(model, "q8_0", pack)
        self.assertEqual(sidecar["model"], model)

    def test_rejects_quant_outside_catalog(self) -> None:
        with self.assertRaisesRegex(ResultSidecarError, "not in publish catalog"):
            materialize_model(
                repo_root=self.root,
                catalog_path=self.catalog,
                model=MODEL,
                quants=["q4_k"],
            )


if __name__ == "__main__":
    unittest.main()
