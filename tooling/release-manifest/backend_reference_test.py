import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import backend_reference as ref


class ReferenceTests(unittest.TestCase):
    def test_contract_must_be_ordered_v2_versions(self):
        for old, new in [("0.2.2", "0.2.3"), ("0.2.5", "0.2.5"),
                         ("0.2.6", "0.2.5"), ("0.2.04", "0.2.5")]:
            with self.subTest(old=old), self.assertRaises(ValueError):
                ref.resolve(old, new, None)

    def test_fingerprint_changes_for_build_inputs_and_rejects_policy_drift(self):
        def compute(version, *, native="a", sdk="b", policy="v2-rescue"):
            def git(*args):
                if args[0] == "ls-tree":
                    files = {
                        "Cargo.toml": version, "Cargo.lock": version,
                        "tooling/system-audio-check/Cargo.lock": version,
                        "crates/openasr-cli/src/cli_args.rs": version,
                        "skills/openasr/SKILL.md": version,
                        "crates/openasr-core/build.rs": native,
                        ".github/workflows/release-binaries.yml": sdk,
                    }
                    return b"".join(f"100644 blob {v}\t{k}\0".encode() for k, v in files.items())
                if args[-1].endswith("Cargo.toml"):
                    return f'[workspace.package]\nversion="{version}"'.encode()
                if args[-1].endswith("Cargo.lock"):
                    return f'[[package]]\nname="openasr-core"\nversion="{version}"'.encode()
                return f'"local-trial-{policy}"'.encode()
            with mock.patch.object(ref, "git", side_effect=git):
                return ref.inputs("HEAD", version)
        old = compute("0.2.3")
        with self.assertRaisesRegex(ValueError, "activation"):
            compute("0.2.3", policy="v1")
        self.assertEqual(old, compute("0.2.4"))
        self.assertEqual(old, compute("0.2.5"))
        self.assertNotEqual(old, compute("0.2.5", native="c"))
        self.assertNotEqual(old, compute("0.2.5", sdk="d"))
        with self.assertRaisesRegex(ValueError, "activation"):
            compute("0.2.5", policy="v1")

    def test_plan_is_not_evidence_and_verify_recomputes_the_reference(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(ref, "resolve") as resolve:
            file = Path(tmp) / "ref.json"
            args = ["test", "prepare", "v0.2.5", "--reuse-from", "v0.2.4", "--reference", str(file)]
            data = dict(source_version="0.2.4", target_version="0.2.5", packs={}, assets={})
            resolve.return_value = data
            with mock.patch("sys.argv", args + ["--dry-run"]):
                ref.main()
            self.assertFalse(file.exists())
            with mock.patch("sys.argv", args + ["--staged-host", "neutral.zip"]):
                ref.main()
            args[1] = "verify"
            with mock.patch("sys.argv", args + ["--staged-host", "neutral.zip"]), self.assertRaises(SystemExit):
                ref.main()
            with mock.patch("sys.argv", args):
                ref.main()
                self.assertIsNone(resolve.call_args.args[-1])
                file.write_text(json.dumps(dict(data, assets={"different": "digest"})))
                with self.assertRaisesRegex(ValueError, "differs"):
                    ref.main()
