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
        def compute(version, *, native="a", sdk="b", policy="v2-rescue", pin="a" * 40, surface=None):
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
                    rows = b"".join(f"100644 blob {v}\t{k}\0".encode() for k, v in files.items())
                    return rows + f"160000 commit {pin}\tcrates/openasr-core/third_party/openasr-ggml\0".encode()
                if args[-1].endswith("Cargo.toml"):
                    return f'[workspace.package]\nversion="{version}"'.encode()
                if args[-1].endswith("Cargo.lock"):
                    return f'[[package]]\nname="openasr-core"\nversion="{version}"'.encode()
                return f'"local-trial-{policy}"'.encode()
            with mock.patch.object(ref, "git", side_effect=git):
                return ref.inputs("HEAD", version, host_surface=surface)
        old = compute("0.2.3")
        self.assertNotEqual(old, compute("0.2.4", pin="b" * 40))
        v4 = compute("0.3.0", surface="c" * 64)
        self.assertEqual(v4, compute("0.3.1", pin="b" * 40, surface="c" * 64))
        self.assertNotEqual(v4, compute("0.3.1", surface="d" * 64))
        self.assertNotEqual(v4, compute("0.3.1", native="b", surface="c" * 64))
        with self.assertRaisesRegex(ValueError, "submodule"):
            compute("0.3.1", pin="", surface="c" * 64)
        with self.assertRaisesRegex(ValueError, "activation"):
            compute("0.2.3", policy="v1")
        self.assertEqual(old, compute("0.2.4"))
        self.assertEqual(old, compute("0.2.5"))
        self.assertNotEqual(old, compute("0.2.5", native="c"))
        self.assertNotEqual(old, compute("0.2.5", sdk="d"))
        with self.assertRaisesRegex(ValueError, "activation"):
            compute("0.2.5", policy="v1")

    def test_review_commit_only_accepts_full_commit_with_evidence(self):
        row = {"source": "0.2.3", "source_commit": "b" * 40, "review": {}}
        for value in (None, 1, "HEAD", "a" * 39, "-n", "a" * 40):
            with self.subTest(value=value), mock.patch.object(
                ref, "git", return_value=json.dumps({"0.2.5": dict(row, review_commit=value)}).encode()
            ):
                if value == "a" * 40:
                    self.assertEqual(ref.policy("0.2.5", "HEAD")["review_commit"], value)
                else:
                    with self.assertRaises(ValueError):
                        ref.policy("0.2.5", "HEAD")

    def test_reviewed_tree_only_allows_non_build_content_edits(self):
        anchor = "a" * 40
        row = {"review_commit": anchor}

        def compare(before, after, ancestor=anchor):
            with mock.patch.object(ref, "git", side_effect=[anchor.encode(), ancestor.encode()]), \
                    mock.patch.object(ref, "tree", side_effect=[before, after]), \
                    mock.patch.object(ref, "inputs", return_value="original") as fingerprint:
                result = ref.review_inputs("release", "0.2.5", row)
                fingerprint.assert_called_once_with(anchor, "0.2.5", reviewed=True)
                return result

        old, new = b"100644 blob old", b"100644 blob new"
        allowed = ["docs/RELEASING.md", "tooling/release-manifest/README.md",
                   ".github/workflows/deploy-catalog.yml", "scripts/deploy-catalog-edgeone.sh"]
        before, after = (dict.fromkeys(allowed, value) for value in (old, new))
        self.assertEqual(compare(before, after), "original")
        with self.assertRaisesRegex(ValueError, "ancestor"):
            compare(before, after, "c" * 40)
        for path in ("Cargo.lock", "Cargo.toml", "crates/openasr-core/build.rs",
                     "crates/openasr-cli/src/main.rs", "skills/openasr/references/devices.md",
                     "model-registry/catalog.public.json", "model-registry/catalog.signature.json",
                     "model-registry/catalog.epoch", ".github/workflows/release-binaries.yml",
                     "tooling/release-manifest/backend_catalog.py", "unknown"):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "changed input"):
                compare({**before, path: old}, {**after, path: new})
        for other in ({}, {"README.md": b"120000 blob link"}, {"README.md": b"100755 blob exec"}):
            with self.assertRaisesRegex(ValueError, "changed input"):
                compare({"README.md": old}, other)
            with self.assertRaisesRegex(ValueError, "changed input"):
                compare(other, {"README.md": old})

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
