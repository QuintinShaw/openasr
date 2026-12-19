import copy
import json
import unittest

from unittest.mock import patch

from model_addition import check, previous_pair


class AdditionTests(unittest.TestCase):
    model = "example"
    old = {"models": [{"id": "asr"}], "generated_at": "old", "backends": [{"id": "gpu"}]}
    row = {
        "id": model, "kind": "capability-pack", "public": True,
        "hf_repo": "OpenASR/example", "hf_revision": "a" * 40,
        "quants": [{
            "quant": "fp16", "filename": "example-fp16.oasr",
            "url": "https://huggingface.co/OpenASR/example/resolve/" + "a" * 40 + "/example-fp16.oasr",
            "sha256": "0" * 64, "size_bytes": 100,
        }],
    }

    def setUp(self):
        self.new = copy.deepcopy(self.old)
        self.new["generated_at"] = "new"
        self.new["models"].append(copy.deepcopy(self.row))

    def verify(self, epoch=2):
        def pair(obj, n):
            return json.dumps(obj).encode(), json.dumps({"catalog_epoch": n}).encode()
        return check(pair(self.old, 1), pair(self.new, epoch), self.model)

    def test_one_addition(self):
        self.assertEqual(self.verify(), self.row["quants"])
        for epoch in (0, 1, 3):
            with self.assertRaises(ValueError):
                self.verify(epoch)

    def test_no_other_edits(self):
        for key in ("models", "backends"):
            with self.assertRaises(ValueError):
                self.new[key][0]["id"] = "changed"
                self.verify()
            self.new[key][0] = self.old[key][0].copy()
        self.new["models"].append(self.row)
        with self.assertRaises(ValueError):
            self.verify()

    def test_no_private_alias_or_floating_files(self):
        for field, value in (("public", False), ("aliases", ["asr"]), ("kind", "asr-model"),
                             ("hf_revision", "main"), ("hf_repo", "unknown/example"), ("quants", [])):
            self.new["models"][-1] = dict(self.row, **{field: value})
            with self.assertRaises(ValueError):
                self.verify()
        for field, value in (("url", "https://example.com"), ("size_bytes", 0),
                             ("sha256", "invalid"), ("filename", "../pack")):
            quant = dict(self.row["quants"][0], **{field: value})
            self.new["models"][-1] = dict(self.row, quants=[quant])
            with self.assertRaises(ValueError):
                self.verify()

    @patch("model_addition.subprocess.check_output")
    @patch("model_addition.read_pair")
    def test_transport_repair_pins_parent_and_signed_bytes(self, read, changed):
        candidate = (b"candidate", b"signature")
        prior = (b"prior", b"old signature")
        sha = b"ad2c3947b3ed24dad43cfac175beb1ed5020c479"
        path = b"scripts/deploy-catalog-edgeone.sh\0"
        read.side_effect = [candidate, candidate, prior]
        changed.side_effect = [path, sha]
        self.assertEqual(previous_pair(candidate), prior)
        read.assert_called_with("HEAD^1^1^1")
        for paths, parent, pair in ((path, b"other", candidate),
                                    (path, sha, prior),
                                    (path + b"other\0", sha, candidate)):
            changed.side_effect = [paths, parent]
            read.side_effect = [candidate, pair]
            with self.assertRaises(ValueError):
                previous_pair(candidate)

    @patch("model_addition.subprocess.check_output")
    @patch("model_addition.read_pair")
    def test_only_one_delivery_repair(self, read, changed):
        candidate = (b"candidate", b"signature")
        prior = (b"prior", b"old signature")
        read.return_value = prior
        self.assertEqual(previous_pair(candidate), prior)
        changed.assert_not_called()
        read.side_effect = [candidate, prior]
        changed.return_value = b".github/workflows/add-capability-pack.yml\0"
        self.assertEqual(previous_pair(candidate), prior)
        read.assert_called_with("HEAD^1^1")
        read.side_effect = None
        read.return_value = candidate
        for name in (b"model-registry/catalog.json", b"scripts/deploy-catalog-edgeone.sh",
                     b"crates/openasr-core/src/lib.rs"):
            changed.return_value = b".github/workflows/add-capability-pack.yml\0" + name + b"\0"
            with self.assertRaises(ValueError):
                previous_pair(candidate)
