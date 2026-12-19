import copy
import json
import unittest

from model_addition import check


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
