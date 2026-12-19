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

    def test_nemotron_q8_extension_retains_fp16_and_rechecks_both_files(self):
        self.model = model = "nemotron-3-diarization"
        def quant(name, suffix, revision, recommended):
            filename = f"{model}-{name}.oasr"
            return dict(quant=name, suffix=suffix, filename=filename,
                        url=f"https://huggingface.co/OpenASR/{model}/resolve/{revision}/{filename}",
                        pull=f"{model}:{suffix}", recommended=recommended,
                        sha256=("0" if recommended else "1") * 64, size_bytes=100)
        old = dict(self.row, id=model, hf_repo=f"OpenASR/{model}", recommended_quant="fp16",
                   quants=[quant("fp16", "fp16", "a" * 40, True)])
        self.old = copy.deepcopy(self.old)
        self.old["models"].append(old)
        rev = "b" * 40
        pair = [quant("fp16", "fp16", rev, True), quant("q8_0", "q8", rev, False)]
        self.new["models"][-1] = dict(old, hf_revision=rev, quants=pair)
        self.assertEqual(self.verify(), pair)
        for index, key, value in [(0, "sha256", "2" * 64), (0, "size_bytes", 111),
                                  (0, "url", old["quants"][0]["url"]),
                                  (1, "pull", model + ":fp16"), (1, "recommended", True),
                                  (1, "sha256", "0" * 64), (1, "quant", "q4_k")]:
            with self.subTest(key=key), patch.dict(pair[index], {key: value}):
                with self.assertRaises(ValueError):
                    self.verify()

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
