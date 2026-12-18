"""Checks for the offline Sortformer converter. Real cases use local pins."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import gguf
import numpy as np

import convert_nemotron as converter


class TestConverter(unittest.TestCase):
    def test_unpinned_input_is_rejected_before_parse(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "wrong.gguf"
            source.write_bytes(b"GGUF")
            out = Path(tmp) / "wrong.oasr"
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                converter.convert(source, out, "fp16")
            self.assertFalse(out.exists())

    def test_bf16_source_only(self):
        with self.assertRaisesRegex(ValueError, "precision"):
            converter.convert(Path("unused"), Path("unused.oasr"), "bf16")

    def test_only_one_extra_head_is_removed(self):
        for name in ("weight", "bias"):
            self.assertIsNone(converter.canonical_name(f"sortformer_modules.hidden_to_spks.{name}"))
            self.assertEqual(
                converter.canonical_name(f"sortformer_modules.single_hidden_to_spks.{name}"),
                f"head.single_hidden_to_spks.{name}",
            )

    @unittest.skipUnless(os.environ.get("OPENASR_SORTFORMER_FIXTURES"), "local GGUFs required")
    def test_converted_tensors_match_source(self):
        directory = Path(os.environ["OPENASR_SORTFORMER_FIXTURES"])
        reference = gguf.GGUFReader(directory / "q8.gguf")
        shape = {t.name: t.shape.tolist() for t in reference.tensors}
        self.assertEqual(len(shape), 360)
        for quant in ("fp16", "q8_0"):
            with self.subTest(quant=quant), TemporaryDirectory(dir=directory) as tmp:
                source = directory / ("q8.gguf" if quant == "q8_0" else "bf16.gguf")
                out = Path(tmp) / "test.oasr"
                converter.convert(source, out, quant)
                tensors = {
                    converter.canonical_name(t.name): t
                    for t in gguf.GGUFReader(source).tensors
                }
                result = gguf.GGUFReader(out)
                self.assertEqual(result.fields["openasr.quantization"].contents(), quant)
                self.assertEqual({t.name: t.shape.tolist() for t in result.tensors}, shape)
                for t in result.tensors:
                    original = tensors[t.name]
                    if original.tensor_type == t.tensor_type:
                        expected = original.data
                    else:
                        expected = gguf.dequantize(original.data, original.tensor_type)
                        expected = expected.astype(t.data.dtype)
                    np.testing.assert_array_equal(t.data, expected, err_msg=t.name)


if __name__ == "__main__":
    unittest.main()
