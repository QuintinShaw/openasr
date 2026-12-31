#!/usr/bin/env python3
"""Tests for extract_omnilingual_llm_language_table.py.

Default tests use synthetic rows and need only the standard library. The
real-parquet test is opt-in: set OMNILINGUAL_LLM_LANGUAGE_PARQUET to the
local upstream languges_lookup_table.parquet and run with an interpreter
that has pyarrow (the parity/reference environment).
"""

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import extract_omnilingual_llm_language_table as E

REAL_PARQUET_SHA256 = (
    "1f5e1486c455a9ab6e492c0b187e538a5c3736e876e20e7417ae6678a034f5b8"
)


class OrderedLanguageCodesTest(unittest.TestCase):
    def test_sorts_by_index(self):
        rows = [
            {"lang": "eng_Latn", "index": 2},
            {"lang": "aaa_Latn", "index": 0},
            {"lang": "cmn_Hans", "index": 1},
        ]
        self.assertEqual(
            E.ordered_language_codes(rows),
            ["aaa_Latn", "cmn_Hans", "eng_Latn"],
        )

    def test_rejects_gap_and_duplicate_index(self):
        with self.assertRaisesRegex(ValueError, "contiguous"):
            E.ordered_language_codes(
                [{"lang": "a", "index": 0}, {"lang": "b", "index": 2}]
            )
        with self.assertRaisesRegex(ValueError, "contiguous"):
            E.ordered_language_codes(
                [{"lang": "a", "index": 0}, {"lang": "b", "index": 0}]
            )

    def test_rejects_negative_and_non_integer_index(self):
        with self.assertRaisesRegex(ValueError, "negative"):
            E.ordered_language_codes([{"lang": "a", "index": -1}])
        with self.assertRaisesRegex(ValueError, "non-integer"):
            E.ordered_language_codes([{"lang": "a", "index": "0"}])
        with self.assertRaisesRegex(ValueError, "non-integer"):
            E.ordered_language_codes([{"lang": "a", "index": True}])

    def test_rejects_duplicate_codes_case_insensitively(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            E.ordered_language_codes(
                [
                    {"lang": "eng_Latn", "index": 0},
                    {"lang": "ENG_latn", "index": 1},
                ]
            )

    def test_rejects_bad_code_and_empty_table(self):
        with self.assertRaisesRegex(ValueError, "table is empty"):
            E.ordered_language_codes([])
        with self.assertRaisesRegex(ValueError, "empty lang"):
            E.ordered_language_codes([{"lang": "", "index": 0}])
        with self.assertRaisesRegex(ValueError, "whitespace"):
            E.ordered_language_codes([{"lang": " eng_Latn", "index": 0}])
        with self.assertRaisesRegex(ValueError, "non-string"):
            E.ordered_language_codes([{"lang": 1, "index": 0}])
        with self.assertRaisesRegex(ValueError, "missing columns"):
            E.ordered_language_codes([{"lang": "a"}])

    def test_write_json_round_trips(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "language_codes.json"
            codes = ["aaa_Latn", "cmn_Hans", "eng_Latn"]
            E.write_language_codes_json(codes, path)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), codes)

    def test_extract_language_codes_uses_parquet_rows(self):
        rows = [
            {"lang": "eng_Latn", "index": 0},
            {"lang": "cmn_Hans", "index": 1},
        ]
        with mock.patch.object(E, "read_parquet_rows", return_value=rows):
            self.assertEqual(
                E.extract_language_codes("ignored.parquet"),
                ["eng_Latn", "cmn_Hans"],
            )


class RealParquetTest(unittest.TestCase):
    @unittest.skipUnless(
        os.environ.get("OMNILINGUAL_LLM_LANGUAGE_PARQUET"),
        "set OMNILINGUAL_LLM_LANGUAGE_PARQUET to the local lookup parquet",
    )
    def test_real_parquet_emits_verified_table(self):
        path = Path(os.environ["OMNILINGUAL_LLM_LANGUAGE_PARQUET"])
        data = path.read_bytes()
        self.assertEqual(len(data), 20504)
        self.assertEqual(hashlib.sha256(data).hexdigest(), REAL_PARQUET_SHA256)

        codes = E.extract_language_codes(path)
        self.assertEqual(len(codes), 1693)
        self.assertEqual(codes[0], "aae_Latn")
        self.assertEqual(codes[305], "cmn_Hans")
        self.assertEqual(codes[416], "eng_Latn")
        self.assertEqual(codes[1692], "zza_Latn")
        self.assertEqual(len({code.lower() for code in codes}), 1693)


if __name__ == "__main__":
    unittest.main()
