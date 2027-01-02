#!/usr/bin/env python3
"""Emit the OmniASR LLM written-v2 language codes in embedding-row order.

Reads the upstream language lookup parquet (columns `lang` and `index`),
validates that the indices are unique, non-negative, and contiguous from 0,
and writes a JSON array of language codes ordered by index. List position
`i` maps to language embedding row `i + 1`; row 0 is the fallback row.

Usage:
  extract_omnilingual_llm_language_table.py PARQUET OUTPUT.json

Requires pyarrow, which is available in the reference/parity environment.
"""

import argparse
import json
from pathlib import Path

EXPECTED_COLUMNS = ("lang", "index")


def ordered_language_codes(rows):
    """Validate lookup-table rows and return codes sorted by `index`."""
    if not isinstance(rows, list):
        raise ValueError("language lookup table rows must be a list")
    parsed = []
    for position, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"row {position} must be a mapping")
        missing = [column for column in EXPECTED_COLUMNS if column not in row]
        if missing:
            raise ValueError(f"row {position} is missing columns {missing}")
        code = row["lang"]
        index = row["index"]
        if not isinstance(code, str):
            raise ValueError(f"row {position} has a non-string lang value {code!r}")
        if not code:
            raise ValueError(f"row {position} has an empty lang value")
        if code != code.strip():
            raise ValueError(f"row {position} lang value {code!r} has whitespace")
        if not isinstance(index, int) or isinstance(index, bool):
            raise ValueError(f"row {position} has a non-integer index {index!r}")
        if index < 0:
            raise ValueError(f"row {position} has a negative index {index}")
        parsed.append((index, code))
    if not parsed:
        raise ValueError("language lookup table is empty")
    parsed.sort(key=lambda item: item[0])
    codes = []
    seen = {}
    for expected_index, (index, code) in enumerate(parsed):
        if index != expected_index:
            raise ValueError(
                "language lookup table indices must be contiguous from 0: "
                f"expected {expected_index}, got {index}"
            )
        normalized = code.lower()
        if normalized in seen:
            raise ValueError(
                f"duplicate language code {code!r} conflicts with {seen[normalized]!r}"
            )
        seen[normalized] = code
        codes.append(code)
    return codes


def read_parquet_rows(path):
    """Read the lookup parquet with pyarrow and return row dictionaries."""
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    missing = [column for column in EXPECTED_COLUMNS if column not in table.column_names]
    if missing:
        raise ValueError(f"language lookup parquet {path} is missing columns {missing}")
    return table.select(list(EXPECTED_COLUMNS)).to_pylist()


def extract_language_codes(parquet_path):
    """Read the parquet and return the validated codes in index order."""
    return ordered_language_codes(read_parquet_rows(parquet_path))


def write_language_codes_json(codes, output_path):
    """Write the codes as a deterministic JSON array with a trailing newline."""
    output = Path(output_path)
    output.write_text(json.dumps(codes, indent=2) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", help="Path to the upstream language lookup parquet")
    parser.add_argument("output", help="Path of the JSON array to write")
    args = parser.parse_args(argv)
    codes = extract_language_codes(args.parquet)
    write_language_codes_json(codes, args.output)
    print(f"wrote {len(codes)} language codes to {args.output}")


if __name__ == "__main__":
    main()
