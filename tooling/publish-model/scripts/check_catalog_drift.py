#!/usr/bin/env python3
"""CI-safe drift checks for OpenASR publish model metadata.

This intentionally avoids tmp/publish evidence. It verifies that the split
tooling/publish-model TOML source still agrees with committed registry cards
and with any already committed machine-catalog entries.
"""
from __future__ import annotations

import json
import re
import sys
import tomllib
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
sys.path.insert(0, str(SCRIPT_DIR))

from _catalog import (  # noqa: E402
    MODEL_FAMILY_CAPABILITIES,
    QUANT_METADATA,
    language_labels_wire,
    language_mode_for_model,
    languages_for_model,
    load as load_publish_catalog,
    punctuation_for_model,
    speaker_source_for_model,
    validate_all_card_prose_locales,
    word_timestamp_source_for_model,
)
from _manifest import prose_locales_block, read_prose  # noqa: E402

# Human-prose keyword each catalog `family` id is expected to be findable by
# (case-insensitive substring) in docs/FAQ.md's "What native model families run
# today?" answer and ACKNOWLEDGMENTS.md's Speech recognition list. Family ids
# are internal (e.g. "xasr-zipformer"); prose calls it "X-ASR (Zipformer)".
FAMILY_DOC_KEYWORDS = {
    "whisper": "whisper",
    "cohere": "cohere",
    "cohere-transcribe-v2": "cohere transcribe 2",
    "qwen": "qwen",
    "moonshine": "moonshine",
    "dolphin": "dolphin",
    "xasr-zipformer": "x-asr",
    "parakeet": "parakeet",
    "wav2vec2": "wav2vec2",
    "sensevoice": "sensevoice",
    "firered-aed": "firered",
    "firered2-llm": "fireredasr2-llm",
    "mimo-asr": "mimo",
    # FAQ/ACK prose uses hyphenated / spaced display names, not bare family ids.
    "funasr-nano": "fun-asr-nano",
    "granite-speech": "granite speech",
    "moss-transcribe-diarize": "moss-transcribe-diarize",
}

WORD_TO_NUMBER = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
}

# Matches phrasing like "eight model families" / "Eight native families" /
# "8 families" -- a number word (or digit), up to two intervening words, then
# "families". Deliberately loose: false negatives (a phrasing this misses)
# just mean the count isn't checked there, not a false failure.
FAMILY_COUNT_RE = re.compile(
    r"\b(" + "|".join(WORD_TO_NUMBER) + r"|\d+)\b(?:\s+\S+){0,2}\s+families\b",
    re.IGNORECASE,
)

# Docs checked for a stale "N families" literal against the actual family
# count (len(MODEL_FAMILY_CAPABILITIES), the generated Rust inventory SSOT).
FAMILY_COUNT_DOCS = ("README.md", "ARCHITECTURE.md", "docs/FAQ.md")


def load_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def load_toml(path: Path) -> dict:
    return tomllib.loads(path.read_text())


def expected_catalog_quant(registry_id: str, quant: str, recommended: str) -> dict:
    meta = QUANT_METADATA[quant]
    return {
        "quant": quant,
        "suffix": meta.suffix,
        "pull": f"{registry_id}:{meta.suffix}",
        "recommended": quant == recommended,
    }


def check_registry_card(model: str, entry: dict, errors: list[str]) -> None:
    registry_id = entry["registry_id"]
    path = REPO_ROOT / "model-registry" / "models" / f"{registry_id}.toml"
    if not path.exists():
        errors.append(f"{model}: missing registry card {path.relative_to(REPO_ROOT)}")
        return
    card = load_toml(path)
    expected = {
        "id": registry_id,
        "display_name": f"{entry['display_name']} (OpenASR pack)",
        "languages": languages_for_model(entry),
        "size": entry["size"],
        "license": entry["license_name"],
    }
    for key, value in expected.items():
        if card.get(key) != value:
            errors.append(f"{model}: registry {key} drifted: got {card.get(key)!r}, expected {value!r}")
    if card.get("family", registry_id) != registry_id:
        errors.append(
            f"{model}: registry family drifted: got {card.get('family')!r}, expected omitted or {registry_id!r}"
        )
    variant = card.get("variant", {})
    if variant.get("tag", "published") != "published":
        errors.append(
            f"{model}: registry variant.tag drifted: got {variant.get('tag')!r}, expected omitted or 'published'"
        )
    if variant.get("quantization") != entry["recommended_quant"]:
        errors.append(
            f"{model}: registry variant.quantization drifted: "
            f"got {variant.get('quantization')!r}, expected {entry['recommended_quant']!r}"
        )


def check_machine_catalog_entry(model: str, entry: dict, machine_model: dict, errors: list[str]) -> None:
    registry_id = entry["registry_id"]
    languages = languages_for_model(entry)
    expected_scalars = {
        "id": registry_id,
        "kind": entry["kind"],
        "display_name": entry["display_name"],
        "family": entry["family"],
        "pull_alias": entry["pull_alias"],
        "size": entry["size"],
        "languages": languages,
        "license": entry["license_name"],
        "license_url": entry["license_source"],
        "license_class": entry["license_class"],
        "hf_repo": entry["hf_repo"],
        "recommended_quant": entry["recommended_quant"],
        "pull_recommended": f"{registry_id}:{QUANT_METADATA[entry['recommended_quant']].suffix}",
    }
    # language_mode/language_default are omitted entirely (not just falsy) for
    # kinds language_mode_for_model() returns {} for; compare against None so a
    # spuriously-added field on those entries is still caught as drift.
    expected_language_mode = language_mode_for_model(entry, languages)
    expected_scalars["language_mode"] = expected_language_mode.get("language_mode")
    expected_scalars["language_default"] = expected_language_mode.get("language_default")
    # emits_punctuation is likewise omitted entirely (not just falsy) for kinds
    # punctuation_for_model() returns {} for; compare against None so a
    # spuriously-added field on those entries is still caught as drift.
    expected_scalars["emits_punctuation"] = punctuation_for_model(entry).get("emits_punctuation")
    expected_scalars["speaker_source"] = speaker_source_for_model(entry).get("speaker_source")
    expected_scalars["word_timestamp_source"] = word_timestamp_source_for_model(entry).get(
        "word_timestamp_source"
    )
    for key, value in expected_scalars.items():
        if machine_model.get(key) != value:
            errors.append(f"{model}: catalog {key} drifted: got {machine_model.get(key)!r}, expected {value!r}")
    if machine_model.get("aliases") != entry["aliases"]:
        errors.append(f"{model}: catalog aliases drifted")
    if machine_model.get("capability") != entry.get("capability"):
        errors.append(
            f"{model}: catalog capability drifted: got {machine_model.get('capability')!r}, "
            f"expected {entry.get('capability')!r}"
        )
    expected_sort_weight = entry.get("sort_weight", 0)
    if machine_model.get("sort_weight", 0) != expected_sort_weight:
        errors.append(
            f"{model}: catalog sort_weight drifted: got {machine_model.get('sort_weight', 0)!r}, "
            f"expected {expected_sort_weight!r}"
        )
    expected_recommended = entry.get("recommended") is True
    if (machine_model.get("recommended") is True) != expected_recommended:
        errors.append(
            f"{model}: catalog recommended drifted: got {machine_model.get('recommended')!r}, "
            f"expected {expected_recommended!r}"
        )
    expected_prose_locales = prose_locales_block(model, read_prose(model))
    if machine_model.get("prose_locales") != expected_prose_locales:
        errors.append(
            f"{model}: catalog prose_locales drifted from cards/{model}.toml "
            "(re-run regenerate_all.sh to pick up card changes)"
        )
    for key in (
        "experimental",
        "source_langs",
        "target_langs",
        "upstream_base_repo",
        "upstream_base_revision",
        "upstream_gguf_repo",
        "upstream_gguf_revision",
        "license_files",
        "upstream_release_date",
    ):
        if key in entry and machine_model.get(key) != entry[key]:
            errors.append(
                f"{model}: catalog {key} drifted: got {machine_model.get(key)!r}, "
                f"expected {entry[key]!r}"
            )
    quants = machine_model.get("quants")
    if not isinstance(quants, list):
        errors.append(f"{model}: catalog quants is not a list")
        return
    observed = {
        quant.get("quant"): {
            "quant": quant.get("quant"),
            "suffix": quant.get("suffix"),
            "pull": quant.get("pull"),
            "recommended": quant.get("recommended"),
        }
        for quant in quants
        if isinstance(quant, dict)
    }
    expected = {
        quant: expected_catalog_quant(registry_id, quant, entry["recommended_quant"])
        for quant in entry["quants"]
    }
    if observed != expected:
        errors.append(f"{model}: catalog quants drifted: got {observed!r}, expected {expected!r}")


def extract_section(text: str, start: str, end_markers: tuple[str, ...]) -> str:
    """Return the text between `start` (exclusive) and the first of
    `end_markers` that appears after it (or end of file)."""
    index = text.find(start)
    if index < 0:
        raise KeyError(f"section marker not found: {start!r}")
    rest = text[index + len(start) :]
    end = len(rest)
    for marker in end_markers:
        found = rest.find(marker)
        if found != -1:
            end = min(end, found)
    return rest[:end]


def check_family_count_strings(errors: list[str]) -> None:
    """A doc claiming e.g. "eight families" must agree with the catalog's own
    generated Rust inventory SSOT (MODEL_FAMILY_CAPABILITIES). Prevents the prose count silently
    going stale when a family is added or removed.
    """
    expected = len(MODEL_FAMILY_CAPABILITIES)
    for relative in FAMILY_COUNT_DOCS:
        path = REPO_ROOT / relative
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        for match in FAMILY_COUNT_RE.finditer(text):
            token = match.group(1).lower()
            found = WORD_TO_NUMBER.get(token, None)
            if found is None:
                found = int(token)
            if found != expected:
                errors.append(
                    f"{relative}: family count phrase {match.group(0)!r} says {found}, "
                    f"but the model-family inventory has {expected} families"
                )


FAQ_FAMILY_SECTION_HEADING = "## What native model families run today?"


def check_public_family_docs(machine_catalog: dict, errors: list[str]) -> None:
    """Every publicly listed ASR family must be named in docs/FAQ.md's "What
    native model families run today?" answer and ACKNOWLEDGMENTS.md's Speech
    recognition list, so a newly published public model can't silently ship
    without user-facing docs.

    This used to check README.md's per-family "Model support" table, but the
    818b1fe bilingual rewrite intentionally replaced that table with prose
    (README.md is no longer a per-family enumeration surface -- see
    docs/DOCS_INDEX.md). docs/FAQ.md's family-list answer is the surviving
    user-facing doc that enumerates every native family by name, so the gate
    now targets that instead of re-adding the table the rewrite removed.
    """
    faq_path = REPO_ROOT / "docs" / "FAQ.md"
    ack_path = REPO_ROOT / "ACKNOWLEDGMENTS.md"
    if not faq_path.exists() or not ack_path.exists():
        return

    faq_section = extract_section(
        faq_path.read_text(encoding="utf-8"), FAQ_FAMILY_SECTION_HEADING, ("\n## ",)
    ).lower()
    ack_section = extract_section(
        ack_path.read_text(encoding="utf-8"), "**Speech recognition**", ("\n**", "\n## ")
    ).lower()

    public_families = sorted(
        {
            model.get("family")
            for model in machine_catalog.get("models", [])
            if isinstance(model, dict)
            and model.get("public") is True
            and model.get("kind", "asr-model") == "asr-model"
        }
    )
    for family in public_families:
        if not family:
            continue
        keyword = FAMILY_DOC_KEYWORDS.get(family, family).lower()
        if keyword not in faq_section:
            errors.append(
                f"family '{family}' (public model) missing from docs/FAQ.md's "
                f"\"{FAQ_FAMILY_SECTION_HEADING.lstrip('# ')}\" answer "
                f"(expected to find {keyword!r})"
            )
        if keyword not in ack_section:
            errors.append(
                f"family '{family}' (public model) missing from ACKNOWLEDGMENTS.md's Speech "
                f"recognition list (expected to find {keyword!r})"
            )


def main(argv: list[str]) -> int:
    publish_catalog = load_publish_catalog()
    selected = argv or sorted(publish_catalog)
    unknown = sorted(set(selected) - set(publish_catalog))
    if unknown:
        raise SystemExit(f"unknown model(s): {', '.join(unknown)}")

    machine_catalog = load_json(REPO_ROOT / "model-registry" / "catalog.json")
    machine_by_id = {
        model.get("id"): model
        for model in machine_catalog.get("models", [])
        if isinstance(model, dict)
    }
    errors: list[str] = []
    skipped: list[str] = []

    translated_cards: list[str] = []
    try:
        translated_cards = validate_all_card_prose_locales()
    except KeyError as error:
        errors.append(str(error))

    # The signed catalog's top-level language/dialect label map is generated
    # data (source = _catalog.LANGUAGE_DISPLAY_LABELS, itself pinned to Rust's
    # language_display_label by a drift test). A hand-edit or a stale map that
    # no longer matches the Python source fails the drift gate loudly. Only
    # checked once a language_labels map exists so a label-less catalog is fine.
    expected_language_labels = language_labels_wire()
    actual_language_labels = machine_catalog.get("language_labels")
    if actual_language_labels is not None and actual_language_labels != expected_language_labels:
        errors.append(
            "catalog language_labels drifted from _catalog.LANGUAGE_DISPLAY_LABELS "
            "(re-run: _catalog.py write-language-labels model-registry/catalog.json)"
        )

    check_family_count_strings(errors)
    check_public_family_docs(machine_catalog, errors)

    for model in selected:
        entry = publish_catalog[model]
        machine_model = machine_by_id.get(entry["registry_id"])
        if machine_model is not None:
            check_registry_card(model, entry, errors)
            check_machine_catalog_entry(model, entry, machine_model, errors)
        else:
            skipped.append(f"{model} (registry_id={entry['registry_id']})")

    for skip in skipped:
        # A source model with no catalog.json entry is not necessarily an error
        # (staged-publish lag is legitimate), but it must be visible so a dropped
        # or mistyped entry does not pass silently.
        print(
            f"warning: {skip} has no catalog.json entry; drift not checked",
            file=sys.stderr,
        )

    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 1
    print(f"catalog drift check passed for {len(selected)} model(s)")
    print(f"prose_locales check passed for {len(translated_cards)} model(s): {', '.join(translated_cards)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
