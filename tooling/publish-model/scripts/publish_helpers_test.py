#!/usr/bin/env python3
from __future__ import annotations

import unittest

from _catalog import (
    CATALOG,
    DEFAULT_CATALOG_MODEL_KIND,
    MODEL_FAMILY_CAPABILITIES,
    QUANT_METADATA,
    apply_catalog_series_defaults,
    languages_for_family,
    languages_for_model,
    load,
    load_catalog_series,
    validate_recognition_language_code,
)
from _file_loaders import load_toml


EXPECTED_CAPABILITY_PACKS = {
    "diarizen-large-s80-v2": "speaker-segmenter",
    "nemotron-3-diarization": "speaker-segmenter",
    "firered-punc": "punctuation-restorer",
    "pyannote-segmentation-3.0": "speaker-segmenter",
    "qwen3-forced-aligner-0.6b": "forced-aligner",
    "redimnet2-b6-cn": "speaker-embedder",
    "wespeaker-voxceleb-resnet152-lm": "speaker-embedder",
    "wespeaker-voxceleb-resnet221-lm": "speaker-embedder",
    "wespeaker-voxceleb-resnet293-lm": "speaker-embedder",
    "wespeaker-voxceleb-resnet34-lm": "speaker-embedder",
}
# Capability-pack feature per model: most existing packs serve
# speaker-diarization, but qwen3-forced-aligner-0.6b serves the distinct
# word-timestamps feature (see registry.rs CATALOG_FEATURE_WORD_TIMESTAMPS) and
# firered-punc serves the punctuation feature (CATALOG_FEATURE_PUNCTUATION).
EXPECTED_CAPABILITY_FEATURES = {
    "diarizen-large-s80-v2": "speaker-diarization",
    "nemotron-3-diarization": "speaker-diarization",
    "firered-punc": "punctuation",
    "pyannote-segmentation-3.0": "speaker-diarization",
    "qwen3-forced-aligner-0.6b": "word-timestamps",
    "redimnet2-b6-cn": "speaker-diarization",
    "wespeaker-voxceleb-resnet152-lm": "speaker-diarization",
    "wespeaker-voxceleb-resnet221-lm": "speaker-diarization",
    "wespeaker-voxceleb-resnet293-lm": "speaker-diarization",
    "wespeaker-voxceleb-resnet34-lm": "speaker-diarization",
}
EXPECTED_TRANSLATION_MODELS = {}


class PublishHelpersTest(unittest.TestCase):
    def test_quant_metadata_covers_every_catalog_quant(self) -> None:
        catalog = load()
        observed = sorted({quant for entry in catalog.values() for quant in entry["quants"]})

        for quant in observed:
            self.assertIn(quant, QUANT_METADATA)
            self.assertTrue(QUANT_METADATA[quant].cli_token)
            self.assertTrue(QUANT_METADATA[quant].suffix)
            self.assertTrue(QUANT_METADATA[quant].label)

        self.assertEqual(QUANT_METADATA["q8_0"].cli_token, "q8-0")
        self.assertEqual(QUANT_METADATA["q8_0"].suffix, "q8")
        self.assertEqual(QUANT_METADATA["q4_k"].cli_token, "q4-k")
        self.assertEqual(QUANT_METADATA["q4_k"].suffix, "q4")
        self.assertEqual(QUANT_METADATA["q4_k_m"].cli_token, "q4-k-m")
        self.assertEqual(QUANT_METADATA["q4_k_m"].suffix, "q4km")

    def test_every_catalog_model_resolves_a_language_mapping(self) -> None:
        catalog = load()

        for model, entry in sorted(catalog.items()):
            family = entry["family"]
            if family not in MODEL_FAMILY_CAPABILITIES:
                # Language-agnostic support packs (e.g. the speaker-diarization
                # embedder/segmenter) have no family-wide ASR language list;
                # each such model must then declare an explicit override.
                self.assertTrue(
                    entry.get("languages"),
                    f"model '{model}' (family '{family}') has neither a family "
                    "language mapping nor an explicit 'languages' override",
                )
            langs = languages_for_model({**entry, "id": model})
            self.assertIsInstance(langs, list)
            self.assertTrue(langs, f"model '{model}' has no languages")
            for code in langs:
                # Plain ISO 639-1/639-3 code, OR a registered dialect code
                # (zh-sichuan, ...) for a dialect-capable family. The validator
                # rejects a malformed/unregistered code and (via
                # languages_for_model) an unauthorized family enumerating one.
                validate_recognition_language_code(model, code)
            self.assertEqual(
                langs, sorted(set(langs)), f"model '{model}' languages must be sorted + de-duped"
            )

    def test_languages_for_model_prefers_explicit_override(self) -> None:
        # Language support is per-model: a model (e.g. a Whisper English-only
        # *.en checkpoint) may declare fewer languages than its family default.
        self.assertEqual(
            languages_for_model({"id": "whisper-tiny.en", "family": "whisper", "languages": ["en"]}),
            ["en"],
        )
        # Without an override the model inherits the family default.
        self.assertEqual(
            languages_for_model({"id": "whisper-small", "family": "whisper"}),
            languages_for_family("whisper"),
        )

    def test_catalog_path_points_to_models_toml(self) -> None:
        self.assertEqual(CATALOG.name, "models-core.toml")

    def test_catalog_kinds_and_capabilities_are_explicitly_resolved(self) -> None:
        source = load_toml(CATALOG)
        catalog = load()
        explicit_capability_packs = {
            model: entry["capability"]["role"]
            for model, entry in source.items()
            if entry.get("kind") == "capability-pack"
        }
        explicit_translation_models = {
            model: (entry["source_langs"], entry["target_langs"])
            for model, entry in source.items()
            if entry.get("kind") == "translation-model"
        }

        self.assertEqual(explicit_capability_packs, EXPECTED_CAPABILITY_PACKS)
        self.assertEqual(explicit_translation_models, EXPECTED_TRANSLATION_MODELS)

        for model, entry in sorted(catalog.items()):
            self.assertIn("kind", entry, model)
            if model in explicit_capability_packs:
                self.assertEqual(entry["kind"], "capability-pack")
                self.assertEqual(entry["capability"]["feature"], EXPECTED_CAPABILITY_FEATURES[model])
                self.assertEqual(entry["capability"]["role"], explicit_capability_packs[model])
            elif model in explicit_translation_models:
                self.assertEqual(entry["kind"], "translation-model")
                self.assertEqual(
                    (entry["source_langs"], entry["target_langs"]),
                    explicit_translation_models[model],
                )
                self.assertNotIn("capability", entry)
            else:
                self.assertEqual(entry["kind"], DEFAULT_CATALOG_MODEL_KIND)
                self.assertNotIn("capability", entry)

        explicit_non_default = set(explicit_capability_packs) | set(explicit_translation_models)
        for model in sorted(set(catalog) - explicit_non_default):
            self.assertNotIn("kind", source[model], f"{model} should exercise the default kind")

    def test_missing_kind_defaults_to_asr_model_without_family_inference(self) -> None:
        entry = {"family": "redimnet2"}

        apply_catalog_series_defaults("synthetic-redimnet", entry, {})

        self.assertEqual(entry["kind"], DEFAULT_CATALOG_MODEL_KIND)
        self.assertNotIn("capability", entry)

    def test_qwen_catalog_aliases_are_series_owned(self) -> None:
        catalog = load()
        series = load_catalog_series()

        self.assertEqual(catalog["qwen3-asr-0.6b"]["aliases"], ["qwen3", "qwen3-asr"])
        self.assertEqual(catalog["qwen3-asr-0.6b"]["pull_alias"], "qwen3")
        self.assertEqual(catalog["qwen3-asr-1.7b"]["aliases"], ["qwen3", "qwen3-asr"])
        self.assertEqual(catalog["qwen3-asr-1.7b"]["pull_alias"], "qwen3")
        self.assertIn("qwen-asr", series["qwen"]["aliases"])

    def test_xasr_catalog_aliases_are_series_owned(self) -> None:
        catalog = load()
        series = load_catalog_series()

        self.assertEqual(catalog["xasr-zh-en"]["aliases"], ["xasr", "x-asr"])
        self.assertEqual(catalog["xasr-zh-en"]["pull_alias"], "xasr")
        self.assertIn("xasr-zipformer", series["xasr-zipformer"]["aliases"])

    def test_cohere_v2_quant_tiers_keep_q8_recommended_and_q4_pull_alias(self) -> None:
        catalog = load()

        for model in ("cohere-transcribe-2.0", "cohere-transcribe-2.0-nano"):
            with self.subTest(model=model):
                self.assertEqual(catalog[model]["quants"], ["fp16", "q8_0", "q4_k"])
                self.assertEqual(catalog[model]["recommended_quant"], "q8_0")
                self.assertEqual(QUANT_METADATA[catalog[model]["quants"][-1]].suffix, "q4")


if __name__ == "__main__":
    unittest.main()
