"""Weight-free scope regressions for nested Rust modules."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from perf_gate_scope import build_verification_contract


class ScopeTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name)
        self.write("nn/causal_lm/kv_seed.rs", "pub struct Seed;")
        self.write("nn/causal_lm/driver.rs", "use super::{kv_seed::{Seed as S}};")
        self.write("nn/causal_lm/mod.rs", "pub(crate) use self::driver::run as decode;")
        self.write("models/qwen/runtime/decode.rs", "use crate::{nn::{causal_lm::decode}};")
        self.write("models/fastconformer/graph.rs", "pub struct Graph;")
        for family in ("parakeet_ctc", "canary", "parakeet_tdt"):
            self.write(f"models/{family}/pack/load.rs", "use crate::models::fastconformer::Graph;")
        for family in ("mimo_asr", "funasr_nano", "moss_transcribe_diarize", "firered_llm"):
            self.write(f"models/{family}/mod.rs", "use super::{qwen::{Decoder as D}};")

    def write(self, name, code):
        path = self.repo / "crates/openasr-core/src" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(code, encoding="utf-8")

    def scope(self, path):
        return build_verification_contract(["crates/openasr-core/src/" + path], repo=self.repo)

    def test_nested_reexport_protects_only_qwen_decoder_users(self):
        result = self.scope("nn/causal_lm/kv_seed.rs")
        self.assertEqual(result["cross_model_protection"]["models"], [
            "firered-llm", "funasr-nano", "mimo-asr", "moss-transcribe-diarize", "qwen3-asr-0.6b",
        ])

    def test_helper_and_private_leaf(self):
        result = self.scope("models/fastconformer/graph.rs")
        self.assertEqual(result["cross_model_protection"]["models"], [
            "canary", "parakeet-ctc-0.6b", "parakeet-tdt-0.6b-v3",
        ])
        leaf = self.scope("models/canary/pack/load.rs")
        self.assertEqual(leaf["target_models"], ["canary"])
        self.assertEqual(leaf["cross_model_protection"]["status"], "SKIPPED")

    def test_unresolved_or_global_callers_fail_closed(self):
        self.write("runtime/scheduler.rs", "use crate::nn::causal_lm::decode;")
        self.write("dispatch.rs", "crate::runtime::scheduler::schedule();")
        self.write("nn/orphan.rs", "pub fn unknown() {}")
        for path in ("runtime/scheduler.rs", "nn/orphan.rs", "nn/missing/leaf.rs",
                     "nn/causal_lm/kv_seed.rs", "models/missing/mod.rs"):
            with self.subTest(path=path):
                self.assertEqual(len(self.scope(path)["cross_model_protection"]["models"]), 8)

    def test_relative_alias_and_models_facade_reach_additional_consumers(self):
        self.write("models.rs", "pub(crate) use qwen::Decoder as SharedDecoder;")
        self.write("models/canary/runtime.rs", "use crate::nn as layers; use self::layers::causal_lm::decode;")
        self.write("models/parakeet_ctc/runtime.rs", "use crate::models::SharedDecoder;")
        result = self.scope("nn/causal_lm/kv_seed.rs")
        models = result["cross_model_protection"]["models"]
        self.assertIn("canary", models)
        self.assertIn("parakeet-ctc-0.6b", models)
        self.assertEqual(len(models), 7)

    def test_second_consumer_cannot_hide_behind_nested_alias(self):
        # A direct Qwen caller alone would yield a plausible but incomplete scope.
        self.write("pack/cache.rs", "pub use crate::nn::causal_lm::kv_seed::Seed;")
        self.write("models/canary/runtime/cache.rs", "use crate::{pack as packs}; use packs::cache::Seed;")
        result = self.scope("nn/causal_lm/kv_seed.rs")
        self.assertIn("canary", result["cross_model_protection"]["models"])
        self.assertEqual(len(result["cross_model_protection"]["models"]), 6)
