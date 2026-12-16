from __future__ import annotations

import copy
import hashlib
import importlib.util
import itertools
import json
import math
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PATH = Path(__file__).with_name("gpu_correctness_gate.py")
SPEC = importlib.util.spec_from_file_location("gpu_correctness_gate", PATH)
assert SPEC and SPEC.loader
GATE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GATE)


def actual_device(provider: str, device: str) -> dict:
    return {
        "type": "cpu" if provider == "cpu" else "gpu",
        "name": device,
        "description": f"test {provider} device",
        "provider_device_id": f"{provider}:0",
        "pci_vendor_id": None,
    }


def parser_test_cell(provider: str) -> dict:
    targets = {
        "cpu": "cpu_local",
        "cuda": "sm_75",
        "hip": "gfx1100",
        "vulkan": "vk_caps_00001002_0000744c_0123456789abcdef0123456789abcdef",
    }
    return {
        "provider": provider,
        "device_target": targets[provider],
        "backend_id": f"{provider}-parser-test",
        "artifact_fingerprint": "a" * 64,
        "graph_mode": "fresh_graph",
    }


def trace_run_id(provider: str, _device: str, mode: str) -> str:
    cell = parser_test_cell(provider)
    return GpuCorrectnessGateTests.trace_run_id(cell, mode, provider)


def trace_process_nonce(provider: str, _device: str) -> str:
    cell = parser_test_cell(provider)
    return GpuCorrectnessGateTests.trace_process_nonce(cell, provider)


def trace_content(
    provider: str, device: str, mode: str, *, include_top_k: bool = True
) -> str:
    cell = parser_test_cell(provider)
    header = {
        "schema": GATE.TOKEN_TRACE_SCHEMA,
        "event": "header",
        "run_id": trace_run_id(provider, device, mode),
        "process_nonce": trace_process_nonce(provider, device),
        "process_id": 4242,
        "mode": mode,
        "graph_mode": cell["graph_mode"],
        "provider": provider,
        "device_target": cell["device_target"],
        "backend_id": cell["backend_id"],
        "driver_version": "12.7.0",
        "artifact_fingerprint": cell["artifact_fingerprint"],
        "device": device,
        "actual_provider": provider,
        "actual_stable_device_id": device,
        "actual_device": actual_device(provider, device),
    }
    route = {
        "schema": "openasr.ggml-graph-lifecycle.v1",
        "provider": provider,
        "device": device,
        "graph_instance": 1,
        "graph_generation": 2,
    }
    lifecycle = [
        {**route, "sequence": 1, "event": "created", "scheduler_enabled": False},
        {**route, "sequence": 2, "event": "prepared", "prepare_generation": 3},
        {
            **route,
            "sequence": 3,
            "event": "input_write",
            "input_generation": 4,
            "bytes": 16,
        },
        {
            **route,
            "sequence": 4,
            "event": "compute_started",
            "compute_sequence": 1,
            "prepare_generation": 3,
            "input_generation_consumed": 4,
        },
        {
            **route,
            "sequence": 5,
            "event": "compute_completed",
            "compute_sequence": 1,
            "output_generation": 5,
        },
        {
            **route,
            "sequence": 6,
            "event": "output_read",
            "compute_sequence": 1,
            "output_generation_consumed": 5,
            "bytes": 36,
        },
    ]
    compute_sequence = 1
    output_generation = 5
    if provider == "hip":
        lifecycle[3:] = [
            {"schema": "openasr.ggml-graph-lifecycle.v1", "sequence": 4, "provider": provider, "device": device, "graph_instance": 1, "graph_generation": 2, "event": "capture_state_observed", "phase": "before_compute", "capture_supported": True, "graph_tracked": False, "executable_present": False},
            {"schema": "openasr.ggml-graph-lifecycle.v1", "sequence": 5, "provider": provider, "device": device, "graph_instance": 1, "graph_generation": 2, "event": "compute_started", "compute_sequence": 1, "prepare_generation": 3, "input_generation_consumed": 4},
            {"schema": "openasr.ggml-graph-lifecycle.v1", "sequence": 6, "provider": provider, "device": device, "graph_instance": 1, "graph_generation": 2, "event": "capture_state_observed", "phase": "after_compute", "capture_supported": True, "graph_tracked": True, "capture_enabled": True, "executable_present": True},
            {"schema": "openasr.ggml-graph-lifecycle.v1", "sequence": 7, "provider": provider, "device": device, "graph_instance": 1, "graph_generation": 2, "event": "capture_executable_created", "capture_executable_generation": 10, "change": "instantiated"},
            {"schema": "openasr.ggml-graph-lifecycle.v1", "sequence": 8, "provider": provider, "device": device, "graph_instance": 1, "graph_generation": 2, "event": "compute_completed", "compute_sequence": 1, "output_generation": 5},
            {"schema": "openasr.ggml-graph-lifecycle.v1", "sequence": 9, "provider": provider, "device": device, "graph_instance": 1, "graph_generation": 2, "event": "output_read", "compute_sequence": 1, "output_generation_consumed": 5, "bytes": 36},
            {"schema": "openasr.ggml-graph-lifecycle.v1", "sequence": 10, "provider": provider, "device": device, "graph_instance": 1, "graph_generation": 2, "event": "input_write", "input_generation": 6, "bytes": 16},
            {"schema": "openasr.ggml-graph-lifecycle.v1", "sequence": 11, "provider": provider, "device": device, "graph_instance": 1, "graph_generation": 2, "event": "capture_state_observed", "phase": "before_compute", "capture_supported": True, "graph_tracked": True, "capture_enabled": True, "executable_present": True},
            {"schema": "openasr.ggml-graph-lifecycle.v1", "sequence": 12, "provider": provider, "device": device, "graph_instance": 1, "graph_generation": 2, "event": "compute_started", "compute_sequence": 2, "prepare_generation": 3, "input_generation_consumed": 6, "capture_executable_generation": 10},
            {"schema": "openasr.ggml-graph-lifecycle.v1", "sequence": 13, "provider": provider, "device": device, "graph_instance": 1, "graph_generation": 2, "event": "capture_state_observed", "phase": "after_compute", "capture_supported": True, "graph_tracked": True, "capture_enabled": True, "executable_present": True},
            {"schema": "openasr.ggml-graph-lifecycle.v1", "sequence": 14, "provider": provider, "device": device, "graph_instance": 1, "graph_generation": 2, "event": "compute_completed", "compute_sequence": 2, "output_generation": 7},
            {"schema": "openasr.ggml-graph-lifecycle.v1", "sequence": 15, "provider": provider, "device": device, "graph_instance": 1, "graph_generation": 2, "event": "output_read", "compute_sequence": 2, "output_generation_consumed": 7, "bytes": 36},
        ]
        compute_sequence = 2
        output_generation = 7
    compute = {
        "graph_instance": 1,
        "graph_generation": 2,
        "compute_sequence": compute_sequence,
        "output_generation": output_generation,
        "output_index": 0,
        "output_count": 1,
    }
    events = [
        header,
        *lifecycle,
        {
            "schema": GATE.TOKEN_TRACE_SCHEMA,
            "event": "token",
            "step_index": 0,
            "token_id": 7,
            "is_eot": 0,
            "compute": compute,
        },
    ]
    if include_top_k:
        events.append(
            {
                "schema": GATE.TOKEN_TRACE_SCHEMA,
                "event": "top_k",
                "step_index": 0,
                "items": [
                    {"token_id": 7, "value": 1.25},
                    {"token_id": 8, "value": 0.75},
                ],
                "top1_top2_margin": 0.5,
                "compute": compute,
            }
        )
    return "".join(json.dumps(event) + "\n" for event in events)


def logits_content(provider: str, device: str, mode: str) -> str:
    cell = parser_test_cell(provider)
    values = [-2.0] * 9
    values[7] = 1.25
    values[8] = 0.75
    events = [
        {
            "schema": GATE.FULL_LOGITS_TRACE_SCHEMA,
            "event": "header",
            "run_id": trace_run_id(provider, device, mode),
            "process_nonce": trace_process_nonce(provider, device),
            "process_id": 4242,
            "mode": mode,
            "graph_mode": cell["graph_mode"],
            "provider": provider,
            "device_target": cell["device_target"],
            "backend_id": cell["backend_id"],
            "driver_version": "12.7.0",
            "artifact_fingerprint": cell["artifact_fingerprint"],
            "device": device,
            "actual_provider": provider,
            "actual_stable_device_id": device,
            "actual_device": actual_device(provider, device),
            "dtype": "f32",
            "encoding": "json_numbers",
            "step_count": 1,
        },
        {
            "schema": GATE.FULL_LOGITS_TRACE_SCHEMA,
            "event": "logits",
            "step_index": 0,
            "compute": {
                "graph_instance": 1,
                "graph_generation": 2,
                "compute_sequence": 2 if provider == "hip" else 1,
                "output_generation": 7 if provider == "hip" else 5,
                "output_index": 0,
                "output_count": 1,
            },
            "vocab_size": len(values),
            "values": values,
        },
    ]
    return "".join(json.dumps(event) + "\n" for event in events)


class GpuCorrectnessGateTests(unittest.TestCase):
    def test_dolphin_two_frame_replay_handles_repeat_and_blank(self) -> None:
        # Enumerate all frame paths independently of the prefix-beam algorithm.
        rows = []
        for scale in (0.1, 0.07):
            raw = [-scale * n for n in range(10)]
            total = math.log(sum(math.exp(x) for x in raw))
            rows.append([GATE._finite_f32(x - total) for x in raw])
        events = []
        totals = {}
        for count in (1, 2):
            totals = {}
            for path in itertools.product(range(10), repeat=count):
                prefix, previous = [], None
                for token in path:
                    if token != 0 and token != previous:
                        prefix.append(token)
                    previous = token
                key = tuple(prefix)
                totals[key] = totals.get(key, 0.0) + math.exp(sum(rows[i][t] for i, t in enumerate(path)))
            ranked = sorted(totals, key=lambda key: (-totals[key], key))[:10]
            encoded = json.dumps([list(key) for key in ranked], separators=(",", ":")).encode()
            events.append({"shortlist": list(range(10)), "survivors_sha256": hashlib.sha256(encoded).hexdigest()})
        # The second frame expands only the first frame's surviving top-10,
        # which contains every candidate here, so exhaustive enumeration is exact.
        hypotheses = [{"token_ids": list(key), "ctc_score": GATE._finite_f32(math.log(totals[key])),
                       "attention_score": -float(i), "combined_score": -float(i)}
                      for i, key in enumerate(ranked)]
        proof = {"schema": GATE.TOKEN_TRACE_SCHEMA, "event": "dolphin_ctc_beam_v1", "beam_size": 10,
                 "blank_token_id": 0, "vocab_size": 10, "prompt_token_ids": [1, 2, 3, 4, 5],
                 "eos_token_id": 6, "frames": events, "hypotheses": hypotheses,
                 "best_token_ids": hypotheses[0]["token_ids"]}
        trace = {"steps": [0, 1], "tokens": {i: {"compute": (1, 2, 1, 5, i, 2)} for i in range(2)},
                 "dolphin_beam": proof}
        logits = {"vocab_size": 10, "rows": {i: {"values": rows[i]} for i in range(2)}}
        GATE._verify_ctc_beam("dolphin", trace, logits, copy.deepcopy(trace))

    def test_dolphin_named_beam_replays_and_rejects_equal_top1_shortlist_drift(self) -> None:
        raw = [-0.1 * n for n in range(11)]
        total = math.log(sum(math.exp(x) for x in raw))
        values = [GATE._finite_f32(x - total) for x in raw]
        prefixes = [[]] + [[n] for n in range(1, 10)]
        digest = hashlib.sha256(json.dumps(prefixes, separators=(",", ":")).encode()).hexdigest()
        proof = {
            "schema": GATE.TOKEN_TRACE_SCHEMA, "event": "dolphin_ctc_beam_v1",
            "beam_size": 10, "blank_token_id": 0, "vocab_size": 11,
            "prompt_token_ids": [1, 2, 3, 4, 5], "eos_token_id": 6,
            "frames": [{"shortlist": list(range(10)), "survivors_sha256": digest}],
            "hypotheses": [
                {"token_ids": prefix, "ctc_score": values[index],
                 "attention_score": -float(index), "combined_score": -float(index)}
                for index, prefix in enumerate(prefixes)
            ],
            "best_token_ids": [],
        }
        gpu = {"steps": [0], "tokens": {0: {"compute": (1, 2, 1, 5, 0, 1)}}, "dolphin_beam": proof}
        cpu = copy.deepcopy(gpu)
        logits = {"vocab_size": 11, "rows": {0: {"values": values}}}
        GATE._verify_ctc_beam("dolphin", gpu, logits, cpu)
        # The same greedy top-1 and transcript are insufficient if a lower
        # shortlist candidate differs, even though the winner still matches.
        altered = copy.deepcopy(cpu)
        altered["dolphin_beam"]["frames"][0]["shortlist"][-1] = 10
        with self.assertRaisesRegex(GATE.MatrixError, "shortlist or surviving beam differs"):
            GATE._verify_ctc_beam("dolphin", gpu, logits, altered)
        altered = copy.deepcopy(cpu)
        altered["dolphin_beam"]["hypotheses"][0]["attention_score"] = -100.0
        altered["dolphin_beam"]["hypotheses"][0]["combined_score"] = -100.0
        altered["dolphin_beam"]["hypotheses"].append(altered["dolphin_beam"]["hypotheses"].pop(0))
        altered["dolphin_beam"]["best_token_ids"] = [1]
        with self.assertRaisesRegex(GATE.MatrixError, "attention winner differs"):
            GATE._verify_ctc_beam("dolphin", gpu, logits, altered)
        altered = copy.deepcopy(gpu)
        altered["tokens"][0]["compute"] = (1, 2, 1, 5, 0, 2)
        with self.assertRaisesRegex(GATE.MatrixError, "contiguous CTC output"):
            GATE._verify_ctc_beam("dolphin", altered, logits, cpu)
        altered = copy.deepcopy(gpu)
        altered["dolphin_beam"]["frames"][0]["survivors_sha256"] = "0" * 64
        with self.assertRaisesRegex(GATE.MatrixError, "survivor beam digest"):
            GATE._verify_ctc_beam("dolphin", altered, logits, cpu)
        altered = copy.deepcopy(gpu)
        altered["dolphin_beam"]["frames"][0]["shortlist"][-1] = 10
        with self.assertRaisesRegex(GATE.MatrixError, "not a top-10 set"):
            GATE._verify_ctc_beam("dolphin", altered, logits, cpu)
        altered = copy.deepcopy(gpu)
        altered["dolphin_beam"]["hypotheses"][1]["ctc_score"] = -7.0
        with self.assertRaisesRegex(GATE.MatrixError, "CTC score does not replay"):
            GATE._verify_ctc_beam("dolphin", altered, logits, cpu)
        altered = copy.deepcopy(gpu)
        altered["dolphin_beam"]["hypotheses"][1]["combined_score"] = -7.0
        with self.assertRaisesRegex(GATE.MatrixError, "ctc_weight=0"):
            GATE._verify_ctc_beam("dolphin", altered, logits, cpu)
        with self.assertRaisesRegex(GATE.MatrixError, "forbidden for other families"):
            GATE._verify_ctc_beam("qwen", gpu, logits, cpu)
        with self.assertRaisesRegex(GATE.MatrixError, "proof is missing or malformed"):
            GATE._verify_ctc_beam("dolphin", {**gpu, "dolphin_beam": None}, logits, cpu)
        # An equal-scoring cutoff permits different legal top-10 orderings,
        # but still requires the same set and identical surviving prefixes.
        tied = copy.deepcopy(gpu)
        tied_proof = tied["dolphin_beam"]
        tied_proof["frames"][0]["shortlist"] = list(reversed(range(10)))
        tied_value = GATE._finite_f32(-math.log(11))
        for hyp in tied_proof["hypotheses"]:
            hyp["ctc_score"] = tied_value
        tied_logits = {"vocab_size": 11, "rows": {0: {"values": [tied_value] * 11}}}
        tied_cpu = copy.deepcopy(tied)
        tied_cpu["dolphin_beam"]["frames"][0]["shortlist"] = list(range(10))
        GATE._verify_ctc_beam("dolphin", tied, tied_logits, tied_cpu)

    def test_dolphin_named_trace_event_is_unique_and_follows_frames(self) -> None:
        lines = [json.loads(line) for line in trace_content("cuda", "CUDA0", "cold").splitlines()]
        event = {"schema": GATE.TOKEN_TRACE_SCHEMA, "event": "dolphin_ctc_beam_v1"}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "trace.jsonl"
            def write(events: list[dict]) -> None:
                path.write_text("\n".join(map(json.dumps, events)) + "\n")
            write(lines + [event])
            self.assertEqual(GATE.parse_trace_artifact(path)["dolphin_beam"], event)
            write(lines + [event, event])
            with self.assertRaisesRegex(GATE.MatrixError, "multiple Dolphin beam"):
                GATE.parse_trace_artifact(path)
            write(lines[:-2] + [event] + lines[-2:])
            with self.assertRaisesRegex(GATE.MatrixError, "precedes CTC frame"):
                GATE.parse_trace_artifact(path)

    def test_qualification_replay_cli_requires_attestation(self) -> None:
        completed = subprocess.run(
            [sys.executable, str(PATH), "qualify-catalog", "--manifest", "matrix.json",
             "--inventory", "inventory.json", "--catalog", "catalog.json",
             "--backend-catalog", "backends.json", "--backend-id", "test",
             "--entry", "entry.json", "--hardware-evidence", "hardware.json",
             "--hardware-raw-audit", "audit.json", "--out", "out.json",
             "--receipt", "receipt.json"],
            capture_output=True, text=True, check=False,
        )
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("qualification replay requires attested correctness evidence", completed.stderr)

    def test_transducer_ties_match_shipped_last_max_selection(self) -> None:
        for family in ("xasr-zipformer", "parakeet-tdt"):
            self.assertEqual(GATE._tie_policy(family), "last_maximum")
        self.assertEqual(GATE._tie_policy("whisper"), "first_maximum")

    def test_transducer_oracle_matches_finite_rust_total_order(self) -> None:
        row = [0.0, -0.0, 0.0, -0.0, -2.0, -2.0]
        self.assertEqual(GATE._logit_order(row, "last_maximum"), [2, 0, 3, 1, 5, 4])
        self.assertEqual(GATE._logit_order(row, "first_maximum"), [0, 1, 2, 3, 4, 5])

    def setUp(self) -> None:
        self.inventory = {
            "schema": "openasr.model-family-inventory.v1",
            "families": [
                {
                    "catalog_family_id": "qwen",
                    "execution": {
                        "execution_capabilities": {
                            "cpu": True,
                            "providers": [
                                {"provider": "cuda", "full_device": True, "hybrid": False},
                                {"provider": "metal", "full_device": True, "hybrid": False},
                                {"provider": "hip", "full_device": True, "hybrid": False},
                                {"provider": "vulkan", "full_device": True, "hybrid": False},
                            ],
                        }
                    },
                    "optimization": {"auto_gpu_policy": "all-backends"},
                    "topology": {
                        "decode_driver": "shared-seq2seq-greedy",
                        "decoder_state": "causal-self-attention-kv",
                        "block_stack": "shared",
                    },
                    "quantization": {"tensor_classification": "semantic-roles-v1"},
                }
            ],
        }
        # Synthetic fixtures explicitly declare their planner policy; real
        # inventory is generated by Rust and tested separately.
        for provider in self.inventory["families"][0]["execution"]["execution_capabilities"]["providers"]:
            provider["decode_reuse_policy"] = {
                "graph_mode": "fresh_graph", "capability_evidence_revision": 1
            }
        self.catalog = {
            "models": [
                {
                    "id": "qwen3-asr-0.6b",
                    "family": "qwen",
                    "kind": "asr-model",
                    "public": True,
                    "recommended_quant": "q8_0",
                    "quants": [{"quant": "q8_0"}, {"quant": "q4_k"}],
                }
            ]
        }
        self.backends = {"backends": [self.backend("cuda", "sm_75", "5")]}
        self.source_digests = {
            "architecture_inventory_sha256": "1" * 64,
            "model_catalog_sha256": "2" * 64,
            "backend_catalog_sha256": "3" * 64,
        }
        self.candidate = {
            "release_subject": "v0.1.36-test",
            "release_version": "0.1.36",
            "core_commit": "0123456789abcdef0123456789abcdef01234567",
            "binary_sha256": "4" * 64,
        }

    @staticmethod
    def backend(provider: str, target: str, sha_char: str) -> dict:
        value = {
            "id": f"{provider}-test-{target}",
            "vendor": provider,
            "version": "0.1.36",
            "targets": [] if provider == "vulkan" else [target],
            "host_abi": {"fingerprint": "8" * 64},
            "files": [
                {
                    "filename": f"ggml-{provider}-{target}.dll",
                    "role": "plugin",
                    "sha256": sha_char * 64,
                    "size_bytes": 10,
                }
            ],
        }
        if provider != "vulkan":
            value["min_driver_api"] = "12.0.0"
        return value

    def project(self, *, vulkan_targets: dict[str, str] | None = None) -> dict:
        return GATE.project_matrix(
            self.inventory,
            self.catalog,
            self.backends,
            source_digests=self.source_digests,
            candidate=self.candidate,
            vulkan_targets=vulkan_targets,
        )

    def test_projection_rejects_cross_provider_or_malformed_targets(self) -> None:
        for provider, target in (
            ("cuda", "gfx1100"),
            ("cuda", "sm_gfx1100"),
            ("hip", "sm_86"),
            ("hip", "gfx_sm86"),
        ):
            with self.subTest(provider=provider, target=target):
                self.backends = {"backends": [self.backend(provider, target, "5")]}
                with self.assertRaisesRegex(GATE.MatrixError, "non-canonical"):
                    self.project()

    @staticmethod
    def trace_label(cell: dict, mode: str, kind: str) -> str:
        return (
            f"{kind}-{cell['family']}-{cell['model_id']}-{cell['quant']}-"
            f"{cell['provider']}-{cell['device_target']}-{cell['backend_id']}-{mode}.jsonl"
        )

    @staticmethod
    def trace_run_id(cell: dict, mode: str, provider: str | None = None) -> str:
        identity = ":".join(
            (
                provider or cell["provider"],
                cell["device_target"],
                cell["backend_id"],
                mode,
            )
        )
        return hashlib.sha256(identity.encode()).hexdigest()[:32]

    @staticmethod
    def trace_process_nonce(cell: dict, provider: str | None = None) -> str:
        identity = ":".join(
            (
                provider or cell["provider"],
                cell["device_target"],
                cell["backend_id"],
                "process",
            )
        )
        return hashlib.sha256(identity.encode()).hexdigest()[:32]

    @staticmethod
    def trace_content(
        cell: dict,
        mode: str,
        *,
        provider: str | None = None,
        device_target: str | None = None,
        backend_id: str | None = None,
        artifact_fingerprint: str | None = None,
        include_top_k: bool = True,
    ) -> str:
        observed_provider = provider or cell["provider"]
        device = f"test-{observed_provider}"
        compute = {
            "graph_instance": 1,
            "graph_generation": 1,
            "compute_sequence": 1,
            "output_generation": 1,
            "output_index": 0,
            "output_count": 1,
        }
        route = {
            "schema": "openasr.ggml-graph-lifecycle.v1",
            "provider": observed_provider,
            "device": device,
            "graph_instance": 1,
            "graph_generation": 1,
        }
        events = [
            {
                "schema": "openasr.gpu-correctness-trace.v1",
                "event": "header",
                "run_id": GpuCorrectnessGateTests.trace_run_id(
                    cell, mode, observed_provider
                ),
                "process_nonce": GpuCorrectnessGateTests.trace_process_nonce(
                    cell, observed_provider
                ),
                "process_id": 4242,
                "mode": mode,
                "graph_mode": cell["graph_mode"],
                "provider": observed_provider,
                "device_target": device_target or cell["device_target"],
                "backend_id": backend_id or cell["backend_id"],
                "driver_version": "12.7.0",
                "artifact_fingerprint": artifact_fingerprint
                or cell["artifact_fingerprint"],
                "device": device,
                "actual_provider": observed_provider,
                "actual_stable_device_id": device,
                "actual_device": actual_device(observed_provider, device),
            },
            {**route, "event": "created", "sequence": 1, "scheduler_enabled": False},
            {**route, "event": "prepared", "sequence": 2, "prepare_generation": 1},
            {
                **route,
                "event": "input_write",
                "sequence": 3,
                "input_generation": 1,
                "bytes": 8,
            },
            {
                **route,
                "event": "compute_started",
                "sequence": 4,
                "compute_sequence": 1,
                "prepare_generation": 1,
                "input_generation_consumed": 1,
                "capture_executable_generation": None,
            },
            {
                **route,
                "event": "compute_completed",
                "sequence": 5,
                "compute_sequence": 1,
                "output_generation": 1,
            },
            {
                **route,
                "event": "output_read",
                "sequence": 6,
                "compute_sequence": 1,
                "output_generation_consumed": 1,
                "bytes": 36,
            },
            {
                "schema": "openasr.gpu-correctness-trace.v1",
                "event": "token",
                "step_index": 0,
                "token_id": 7,
                "is_eot": 0,
                "compute": compute,
            },
        ]
        if observed_provider == "hip":
            events[4]["sequence"] = 6
            events[4]["capture_executable_generation"] = 10
            events[5]["sequence"] = 7
            events[6]["sequence"] = 8
            events.insert(
                4,
                {
                    **route,
                    "event": "capture_state_observed",
                    "sequence": 4,
                    "capture_supported": True,
                    "graph_tracked": True,
                    "capture_enabled": True,
                    "executable_present": True,
                },
            )
            events.insert(
                5,
                {
                    **route,
                    "event": "capture_executable_observed",
                    "sequence": 5,
                    "capture_executable_generation": 10,
                    "last_change": "instantiated",
                },
            )
        if include_top_k:
            events.append(
                {
                    "schema": "openasr.gpu-correctness-trace.v1",
                    "event": "top_k",
                    "step_index": 0,
                    "items": [
                        {"token_id": 7, "value": 1.25},
                        {"token_id": 8, "value": 0.75},
                    ],
                    "top1_top2_margin": 0.5,
                    "compute": compute,
                }
            )
        return "\n".join(json.dumps(event) for event in events) + "\n"

    @staticmethod
    def logits_content(cell: dict, mode: str) -> str:
        provider = cell["provider"]
        device = f"test-{provider}"
        values = [-2.0] * 9
        values[7] = 1.25
        values[8] = 0.75
        events = [
            {
                "schema": GATE.FULL_LOGITS_TRACE_SCHEMA,
                "event": "header",
                "run_id": GpuCorrectnessGateTests.trace_run_id(cell, mode),
                "process_nonce": GpuCorrectnessGateTests.trace_process_nonce(cell),
                "process_id": 4242,
                "mode": mode,
                "graph_mode": cell["graph_mode"],
                "provider": provider,
                "device_target": cell["device_target"],
                "backend_id": cell["backend_id"],
                "driver_version": "12.7.0",
                "artifact_fingerprint": cell["artifact_fingerprint"],
                "device": device,
                "actual_provider": provider,
                "actual_stable_device_id": device,
                "actual_device": actual_device(provider, device),
                "dtype": "f32",
                "encoding": "json_numbers",
                "step_count": 1,
            },
            {
                "schema": GATE.FULL_LOGITS_TRACE_SCHEMA,
                "event": "logits",
                "step_index": 0,
                "compute": {
                    "graph_instance": 1,
                    "graph_generation": 1,
                    "compute_sequence": 1,
                    "output_generation": 1,
                    "output_index": 0,
                    "output_count": 1,
                },
                "vocab_size": len(values),
                "values": values,
            },
        ]
        return "\n".join(json.dumps(event) for event in events) + "\n"

    def receipt(self, cell: dict, evidence_class: str, mode: str) -> dict:
        token_content = self.trace_content(cell, mode)
        token_hash = hashlib.sha256(token_content.encode()).hexdigest()
        logits_trace_content = self.logits_content(cell, mode)
        logits_hash = hashlib.sha256(logits_trace_content.encode()).hexdigest()
        evidence = {
            "schema": GATE.EVIDENCE_SCHEMA,
            "contract": "openasr.gpu-correctness-artifact.v1",
            "evidence_class": evidence_class,
            "matrix_sha256": self.project()["matrix_sha256"],
            "candidate_release_subject": self.candidate["release_subject"],
            "core_commit": self.candidate["core_commit"],
            "catalog_digests": {
                "inventory_sha256": self.source_digests[
                    "architecture_inventory_sha256"
                ],
                "model_catalog_sha256": self.source_digests["model_catalog_sha256"],
                "backend_catalog_sha256": self.source_digests[
                    "backend_catalog_sha256"
                ],
            },
            "family": cell["family"],
            "model_id": cell["model_id"],
            "quant": cell["quant"],
            "topology": cell["topology"]["decoder_state"],
            "provider": cell["provider"],
            "device_target": cell["device_target"],
            "backend_id": cell["backend_id"],
            "driver_version": "12.7.0",
            "artifact_fingerprint": cell["artifact_fingerprint"],
            "device": f"test-{cell['provider']}",
            "actual_provider": cell["provider"],
            "actual_stable_device_id": f"test-{cell['provider']}",
            "actual_device": actual_device(
                cell["provider"], f"test-{cell['provider']}"
            ),
            "placement": cell["placement"],
            "capture_mode": cell["capture_mode"],
            "scheduler_mode": cell["scheduler_mode"],
            "result": "pass",
            "artifacts": {
                "binary": {
                    "label": "binary",
                    "sha256": self.candidate["binary_sha256"],
                },
                "plugin": {"label": "plugin", "sha256": cell["plugin_sha256"]},
                "pack": {"label": "pack", "sha256": "6" * 64},
                "fixture": {"label": "fixture", "sha256": "7" * 64},
            },
            "execution": {"mode": mode},
        }
        if evidence_class == "token_transcript":
            evidence.update(
                {
                    "output_plan": cell["output_plan"],
                    "family_oracle": {
                        "family": cell["family"],
                        "tie_policy": cell["output_plan"]["tie_policy"],
                    },
                    "trace": {
                        "token_trace": {
                            "label": self.trace_label(cell, mode, "token"),
                            "sha256": token_hash,
                        },
                        "logits": {
                            "label": self.trace_label(cell, mode, "logits"),
                            "sha256": logits_hash,
                        },
                        "top_k": [{"token_id": 7, "value": 1.25}],
                        "top1_top2_margin": 0.5,
                    },
                }
            )
        return {
            "schema": GATE.RECEIPT_SCHEMA,
            "pack": {
                "model_id": f"{cell['model_id']}:{cell['quant']}",
                "quant": cell["quant"],
                "content_sha256": "6" * 64,
            },
            "audio": {"sha256": "7" * 64},
            "run": {
                "warmup": "cold" if mode == "cold" else "warm",
                "cache_state": "empty" if mode == "cold" else "populated",
            },
            "decode_diagnostics": {
                "output_plan": cell["output_plan"]["kind"],
                "reuse_mode": cell["graph_mode"],
                "capability_evidence_revision": 1,
            },
            "evidence": evidence,
        }

    def build_receipt(self, matrix: dict) -> dict:
        return {
            "schema": GATE.RECEIPT_SCHEMA,
            "evidence": {
                "schema": GATE.EVIDENCE_SCHEMA,
                "contract": "openasr.gpu-correctness-artifact.v1",
                "evidence_class": "build_packaging",
                "matrix_sha256": matrix["matrix_sha256"],
                "candidate_release_subject": self.candidate["release_subject"],
                "core_commit": self.candidate["core_commit"],
                "catalog_digests": {
                    "inventory_sha256": self.source_digests[
                        "architecture_inventory_sha256"
                    ],
                    "model_catalog_sha256": self.source_digests[
                        "model_catalog_sha256"
                    ],
                    "backend_catalog_sha256": self.source_digests[
                        "backend_catalog_sha256"
                    ],
                },
                "family": "release",
                "model_id": "release",
                "quant": "release",
                "topology": "release",
                "provider": "release",
                "device_target": "release",
                "backend_id": "release",
                "driver_version": "0",
                "artifact_fingerprint": "8" * 64,
                "device": "release",
                "placement": "not-applicable",
                "capture_mode": "disabled",
                "scheduler_mode": "disabled",
                "result": "pass",
                "artifacts": {
                    "binary": {
                        "label": "binary",
                        "sha256": self.candidate["binary_sha256"],
                    },
                    "plugin": {"label": "plugin", "sha256": "5" * 64},
                    "pack": {"label": "pack", "sha256": "6" * 64},
                    "fixture": {"label": "fixture", "sha256": "7" * 64},
                },
            },
        }

    def bind_kwargs(self, traces: list[Path]) -> dict:
        return {
            "inventory": self.inventory,
            "catalog": self.catalog,
            "backend_catalog": self.backends,
            "source_digests": self.source_digests,
            "trace_paths": traces,
            "qualification_validator": lambda _paths: None,
        }

    def write_traces(self, root: Path, cell: dict, mode: str) -> list[Path]:
        token_path = root / self.trace_label(cell, mode, "token")
        token_path.write_text(self.trace_content(cell, mode), newline="")
        logits_path = root / self.trace_label(cell, mode, "logits")
        logits_path.write_text(self.logits_content(cell, mode), newline="")
        return [token_path, logits_path]

    def write_token_traces(self, root: Path, receipt: dict) -> list[Path]:
        evidence = receipt["evidence"]
        cell = next(
            cell
            for cell in self.project()["cells"]
            if cell["family"] == evidence["family"]
            and cell["model_id"] == evidence["model_id"]
            and cell["quant"] == evidence["quant"]
            and cell["provider"] == evidence["provider"]
            and cell["device_target"] == evidence["device_target"]
            and cell["backend_id"] == evidence["backend_id"]
        )
        return self.write_traces(root, cell, evidence["execution"]["mode"])

    def test_projection_uses_typed_reuse_policy_independently_of_capture(self) -> None:
        provider = self.inventory["families"][0]["execution"]["execution_capabilities"]["providers"][0]
        provider["decode_reuse_policy"] = {"graph_mode": "reusable_graph", "capability_evidence_revision": 2}
        cells = self.project()["cells"]
        self.assertTrue(cells)
        for cell in cells:
            self.assertEqual(cell["graph_mode"], "reusable_graph")
            self.assertEqual(cell["capability_evidence_revision"], 2)
            self.assertEqual(cell["capture_mode"], "unsupported")

    def test_projection_rejects_missing_unknown_or_invalid_reuse_policy(self) -> None:
        provider = self.inventory["families"][0]["execution"]["execution_capabilities"]["providers"][0]
        for policy in (None, {}, {"graph_mode": "unknown", "capability_evidence_revision": 2},
                       {"graph_mode": "fresh_graph", "capability_evidence_revision": True},
                       {"graph_mode": "fresh_graph", "capability_evidence_revision": 0}):
            with self.subTest(policy=policy):
                provider["decode_reuse_policy"] = policy
                with self.assertRaisesRegex(GATE.MatrixError, "typed decode reuse policy"):
                    self.project()

    def test_receipt_rejects_graph_or_revision_drift(self) -> None:
        matrix = self.project()
        cell = matrix["cells"][0]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for field, value in (("reuse_mode", "reusable_graph"), ("capability_evidence_revision", 2),
                                 ("capability_evidence_revision", True)):
                with self.subTest(field=field, value=value):
                    receipt = self.receipt(cell, "placement_resource", "cold")
                    receipt["decode_diagnostics"][field] = value
                    path = root / "receipt.json"
                    path.write_text(json.dumps(receipt), newline="")
                    with self.assertRaisesRegex(GATE.MatrixError, "graph mode"):
                        GATE.closed_receipt_keys(matrix, [path], **self.bind_kwargs([]))

    def test_projection_is_exact_target_and_catalog_derived(self) -> None:
        matrix = self.project()
        self.assertEqual(matrix["schema"], GATE.SCHEMA)
        self.assertEqual(len(matrix["cells"]), 2)
        cell = matrix["cells"][0]
        self.assertEqual(cell["provider"], "cuda")
        self.assertEqual(cell["device_target"], "sm_75")
        self.assertEqual(cell["backend_id"], "cuda-test-sm_75")
        self.assertEqual(cell["plugin_sha256"], "5" * 64)
        self.assertTrue(GATE._hex_digest(cell["artifact_fingerprint"]))
        self.assertNotIn("backend_catalog_ids", cell)
        self.assertNotIn('"status": "pass"', json.dumps(matrix))

    def test_projection_requires_candidate_sources_and_release_version(self) -> None:
        with self.assertRaisesRegex(GATE.MatrixError, "candidate contract"):
            GATE.project_matrix(self.inventory, self.catalog, self.backends)
        candidate = dict(self.candidate)
        candidate.pop("release_version")
        with self.assertRaisesRegex(GATE.MatrixError, "candidate contract"):
            GATE.project_matrix(
                self.inventory,
                self.catalog,
                self.backends,
                source_digests=self.source_digests,
                candidate=candidate,
            )
        with self.assertRaisesRegex(GATE.MatrixError, "canonical source digests"):
            GATE.project_matrix(
                self.inventory,
                self.catalog,
                self.backends,
                candidate=self.candidate,
            )

    def test_generic_vulkan_requires_one_explicit_capability_class(self) -> None:
        target = "vk_caps_00001002_0000744c_0123456789abcdef0123456789abcdef"
        self.backends["backends"].append(self.backend("vulkan", "generic", "a"))
        inert = self.project()
        self.assertFalse(any(cell["provider"] == "vulkan" for cell in inert["cells"]))
        self.assertEqual(inert["artifact_contract"]["vulkan_qualification_targets"], {})

        projected = self.project(
            vulkan_targets={"vulkan-test-generic": target}
        )
        vulkan_cells = [
            cell for cell in projected["cells"] if cell["provider"] == "vulkan"
        ]
        self.assertEqual(len(vulkan_cells), 2)
        self.assertEqual({cell["device_target"] for cell in vulkan_cells}, {target})
        self.assertEqual(
            inert["artifact_contract"]["backend_candidates_sha256"],
            projected["artifact_contract"]["backend_candidates_sha256"],
        )
        with self.assertRaisesRegex(GATE.MatrixError, "canonical vk_caps"):
            self.project(
                vulkan_targets={"vulkan-test-generic": "vk_caps_wrong"}
            )

    def test_activated_vulkan_target_must_exist_in_the_matrix(self) -> None:
        target = "vk_caps_00001002_0000744c_0123456789abcdef0123456789abcdef"
        self.backends["backends"].append(self.backend("vulkan", "generic", "a"))
        matrix = self.project()
        activation_catalog = copy.deepcopy(self.backends)
        activation_catalog["backends"][1]["activation"] = {
            "state": "activated",
            "qualification_source_catalog_sha256": self.source_digests[
                "backend_catalog_sha256"
            ],
            "hardware_evidence_sha256": "b" * 64,
            "qualified_device_target": target,
            "qualified_driver_version": "305419896",
            "correctness_matrix_sha256": matrix["matrix_sha256"],
            "correctness_receipts_sha256": GATE._canonical_sha([]),
        }
        with tempfile.TemporaryDirectory() as temp:
            build = Path(temp) / "build.json"
            build.write_text(json.dumps(self.build_receipt(matrix)), newline="")
            with self.assertRaisesRegex(GATE.MatrixError, "not projected"):
                GATE.validate_matrix(
                    matrix,
                    [build],
                    activation_catalog=activation_catalog,
                    **self.bind_kwargs([]),
                )

    def test_public_family_missing_from_inventory_fails_closed(self) -> None:
        catalog = copy.deepcopy(self.catalog)
        catalog["models"][0]["family"] = "missing"
        with self.assertRaisesRegex(GATE.MatrixError, "missing from architecture"):
            GATE.project_matrix(
                self.inventory,
                catalog,
                self.backends,
                source_digests=self.source_digests,
                candidate=self.candidate,
            )

    def test_complete_receipts_close_every_exact_cell(self) -> None:
        matrix = self.project()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            receipts: list[Path] = []
            traces: list[Path] = []
            for index, cell in enumerate(matrix["cells"]):
                for evidence_class in ("placement_resource", "token_transcript"):
                    for mode in ("cold", "reuse"):
                        path = root / f"{index}-{evidence_class}-{mode}.json"
                        path.write_text(json.dumps(self.receipt(cell, evidence_class, mode)), newline="")
                        receipts.append(path)
                        if evidence_class == "token_transcript":
                            traces.extend(self.write_traces(root, cell, mode))
            build = root / "build.json"
            build.write_text(json.dumps(self.build_receipt(matrix)), newline="")
            receipts.append(build)
            activation_catalog = copy.deepcopy(self.backends)
            candidate = matrix["cells"][0]
            activation_catalog["backends"][0]["activation"] = {
                "state": "activated",
                "qualification_source_catalog_sha256": self.source_digests[
                    "backend_catalog_sha256"
                ],
                "hardware_evidence_sha256": "b" * 64,
                "qualified_device_target": candidate["device_target"],
                "qualified_driver_version": "12.7.0",
                "correctness_matrix_sha256": matrix["matrix_sha256"],
                "correctness_receipts_sha256": GATE.correctness_receipt_set_sha256(
                    receipts,
                    provider=candidate["provider"],
                    device_target=candidate["device_target"],
                    backend_id=candidate["backend_id"],
                ),
            }
            GATE.validate_matrix(
                matrix,
                receipts,
                activation_catalog=activation_catalog,
                **self.bind_kwargs(traces),
            )

    def test_published_inert_candidate_needs_build_receipt_but_not_runtime_receipts(self) -> None:
        matrix = self.project()
        with tempfile.TemporaryDirectory() as temp:
            build = Path(temp) / "build.json"
            build.write_text(json.dumps(self.build_receipt(matrix)), newline="")
            GATE.validate_matrix(
                matrix,
                [build],
                inventory=self.inventory,
                catalog=self.catalog,
                backend_catalog=self.backends,
                source_digests=self.source_digests,
                trace_paths=[],
                qualification_validator=lambda _paths: None,
            )
            cell = matrix["cells"][0]
            with self.assertRaisesRegex(GATE.MatrixError, "not selectable"):
                GATE.require_activation(
                    matrix,
                    set(),
                    provider=cell["provider"],
                    device_target=cell["device_target"],
                    backend_id=cell["backend_id"],
                    mode="auto",
                )

    def test_qualification_and_activation_are_two_exact_immutable_transitions(self) -> None:
        matrix = self.project()
        candidate = matrix["cells"][0]
        activation_catalog = copy.deepcopy(self.catalog)
        activation_catalog["backends"] = copy.deepcopy(self.backends["backends"])
        activation_catalog["backends"][0]["activation"] = {"state": "local-trial"}
        revoked = GATE.revoke_catalog_backend(
            current_activation_catalog=activation_catalog, backend_id=candidate["backend_id"]
        )
        self.assertEqual(revoked["backends"][0]["activation"], {"state": "revoked"})
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            receipts: list[Path] = []
            traces: list[Path] = []
            for index, cell in enumerate(matrix["cells"]):
                for evidence_class in ("placement_resource", "token_transcript"):
                    for mode in ("cold", "reuse"):
                        path = root / f"{index}-{evidence_class}-{mode}.json"
                        path.write_text(
                            json.dumps(self.receipt(cell, evidence_class, mode)), newline="")
                        receipts.append(path)
                        if evidence_class == "token_transcript":
                            traces.extend(self.write_traces(root, cell, mode))
            build = root / "build.json"
            build.write_text(json.dumps(self.build_receipt(matrix)), newline="")
            receipts.append(build)

            entry = root / "backend-entry.json"
            entry.write_text(json.dumps(self.backends["backends"][0]), newline="")
            hardware_evidence = root / "backend-hardware-evidence-test.json"
            hardware_document = {
                "schema_version": 1,
                "result": "pass",
                "driver_version": "12.7.0",
            }
            hardware_evidence.write_text(json.dumps(hardware_document), newline="")
            raw = root / "backend-hardware-audit-test.json"
            raw.write_text("{}", newline="")
            expected_identity = (
                candidate["provider"],
                candidate["device_target"],
                candidate["backend_id"],
                candidate["artifact_fingerprint"],
                candidate["plugin_sha256"],
                self.candidate["release_version"],
                "12.7.0",
            )
            with (
                mock.patch(
                    "backend_hardware_evidence.approved_entry_paths",
                    return_value=[entry],
                ),
                mock.patch(
                    "backend_hardware_evidence._entry_identity",
                    return_value=(self.backends["backends"][0], mock.Mock(
                        backend_id=candidate["backend_id"], tuple=expected_identity
                    )),
                ),
                mock.patch(
                    "backend_hardware_evidence._common_evidence_identity",
                    return_value=(hardware_document, expected_identity),
                ),
                mock.patch("backend_hardware_evidence.verify_catalog_policy"),
            ):
                qualified = GATE.qualify_catalog_backend(
                    matrix=matrix,
                    source_backend_catalog=self.backends,
                    current_activation_catalog=activation_catalog,
                    source_digests=self.source_digests,
                    backend_id=candidate["backend_id"],
                    entry_paths=[entry],
                    hardware_evidence_paths=[hardware_evidence],
                    hardware_raw_audit_paths=[raw],
                )
                qualification = qualified["backends"][0]["activation"]
                self.assertEqual(qualification["state"], "qualified")
                self.assertNotIn("correctness_matrix_sha256", qualification)
                with self.assertRaisesRegex(
                    GATE.MatrixError, "must be independently qualified"
                ):
                    GATE.activate_catalog_backend(
                        matrix=matrix,
                        inventory=self.inventory,
                        model_catalog=self.catalog,
                        source_backend_catalog=self.backends,
                        current_activation_catalog=activation_catalog,
                        source_digests=self.source_digests,
                        backend_id=candidate["backend_id"],
                        entry_paths=[entry],
                        hardware_evidence_paths=[hardware_evidence],
                        hardware_raw_audit_paths=[raw],
                        receipt_paths=receipts,
                        trace_paths=traces,
                        qualification_validator=lambda _paths: None,
                    )
                tampered_qualified = copy.deepcopy(qualified)
                tampered_qualified["backends"][0]["activation"][
                    "qualified_driver_version"
                ] = "12.8.0"
                with self.assertRaisesRegex(
                    GATE.MatrixError, "qualified state has different bindings"
                ):
                    GATE.activate_catalog_backend(
                        matrix=matrix,
                        inventory=self.inventory,
                        model_catalog=self.catalog,
                        source_backend_catalog=self.backends,
                        current_activation_catalog=tampered_qualified,
                        source_digests=self.source_digests,
                        backend_id=candidate["backend_id"],
                        entry_paths=[entry],
                        hardware_evidence_paths=[hardware_evidence],
                        hardware_raw_audit_paths=[raw],
                        receipt_paths=receipts,
                        trace_paths=traces,
                        qualification_validator=lambda _paths: None,
                    )
                activated = GATE.activate_catalog_backend(
                    matrix=matrix,
                    inventory=self.inventory,
                    model_catalog=self.catalog,
                    source_backend_catalog=self.backends,
                    current_activation_catalog=qualified,
                    source_digests=self.source_digests,
                    backend_id=candidate["backend_id"],
                    entry_paths=[entry],
                    hardware_evidence_paths=[hardware_evidence],
                    hardware_raw_audit_paths=[raw],
                    receipt_paths=receipts,
                    trace_paths=traces,
                    qualification_validator=lambda _paths: None,
                )
                changed_models = copy.deepcopy(qualified)
                changed_models["models"].append(
                    {
                        "id": "untested-model",
                        "family": "qwen",
                        "kind": "asr-model",
                        "public": True,
                    }
                )
                with self.assertRaisesRegex(
                    GATE.MatrixError, "current activation catalog model projection"
                ):
                    GATE.activate_catalog_backend(
                        matrix=matrix,
                        inventory=self.inventory,
                        model_catalog=self.catalog,
                        source_backend_catalog=self.backends,
                        current_activation_catalog=changed_models,
                        source_digests=self.source_digests,
                        backend_id=candidate["backend_id"],
                        entry_paths=[entry],
                        hardware_evidence_paths=[hardware_evidence],
                        hardware_raw_audit_paths=[raw],
                        receipt_paths=receipts,
                        trace_paths=traces,
                        qualification_validator=lambda _paths: None,
                    )
                GATE.verify_catalog_backend_transition(
                    matrix=matrix,
                    inventory=self.inventory,
                    model_catalog=self.catalog,
                    source_backend_catalog=self.backends,
                    current_activation_catalog=activation_catalog,
                    candidate_activation_catalog=activated,
                    source_digests=self.source_digests,
                    backend_id=candidate["backend_id"],
                    entry_paths=[entry],
                    hardware_evidence_paths=[hardware_evidence],
                    hardware_raw_audit_paths=[raw],
                    receipt_paths=receipts,
                    trace_paths=traces,
                    qualification_validator=lambda _paths: None,
                )
                untested_candidate = copy.deepcopy(activated)
                untested_candidate["models"].append(
                    {
                        "id": "untested-model",
                        "family": "qwen",
                        "kind": "asr-model",
                        "public": True,
                    }
                )
                with self.assertRaisesRegex(
                    GATE.MatrixError, "candidate activation catalog model projection"
                ):
                    GATE.verify_catalog_backend_transition(
                        matrix=matrix,
                        inventory=self.inventory,
                        model_catalog=self.catalog,
                        source_backend_catalog=self.backends,
                        current_activation_catalog=activation_catalog,
                        candidate_activation_catalog=untested_candidate,
                        source_digests=self.source_digests,
                        backend_id=candidate["backend_id"],
                        entry_paths=[entry],
                        hardware_evidence_paths=[hardware_evidence],
                        hardware_raw_audit_paths=[raw],
                        receipt_paths=receipts,
                        trace_paths=traces,
                        qualification_validator=lambda _paths: None,
                    )
                unrelated = copy.deepcopy(activated)
                unrelated["backends"][0]["description"] = "unreviewed mutation"
                with self.assertRaisesRegex(
                    GATE.MatrixError, "exact qualify-then-activate replay"
                ):
                    GATE.verify_catalog_backend_transition(
                        matrix=matrix,
                        inventory=self.inventory,
                        model_catalog=self.catalog,
                        source_backend_catalog=self.backends,
                        current_activation_catalog=activation_catalog,
                        candidate_activation_catalog=unrelated,
                        source_digests=self.source_digests,
                        backend_id=candidate["backend_id"],
                        entry_paths=[entry],
                        hardware_evidence_paths=[hardware_evidence],
                        hardware_raw_audit_paths=[raw],
                        receipt_paths=receipts,
                        trace_paths=traces,
                        qualification_validator=lambda _paths: None,
                    )
            activation = activated["backends"][0]["activation"]
            self.assertEqual(activation["state"], "activated")
            self.assertEqual(
                activation["qualification_source_catalog_sha256"],
                self.source_digests["backend_catalog_sha256"],
            )
            self.assertEqual(
                activation["correctness_receipts_sha256"],
                GATE.correctness_receipt_set_sha256(
                    receipts,
                    provider=candidate["provider"],
                    device_target=candidate["device_target"],
                    backend_id=candidate["backend_id"],
                ),
            )

    def test_sequential_qualification_replays_prior_activated_receipts(self) -> None:
        self.backends["backends"].append(self.backend("cuda", "sm_86", "6"))
        matrix = self.project()
        cuda = next(c for c in matrix["cells"] if c["device_target"] == "sm_75")
        hip = next(c for c in matrix["cells"] if c["device_target"] == "sm_86")
        current = copy.deepcopy(self.catalog)
        current["backends"] = copy.deepcopy(self.backends["backends"])
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            receipts, traces = [], []
            for index, cell in enumerate(matrix["cells"]):
                for kind in ("placement_resource", "token_transcript"):
                    for mode in ("cold", "reuse"):
                        path = root / f"{index}-{kind}-{mode}.json"
                        path.write_text(json.dumps(self.receipt(cell, kind, mode)))
                        receipts.append(path)
                        if kind == "token_transcript":
                            traces.extend(self.write_traces(root, cell, mode))
            build = root / "build.json"
            build.write_text(json.dumps(self.build_receipt(matrix)))
            receipts.append(build)
            current["backends"][0]["activation"] = {
                "state": "activated",
                "qualification_source_catalog_sha256": self.source_digests["backend_catalog_sha256"],
                "hardware_evidence_sha256": "9" * 64,
                "qualified_device_target": cuda["device_target"],
                "qualified_driver_version": "12.7.0",
                "correctness_matrix_sha256": matrix["matrix_sha256"],
                "correctness_receipts_sha256": GATE.correctness_receipt_set_sha256(
                    receipts, provider="cuda", device_target=cuda["device_target"],
                    backend_id=cuda["backend_id"]),
            }
            qualification = {
                "state": "qualified",
                "qualification_source_catalog_sha256": self.source_digests["backend_catalog_sha256"],
                "hardware_evidence_sha256": "a" * 64,
                "qualified_device_target": hip["device_target"],
                "qualified_driver_version": "12.7.0",
            }
            common = dict(matrix=matrix, source_backend_catalog=self.backends,
                current_activation_catalog=current, source_digests=self.source_digests,
                backend_id=hip["backend_id"], entry_paths=[], hardware_evidence_paths=[],
                hardware_raw_audit_paths=[])
            with (mock.patch.object(GATE, "_hardware_qualification", return_value=(hip, [], qualification)),
                  mock.patch("backend_hardware_evidence.verify_catalog_policy")):
                with self.assertRaisesRegex(GATE.MatrixError, "receipt-set hash does not verify"):
                    GATE.qualify_catalog_backend(**common)
                result = GATE.qualify_catalog_backend(**common, inventory=self.inventory,
                    model_catalog=self.catalog, receipt_paths=receipts, trace_paths=traces,
                    qualification_validator=lambda _paths: None)
                self.assertEqual(result["backends"][0]["activation"], current["backends"][0]["activation"])
                self.assertEqual(result["backends"][1]["activation"], qualification)
                with self.assertRaises(GATE.MatrixError):
                    GATE.qualify_catalog_backend(**common, inventory=self.inventory,
                        model_catalog=self.catalog, receipt_paths=receipts[1:],
                        trace_paths=traces, qualification_validator=lambda _paths: None)
                with self.assertRaises(GATE.MatrixError):
                    GATE.qualify_catalog_backend(**common, inventory=self.inventory,
                        model_catalog=self.catalog, receipt_paths=receipts, trace_paths=[],
                        qualification_validator=lambda _paths: None)
                activated = GATE.activate_catalog_backend(
                    matrix=matrix, inventory=self.inventory, model_catalog=self.catalog,
                    source_backend_catalog=self.backends, current_activation_catalog=result,
                    source_digests=self.source_digests, backend_id=hip["backend_id"],
                    entry_paths=[], hardware_evidence_paths=[], hardware_raw_audit_paths=[],
                    receipt_paths=receipts, trace_paths=traces,
                    qualification_validator=lambda _paths: None,
                )
                self.assertEqual(activated["backends"][0]["activation"], current["backends"][0]["activation"])
                self.assertEqual(activated["backends"][1]["activation"]["state"], "activated")
                GATE.verify_catalog_backend_transition(
                    matrix=matrix, inventory=self.inventory, model_catalog=self.catalog,
                    source_backend_catalog=self.backends, current_activation_catalog=current,
                    candidate_activation_catalog=activated, source_digests=self.source_digests,
                    backend_id=hip["backend_id"], entry_paths=[], hardware_evidence_paths=[],
                    hardware_raw_audit_paths=[], receipt_paths=receipts, trace_paths=traces,
                    qualification_validator=lambda _paths: None,
                )

    def test_revocation_is_one_way_exact_and_preserves_audit_bindings(self) -> None:
        current = copy.deepcopy(self.catalog)
        current["backends"] = copy.deepcopy(self.backends["backends"])
        bindings = {
            "state": "activated",
            "qualification_source_catalog_sha256": "1" * 64,
            "hardware_evidence_sha256": "2" * 64,
            "qualified_device_target": "sm_75",
            "qualified_driver_version": "12.7.0",
            "correctness_matrix_sha256": "3" * 64,
            "correctness_receipts_sha256": "4" * 64,
        }
        current["backends"][0]["activation"] = bindings

        revoked = GATE.revoke_catalog_backend(
            current_activation_catalog=current,
            backend_id="cuda-test-sm_75",
        )
        self.assertEqual(revoked["backends"][0]["activation"]["state"], "revoked")
        self.assertEqual(
            revoked["backends"][0]["activation"]["correctness_receipts_sha256"],
            bindings["correctness_receipts_sha256"],
        )
        GATE.verify_catalog_backend_revocation(
            current_activation_catalog=current,
            candidate_activation_catalog=revoked,
            backend_id="cuda-test-sm_75",
        )
        GATE.verify_catalog_backend_revocation(
            current_activation_catalog=revoked,
            candidate_activation_catalog=revoked,
            backend_id="cuda-test-sm_75",
        )

        unrelated = copy.deepcopy(revoked)
        unrelated["models"].append({"id": "unreviewed"})
        with self.assertRaisesRegex(GATE.MatrixError, "exact revocation replay"):
            GATE.verify_catalog_backend_revocation(
                current_activation_catalog=current,
                candidate_activation_catalog=unrelated,
                backend_id="cuda-test-sm_75",
            )
        partial = copy.deepcopy(revoked)
        partial["backends"][0]["activation"].pop("correctness_receipts_sha256")
        with self.assertRaisesRegex(GATE.MatrixError, "bindings are incomplete"):
            GATE.revoke_catalog_backend(
                current_activation_catalog=partial,
                backend_id="cuda-test-sm_75",
            )
        with self.assertRaisesRegex(GATE.MatrixError, "cannot be requalified"):
            with mock.patch(
                "backend_hardware_evidence.approved_entry_paths", return_value=[]
            ):
                GATE.qualify_catalog_backend(
                    matrix=self.project(),
                    source_backend_catalog=self.backends,
                    current_activation_catalog=revoked,
                    source_digests=self.source_digests,
                    backend_id="cuda-test-sm_75",
                    entry_paths=[],
                    hardware_evidence_paths=[],
                    hardware_raw_audit_paths=[],
                )

    def test_dolphin_pair_requires_independent_logits_rescoring_and_pack_text(self) -> None:
        # One CTC frame, 10 survivors. Only token 7 has good teacher-forced
        # token and EOS logits. A transcript for any other winner must fail.
        def string(s: str) -> bytes:
            return struct.pack("<Q", len(s.encode())) + s.encode()

        table = ["<blank>", "<sos>", "<zh>", "<CN>", "<asr>", "<notimestamp>",
                 "▁hi", "▁hello", "▁other", "▁x", "<eos>", "<unk>"]
        pack_bytes = (
            struct.pack("<4sIQQ", b"GGUF", 3, 0, 5)
            + string("openasr.model.family") + struct.pack("<I", 8) + string("dolphin")
            + string("openasr.model.id") + struct.pack("<I", 8) + string("fixture")
            + string("ctc.blank_token_id") + struct.pack("<II", 4, 0)
            + string("dolphin.eos_token_id") + struct.pack("<II", 4, 10)
            + string("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, len(table))
            + b"".join(map(string, table))
        )
        digest = hashlib.sha256(pack_bytes).hexdigest()
        self.catalog["models"][0].update(id="fixture", family="dolphin", quants=[
            {"quant": "q8_0", "sha256": digest, "size_bytes": len(pack_bytes)}
        ])
        self.inventory["families"][0]["catalog_family_id"] = "dolphin"
        self.candidate["binary_sha256"] = hashlib.sha256(b"binary").hexdigest()
        self.backends["backends"][0]["files"][0]["sha256"] = hashlib.sha256(b"plugin").hexdigest()
        matrix = self.project()
        cell = matrix["cells"][0]
        ranked = [[7], [8], [], [1], [2], [3], [4], [5], [6], [9]]
        encoded = json.dumps(ranked, separators=(",", ":")).encode()
        scores = [-2.0] * 7 + [1.25, 0.75, -2.0, -3.0, -4.0]
        hyps = []
        for ids in ranked:
            score = 0.0 if ids == [7] else -math.log(len(table)) * (1 + len(ids))
            hyps.append({"token_ids": ids, "ctc_score": scores[ids[0] if ids else 0],
                         "attention_score": score, "combined_score": score})
        proof = {
            "schema": GATE.TOKEN_TRACE_SCHEMA, "event": "dolphin_ctc_beam_v1",
            "beam_size": 10, "blank_token_id": 0, "vocab_size": len(table),
            "prompt_token_ids": [1, 2, 3, 4, 5], "eos_token_id": 10,
            "frames": [{"shortlist": list(range(10)), "survivors_sha256": hashlib.sha256(encoded).hexdigest()}],
            "hypotheses": sorted(hyps, key=lambda h: (-h["attention_score"], h["token_ids"])),
            "best_token_ids": [7],
        }
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            def write(name, content):
                path = root / name
                if isinstance(content, list):
                    content = "".join(json.dumps(row) + "\n" for row in content).encode()
                if isinstance(content, dict):
                    content = json.dumps(content).encode()
                path.write_bytes(content)
                return path

            common = dict(matrix=matrix, inventory=self.inventory, backend_catalog=self.backends,
                          source_digests=self.source_digests)
            params = dict(common, model_catalog=self.catalog, backend_id=cell["backend_id"], process_mode="cold",
                          binary_path=write("exe", b"binary"), plugin_path=write("plugin", b"plugin"),
                          pack_path=write("model.oasr", pack_bytes), fixture_path=write("clip", b"audio"))
            for role, device in (("gpu", "cuda"), ("cpu", "cpu")):
                events = [json.loads(s) for s in self.trace_content(cell, "cold", provider=device).splitlines()]
                header = events[0]
                if role == "cpu":
                    header.update(dict.fromkeys(["device_target", "backend_id", "driver_version", "artifact_fingerprint"], "unqualified"))
                events[6]["bytes"] = 48
                # A separate lifecycle is required for all 59 decoder rows.
                events[7:7] = [{**e, "sequence": e["sequence"] + 6, "graph_instance": 2, "graph_generation": 2} for e in events[1:7]]
                events[12]["bytes"] = 59 * 48
                events.append(proof)
                raw = [json.loads(s) for s in self.logits_content(cell, "cold").splitlines()]
                raw[0].update({**header, "schema": GATE.FULL_LOGITS_TRACE_SCHEMA})
                raw[1].update(vocab_size=len(table), values=scores)
                for i in range(59):
                    row = [0.0] * len(table)
                    if i in (4, 5):
                        row[7 if i == 4 else 10] = 80.0
                    ref = dict(raw[1]["compute"], graph_instance=2, graph_generation=2, output_index=i, output_count=59)
                    raw.append(dict(raw[1], event="dolphin_attention_logits_v1", step_index=i, values=row, compute=ref))
                doc = self.receipt(cell, "token_transcript", "cold")
                doc.update(core_commit=self.candidate["core_commit"], evidence=None, placement=device,
                           transcript={"text": "hello", "text_sha256": hashlib.sha256(b"hello").hexdigest()},
                           observed_placement={"direct_graph_computes": 2, "scheduler_graph_computes": 0,
                                               "observed_compute_nodes_by_backend": {"CUDA0": 10}})
                doc.update({k: header[k] for k in ("actual_device", "actual_stable_device_id", "actual_provider")})
                doc["run"].update(backend="native", device=device, os="windows")
                doc["pack"].update(content_sha256=digest, size_bytes=len(pack_bytes))
                doc["audio"]["sha256"] = hashlib.sha256(b"audio").hexdigest()
                params[role + "_trace_path"] = write(f"gpu-correctness-trace-{role}.jsonl", events)
                params[role + "_logits_path"] = write(f"{role}-logits.jsonl", raw)
                params[role + "_receipt_path"] = write(f"{role}.json", doc)
            with self.assertRaisesRegex(GATE.MatrixError, "independent CPU"):
                GATE.bind_runtime_cell_receipts(**{**params, "cpu_logits_path": None})
            _, token = GATE.bind_runtime_cell_receipts(**params)
            pair_path = root / token["evidence"]["trace"]["token_trace"]["label"]
            pair = GATE._read(pair_path)
            self.assertEqual(pair["winning_pieces"], ["▁hello"])

            def validate():
                receipts = [write("token.json", token)]
                return GATE.closed_receipt_keys(**common, catalog=self.catalog, receipt_paths=receipts,
                                                trace_paths=list(root.glob("*.jsonl")), qualification_validator=lambda _: None)
            self.assertEqual(len(validate()[0]), 1)
            params["cpu_logits_path"].write_bytes(b"")
            with self.assertRaisesRegex(GATE.MatrixError, "CPU logits trace artifact"):
                validate()

            def rebind(reference):
                write(pair_path.name, reference)
                token["evidence"]["trace"]["token_trace"] = GATE._artifact_identity(pair_path.name, pair_path)
                validate()

            def replace_cpu(rows):
                cpu_path = write("cpu-logits.jsonl", rows)
                pair["cpu_logits"] = GATE._artifact_identity(cpu_path.name, cpu_path)

            # Even with freshly recomputed hashes, corrupt CTC, changed EOS
            # readback and truncated attention output must fail replay.
            for step, index, message in ((1, 8, "top-k"), (7, 10, "attention score")):
                altered = copy.deepcopy(raw)
                altered[step]["values"][index] = -7.0
                replace_cpu(altered)
                with self.assertRaisesRegex(GATE.MatrixError, message):
                    rebind(pair)
            replace_cpu(raw[:-1])
            with self.assertRaisesRegex(GATE.MatrixError, "every teacher-forced"):
                rebind(pair)
            replace_cpu(raw)
            with self.assertRaisesRegex(GATE.MatrixError, "detokenized attention winner"):
                rebind({**pair, "winning_pieces": ["▁other"]})
            with self.assertRaisesRegex(GATE.MatrixError, "CPU reference"):
                rebind({**pair, "cpu_receipt": {**pair["cpu_receipt"], "placement": "cuda"}})
            with self.assertRaisesRegex(GATE.MatrixError, "cannot write paired"):
                GATE.bind_runtime_cell_receipts(**params)

    def test_bind_cell_derives_identity_from_runtime_and_cpu_oracle(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            binary = root / "openasr.exe"
            plugin = root / "ggml-cuda.dll"
            pack = root / "qwen.oasr"
            fixture = root / "jfk.wav"
            for path, contents in (
                (binary, b"binary"),
                (plugin, b"plugin"),
                (pack, b"pack"),
                (fixture, b"audio"),
            ):
                path.write_bytes(contents)
            self.candidate["binary_sha256"] = hashlib.sha256(b"binary").hexdigest()
            self.backends["backends"][0]["files"][0]["sha256"] = hashlib.sha256(
                b"plugin"
            ).hexdigest()
            matrix = self.project()
            cell = matrix["cells"][0]

            gpu_trace = root / self.trace_label(cell, "cold", "gpu-correctness-trace")
            gpu_trace.write_text(self.trace_content(cell, "cold"), newline="")
            gpu_logits = root / self.trace_label(cell, "cold", "gpu-full-logits")
            gpu_logits.write_text(self.logits_content(cell, "cold"), newline="")
            cpu_lines = [
                json.loads(line)
                for line in self.trace_content(cell, "cold").splitlines()
            ]
            cpu_lines[0].update(
                {
                    "provider": "cpu",
                    "device_target": "unqualified",
                    "backend_id": "unqualified",
                    "driver_version": "unqualified",
                    "artifact_fingerprint": "unqualified",
                    "device": "cpu0",
                    "actual_provider": "cpu",
                    "actual_stable_device_id": "cpu0",
                    "actual_device": actual_device("cpu", "cpu0"),
                }
            )
            for event in cpu_lines[1:]:
                if event.get("schema") == "openasr.ggml-graph-lifecycle.v1":
                    event["provider"] = "cpu"
                    event["device"] = "cpu0"
            cpu_trace = root / "cpu-oracle.jsonl"
            cpu_trace.write_text("\n".join(json.dumps(line) for line in cpu_lines) + "\n", newline="")

            gpu = self.receipt(cell, "token_transcript", "cold")
            gpu["evidence"] = None
            gpu["core_commit"] = self.candidate["core_commit"]
            gpu["pack"]["content_sha256"] = hashlib.sha256(b"pack").hexdigest()
            gpu["audio"]["sha256"] = hashlib.sha256(b"audio").hexdigest()
            gpu["transcript"] = {"text": "hello", "text_sha256": hashlib.sha256(b"hello").hexdigest()}
            gpu["placement"] = "cuda"
            gpu["run"].update({"backend": "native", "device": "cuda", "os": "windows"})
            gpu["observed_placement"] = {
                "direct_graph_computes": 1,
                "scheduler_graph_computes": 0,
                "observed_compute_nodes_by_backend": {"CUDA0": 10},
                "fallback_node_samples_by_backend": {},
            }
            cpu = copy.deepcopy(gpu)
            cpu["run"]["device"] = "cpu"
            cpu["placement"] = "cpu"
            gpu_receipt = root / "gpu.json"
            cpu_receipt = root / "cpu.json"
            gpu_receipt.write_text(json.dumps(gpu), newline="")
            cpu_receipt.write_text(json.dumps(cpu), newline="")

            placement, token = GATE.bind_runtime_cell_receipts(
                matrix=matrix,
                inventory=self.inventory,
                model_catalog=self.catalog,
                backend_catalog=self.backends,
                source_digests=self.source_digests,
                backend_id=cell["backend_id"],
                process_mode="cold",
                gpu_receipt_path=gpu_receipt,
                gpu_trace_path=gpu_trace,
                gpu_logits_path=gpu_logits,
                cpu_receipt_path=cpu_receipt,
                cpu_trace_path=cpu_trace,
                binary_path=binary,
                plugin_path=plugin,
                pack_path=pack,
                fixture_path=fixture,
            )
            self.assertEqual(placement["evidence"]["evidence_class"], "placement_resource")
            self.assertEqual(token["evidence"]["evidence_class"], "token_transcript")
            self.assertEqual(token["evidence"]["device_target"], "sm_75")
            self.assertEqual(
                token["evidence"]["trace"]["logits"]["label"], gpu_logits.name
            )
            self.assertNotEqual(
                token["evidence"]["trace"]["token_trace"]["label"],
                token["evidence"]["trace"]["logits"]["label"],
            )

            next(event for event in cpu_lines if event.get("event") == "token")[
                "token_id"
            ] = 99
            cpu_trace.write_text("\n".join(json.dumps(line) for line in cpu_lines) + "\n", newline="")
            with self.assertRaisesRegex(GATE.MatrixError, "CPU family oracle"):
                GATE.bind_runtime_cell_receipts(
                    matrix=matrix,
                    inventory=self.inventory,
                    model_catalog=self.catalog,
                    backend_catalog=self.backends,
                    source_digests=self.source_digests,
                    backend_id=cell["backend_id"],
                    process_mode="cold",
                    gpu_receipt_path=gpu_receipt,
                    gpu_trace_path=gpu_trace,
                    gpu_logits_path=gpu_logits,
                    cpu_receipt_path=cpu_receipt,
                    cpu_trace_path=cpu_trace,
                    binary_path=binary,
                    plugin_path=plugin,
                    pack_path=pack,
                    fixture_path=fixture,
                )

    def test_sm89_receipts_cannot_close_sm75_lane(self) -> None:
        self.backends["backends"].append(self.backend("cuda", "sm_89", "9"))
        matrix = self.project()
        sm75 = next(cell for cell in matrix["cells"] if cell["device_target"] == "sm_75")
        sm89 = next(
            cell
            for cell in matrix["cells"]
            if cell["device_target"] == "sm_89"
            and cell["model_id"] == sm75["model_id"]
            and cell["quant"] == sm75["quant"]
        )
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            receipt = self.receipt(sm89, "token_transcript", "cold")
            path = root / "sm89.json"
            path.write_text(json.dumps(receipt), newline="")
            traces = self.write_traces(root, sm89, "cold")
            closed, _ = GATE.closed_receipt_keys(
                matrix, [path], **self.bind_kwargs(traces)
            )
            self.assertTrue(any(key[4:6] == ("sm_89", sm89["backend_id"]) for key in closed))
            self.assertFalse(any(key[4:6] == ("sm_75", sm75["backend_id"]) for key in closed))
            modes = GATE.lane_activation_modes(matrix, closed)
            sm75_lane = (
                sm75["family"], sm75["model_id"], sm75["quant"], sm75["provider"],
                sm75["device_target"], sm75["backend_id"],
            )
            self.assertEqual(modes[sm75_lane], ())
            with self.assertRaisesRegex(GATE.MatrixError, "not selectable"):
                GATE.require_activation(
                    matrix, closed, provider="cuda", device_target="sm_75",
                    backend_id=sm75["backend_id"], mode="explicit",
                )

    def test_trace_target_or_backend_relabel_is_rejected(self) -> None:
        matrix = self.project()
        cell = matrix["cells"][0]
        receipt = self.receipt(cell, "token_transcript", "cold")
        forged = self.trace_content(cell, "cold", device_target="sm_89")
        forged_sha = hashlib.sha256(forged.encode()).hexdigest()
        receipt["evidence"]["trace"]["token_trace"]["sha256"] = forged_sha
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            receipt_path = root / "receipt.json"
            receipt_path.write_text(json.dumps(receipt), newline="")
            token = root / receipt["evidence"]["trace"]["token_trace"]["label"]
            token.write_text(forged, newline="")
            logits = root / receipt["evidence"]["trace"]["logits"]["label"]
            logits.write_text(self.logits_content(cell, "cold"), newline="")
            with self.assertRaisesRegex(GATE.MatrixError, "trace header does not match"):
                GATE.closed_receipt_keys(
                    matrix, [receipt_path], **self.bind_kwargs([token, logits])
                )

    def test_wrong_artifact_fingerprint_is_rejected(self) -> None:
        matrix = self.project()
        cell = matrix["cells"][0]
        receipt = self.receipt(cell, "placement_resource", "cold")
        receipt["evidence"]["artifact_fingerprint"] = "f" * 64
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "receipt.json"
            path.write_text(json.dumps(receipt), newline="")
            trace = root / "dummy.jsonl"
            trace.write_text(self.trace_content(cell, "cold"), newline="")
            with self.assertRaisesRegex(GATE.MatrixError, "artifact fingerprint"):
                GATE.closed_receipt_keys(matrix, [path], **self.bind_kwargs([trace]))

    def test_placement_receipt_cannot_close_token_cell(self) -> None:
        matrix = self.project()
        cell = matrix["cells"][0]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            receipt = self.receipt(cell, "placement_resource", "cold")
            path = root / "placement.json"
            path.write_text(json.dumps(receipt), newline="")
            trace = root / "dummy.jsonl"
            trace.write_text(self.trace_content(cell, "cold"), newline="")
            closed, _ = GATE.closed_receipt_keys(
                matrix, [path], **self.bind_kwargs([trace])
            )
            self.assertTrue(any(key[7] == "placement_resource" for key in closed))
            self.assertFalse(any(key[7] == "token_transcript" for key in closed))

    def test_core_qualification_rejection_precedes_matrix_closure(self) -> None:
        matrix = self.project()
        cell = matrix["cells"][0]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "receipt.json"
            path.write_text(json.dumps(self.receipt(cell, "placement_resource", "cold")), newline="")
            trace = root / "dummy.jsonl"
            trace.write_text(self.trace_content(cell, "cold"), newline="")

            def reject(_paths: list[Path]) -> None:
                raise GATE.MatrixError("strict core predicate rejected incomplete timing")

            kwargs = self.bind_kwargs([trace])
            kwargs["qualification_validator"] = reject
            with self.assertRaisesRegex(GATE.MatrixError, "incomplete timing"):
                GATE.closed_receipt_keys(matrix, [path], **kwargs)

    def test_default_validator_invokes_core_owned_cli_once(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            receipt = Path(temp) / "receipt.json"
            receipt.write_text("{}", newline="")
            completed = subprocess.CompletedProcess([], 0, b"ok", b"")
            with mock.patch.object(GATE.subprocess, "run", return_value=completed) as run:
                GATE._core_validate_qualification_receipts([receipt])
            command = run.call_args.args[0]
            self.assertIn("openasr-cli", command)
            self.assertIn("validate-qualification", command)
            self.assertEqual(command.count("--receipt"), 1)

    def test_incomplete_receipt_never_reaches_python_only_acceptance(self) -> None:
        matrix = self.project()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "receipt.json"
            path.write_text(json.dumps({"schema": GATE.RECEIPT_SCHEMA}), newline="")
            trace = root / "trace.jsonl"
            trace.write_text(self.trace_content(matrix["cells"][0], "cold"), newline="")
            with self.assertRaisesRegex(GATE.MatrixError, "no versioned correctness evidence"):
                GATE.validate_matrix(matrix, [path], **self.bind_kwargs([trace]))

    def test_trace_rejects_unknown_lifecycle_fields(self) -> None:
        events = [json.loads(line) for line in trace_content("cpu", "CPU", "cold").splitlines()]
        next(event for event in events if event.get("event") == "created")["activation_mode"] = "auto"
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "unknown-lifecycle-field.jsonl"
            path.write_text("".join(json.dumps(event) + "\n" for event in events), newline="")
            with self.assertRaisesRegex(GATE.MatrixError, "unknown or missing fields"):
                GATE.parse_trace_artifact(path)

    def test_trace_rejects_capture_creation_before_after_compute_observation(self) -> None:
        events = [json.loads(line) for line in trace_content("hip", "HIP0", "cold").splitlines()]
        after_index = next(
            index
            for index, event in enumerate(events)
            if event.get("event") == "capture_state_observed"
            and event.get("phase") == "after_compute"
        )
        created_index = next(
            index
            for index, event in enumerate(events)
            if event.get("event") == "capture_executable_created"
        )
        created = events.pop(created_index)
        events.insert(after_index, created)
        for sequence, event in enumerate(events[1:], start=1):
            if event.get("schema") == "openasr.ggml-graph-lifecycle.v1":
                event["sequence"] = sequence
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "premature-capture-created.jsonl"
            path.write_text("".join(json.dumps(event) + "\n" for event in events), newline="")
            with self.assertRaisesRegex(GATE.MatrixError, "invalid capture executable generation"):
                GATE.parse_trace_artifact(path)

    def test_trace_rejects_token_without_compute_reference(self) -> None:
        events = [json.loads(line) for line in trace_content("cpu", "CPU", "cold").splitlines()]
        next(event for event in events if event.get("event") == "token").pop("compute")
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "missing-compute-ref.jsonl"
            path.write_text("".join(json.dumps(event) + "\n" for event in events), newline="")
            with self.assertRaisesRegex(GATE.MatrixError, "strict compute reference"):
                GATE.parse_trace_artifact(path)

    def test_trace_rejects_different_token_and_top_k_compute_references(self) -> None:
        events = [json.loads(line) for line in trace_content("cpu", "CPU", "cold").splitlines()]
        next(event for event in events if event.get("event") == "top_k")["compute"]["output_generation"] = 6
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "different-compute-refs.jsonl"
            path.write_text("".join(json.dumps(event) + "\n" for event in events), newline="")
            with self.assertRaisesRegex(GATE.MatrixError, "disagree on their compute reference"):
                GATE.parse_trace_artifact(path)

    def test_trace_rejects_compute_reference_without_output_read(self) -> None:
        events = [json.loads(line) for line in trace_content("cpu", "CPU", "cold").splitlines()]
        for event in events:
            if event.get("event") in {"token", "top_k"}:
                event["compute"]["output_generation"] = 99
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "unread-compute-ref.jsonl"
            path.write_text("".join(json.dumps(event) + "\n" for event in events), newline="")
            with self.assertRaisesRegex(GATE.MatrixError, "no matching lifecycle output read"):
                GATE.parse_trace_artifact(path)

    def test_trace_rejects_compute_reference_for_another_graph(self) -> None:
        events = [json.loads(line) for line in trace_content("cpu", "CPU", "cold").splitlines()]
        for event in events:
            if event.get("event") in {"token", "top_k"}:
                event["compute"]["graph_instance"] = 2
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "other-graph-compute-ref.jsonl"
            path.write_text("".join(json.dumps(event) + "\n" for event in events), newline="")
            with self.assertRaisesRegex(GATE.MatrixError, "no matching lifecycle output read"):
                GATE.parse_trace_artifact(path)

    def test_trace_rejects_reused_compute_reference_across_steps(self) -> None:
        events = [json.loads(line) for line in trace_content("cpu", "CPU", "cold").splitlines()]
        token = next(event for event in events if event.get("event") == "token")
        top_k = next(event for event in events if event.get("event") == "top_k")
        duplicate_token = copy.deepcopy(token)
        duplicate_token["step_index"] = 1
        duplicate_token["token_id"] = 8
        duplicate_top_k = copy.deepcopy(top_k)
        duplicate_top_k["step_index"] = 1
        events.extend([duplicate_token, duplicate_top_k])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "reused-compute-ref.jsonl"
            path.write_text("".join(json.dumps(event) + "\n" for event in events), newline="")
            with self.assertRaisesRegex(GATE.MatrixError, "reuses one lifecycle compute reference"):
                GATE.parse_trace_artifact(path)

    def test_trace_accepts_distinct_runtime_minted_rows_from_one_batch_compute(self) -> None:
        events = [json.loads(line) for line in trace_content("cpu", "CPU", "cold").splitlines()]
        token = next(event for event in events if event.get("event") == "token")
        top_k = next(event for event in events if event.get("event") == "top_k")
        token["compute"]["output_count"] = 2
        top_k["compute"]["output_count"] = 2
        second_token = copy.deepcopy(token)
        second_token["step_index"] = 1
        second_token["compute"]["output_index"] = 1
        second_top_k = copy.deepcopy(top_k)
        second_top_k["step_index"] = 1
        second_top_k["compute"]["output_index"] = 1
        events.extend([second_token, second_top_k])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "batched-rows.jsonl"
            path.write_text("".join(json.dumps(event) + "\n" for event in events), newline="")
            semantics = GATE.parse_trace_artifact(path)
            self.assertEqual(semantics["steps"], [0, 1])

    def test_trace_accepts_request_local_attachment_to_a_prepared_warm_graph(self) -> None:
        events = [json.loads(line) for line in trace_content("cpu", "CPU", "reuse").splitlines()]
        created = next(event for event in events if event.get("event") == "created")
        created["event"] = "existing_graph_observed"
        created["prepare_generation"] = 3
        events = [event for event in events if event.get("event") != "prepared"]
        for sequence, event in enumerate(events[1:], start=1):
            if event.get("schema") == "openasr.ggml-graph-lifecycle.v1":
                event["sequence"] = sequence
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "warm-existing-graph.jsonl"
            path.write_text("".join(json.dumps(event) + "\n" for event in events), newline="")
            semantics = GATE.parse_trace_artifact(path)
            self.assertIn("existing_graph_observed", semantics["lifecycle_kinds"])

    def test_warm_hip_attachment_requires_fresh_native_capture_observations(self) -> None:
        source = [
            json.loads(line)
            for line in trace_content("hip", "HIP0", "reuse").splitlines()
        ]
        header = source[0]
        lifecycle = {
            (event.get("event"), event.get("compute_sequence")): copy.deepcopy(event)
            for event in source[1:]
            if event.get("schema") == "openasr.ggml-graph-lifecycle.v1"
        }
        attachment = lifecycle[("created", None)]
        attachment["event"] = "existing_graph_observed"
        attachment["prepare_generation"] = 3
        capture_before = copy.deepcopy(next(
            event
            for event in source
            if event.get("event") == "capture_state_observed"
            and event.get("phase") == "before_compute"
            and event.get("executable_present") is True
        ))
        capture_after = copy.deepcopy(next(
            event
            for event in source
            if event.get("event") == "capture_state_observed"
            and event.get("phase") == "after_compute"
            and event.get("executable_present") is True
        ))
        capture_observed = lifecycle[("capture_executable_created", None)]
        capture_observed["event"] = "capture_executable_observed"
        capture_observed["last_change"] = capture_observed.pop("change")
        warm_events = [
            header,
            attachment,
            lifecycle[("input_write", None)],
            capture_before,
            capture_observed,
            lifecycle[("compute_started", 2)],
            capture_after,
            lifecycle[("compute_completed", 2)],
            lifecycle[("output_read", 2)],
            *[
                copy.deepcopy(event)
                for event in source[1:]
                if event.get("schema") == GATE.TOKEN_TRACE_SCHEMA
            ],
        ]
        for sequence, event in enumerate(warm_events[1:], start=1):
            if event.get("schema") == "openasr.ggml-graph-lifecycle.v1":
                event["sequence"] = sequence
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "warm-hip-capture.jsonl"
            path.write_text("".join(json.dumps(event) + "\n" for event in warm_events), newline="")
            semantics = GATE.parse_trace_artifact(path)
            GATE._require_trace_capture_policy(path, semantics, "enabled")

            missing_observation = [
                event
                for event in warm_events
                if event.get("event") != "capture_executable_observed"
            ]
            for sequence, event in enumerate(missing_observation[1:], start=1):
                if event.get("schema") == "openasr.ggml-graph-lifecycle.v1":
                    event["sequence"] = sequence
            path.write_text(
                "".join(json.dumps(event) + "\n" for event in missing_observation), newline="")
            with self.assertRaisesRegex(GATE.MatrixError, "capture generation was not observed"):
                GATE.parse_trace_artifact(path)

    def test_trace_rejects_unbounded_or_non_runtime_selection_index(self) -> None:
        events = [json.loads(line) for line in trace_content("cpu", "CPU", "cold").splitlines()]
        for event in events:
            if event.get("event") in {"token", "top_k"}:
                event["compute"]["output_index"] = 1
                event["compute"]["output_count"] = 1
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "unbounded-row.jsonl"
            path.write_text("".join(json.dumps(event) + "\n" for event in events), newline="")
            with self.assertRaisesRegex(GATE.MatrixError, "strict compute reference"):
                GATE.parse_trace_artifact(path)

    def test_f32_trace_accepts_short_json_but_rejects_one_ulp_inconsistency(self) -> None:
        def f32(value):
            return struct.unpack("<f", struct.pack("<f", value))[0]

        def next_f32(value):
            bits = struct.unpack("<I", struct.pack("<f", value))[0]
            return struct.unpack("<f", struct.pack("<I", bits + 1))[0]
        first, second = f32(1.2345679), f32(0.2345679)
        margin = f32(first - second)
        self.assertNotEqual(first, 1.2345679)
        self.assertNotEqual(first - second, margin)
        cell = next(cell for cell in self.project()["cells"] if cell["provider"] == "cuda")
        for mutation in (None, "topk", "margin", "summary"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                receipt = self.receipt(cell, "token_transcript", "cold")
                paths = self.write_token_traces(root, receipt)
                summary = {"top_k": [{"token_id": 7, "value": first}], "top1_top2_margin": margin}
                if mutation == "summary":
                    summary["top_k"][0]["value"] = next_f32(first)
                parsed = {}
                for path in paths:
                    events = [json.loads(line) for line in path.read_text().splitlines()]
                    for event in events:
                        if event["event"] == "logits":
                            event["values"][7:9] = [1.2345679, 0.2345679]
                        elif event["event"] == "top_k":
                            event["items"] = [{"token_id": 7, "value": first}, {"token_id": 8, "value": second}]
                            event["top1_top2_margin"] = margin
                            if mutation == "topk":
                                event["items"][0]["value"] = next_f32(first)
                            elif mutation == "margin":
                                event["top1_top2_margin"] = next_f32(margin)
                    path.write_text("".join(json.dumps(event) + "\n" for event in events), newline="")
                    if path.name.startswith("logits-"):
                        parsed["logits"] = GATE.parse_full_logits_artifact(path)
                    else:
                        parsed["tokens"] = GATE.parse_trace_artifact(path)
                def validate():
                    GATE._require_full_logits_match(root / "receipt.json", parsed["tokens"], parsed["logits"], "first_maximum", summary)
                if mutation is None:
                    validate()
                else:
                    with self.assertRaisesRegex(GATE.MatrixError, "top-k"):
                        validate()

    def test_full_logits_rejects_nonfinite_or_unrepresentable_f32_values(self) -> None:
        for value in (1e40, float("inf"), float("nan"), True):
            with self.subTest(value=value), tempfile.TemporaryDirectory() as temp:
                events = [json.loads(line) for line in logits_content("cuda", "test-cuda", "cold").splitlines()]
                events[1]["values"][0] = value
                path = Path(temp) / "invalid-f32.jsonl"
                path.write_text("".join(json.dumps(event) + "\n" for event in events), newline="")
                with self.assertRaises(GATE.MatrixError):
                    GATE.parse_full_logits_artifact(path)

    def test_full_logits_rejects_empty_arbitrary_and_incomplete_rows(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name, content in (("empty", ""), ("arbitrary", "not-json\n")):
                path = root / f"{name}.jsonl"
                path.write_text(content, newline="")
                with self.subTest(name=name), self.assertRaises(GATE.MatrixError):
                    GATE.parse_full_logits_artifact(path)
            events = [
                json.loads(line)
                for line in logits_content("cuda", "test-cuda", "cold").splitlines()
            ]
            events[1]["vocab_size"] += 1
            path = root / "wrong-vocab.jsonl"
            path.write_text("".join(json.dumps(event) + "\n" for event in events), newline="")
            with self.assertRaisesRegex(GATE.MatrixError, "invalid or incomplete"):
                GATE.parse_full_logits_artifact(path)

    def test_full_logits_rejects_cross_run_compute_and_oracle_splicing(self) -> None:
        matrix = self.project()
        cell = next(cell for cell in matrix["cells"] if cell["provider"] == "cuda")
        for mutation, expected in (
            ("run", "disagree on run_id"),
            ("process_nonce", "disagree on process_nonce"),
            ("process_id", "disagree on process_id"),
            ("compute", "different compute"),
            ("oracle", "family oracle"),
        ):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                receipt = self.receipt(cell, "token_transcript", "cold")
                receipt_path = root / "receipt.json"
                traces = self.write_token_traces(root, receipt)
                logits_path = next(path for path in traces if path.name.startswith("logits-"))
                events = [json.loads(line) for line in logits_path.read_text().splitlines()]
                if mutation == "run":
                    events[0]["run_id"] = "f" * 32
                elif mutation == "process_nonce":
                    events[0]["process_nonce"] = "f" * 32
                elif mutation == "process_id":
                    events[0]["process_id"] += 1
                elif mutation == "compute":
                    events[1]["compute"]["output_generation"] += 1
                else:
                    events[1]["values"][8] = 2.0
                content = "".join(json.dumps(event) + "\n" for event in events)
                logits_path.write_text(content, newline="")
                receipt["evidence"]["trace"]["logits"]["sha256"] = hashlib.sha256(
                    content.encode()
                ).hexdigest()
                receipt_path.write_text(json.dumps(receipt), newline="")
                with self.assertRaisesRegex(GATE.MatrixError, expected):
                    GATE.closed_receipt_keys(
                        matrix,
                        [receipt_path],
                        **self.bind_kwargs(traces),
                    )

    def test_exact_lane_cold_and_reuse_require_same_process_and_distinct_requests(self) -> None:
        matrix = self.project()
        cell = next(cell for cell in matrix["cells"] if cell["provider"] == "cuda")
        for field, value, expected in (
            ("process_nonce", "f" * 32, "same process"),
            (
                "run_id",
                self.trace_run_id(cell, "cold"),
                "request identity",
            ),
        ):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                cold = self.receipt(cell, "token_transcript", "cold")
                reuse = self.receipt(cell, "token_transcript", "reuse")
                traces = [
                    *self.write_token_traces(root, cold),
                    *self.write_token_traces(root, reuse),
                ]
                for path in traces[2:]:
                    events = [json.loads(line) for line in path.read_text().splitlines()]
                    events[0][field] = value
                    content = "".join(json.dumps(event) + "\n" for event in events)
                    path.write_text(content, newline="")
                    trace_key = (
                        "logits"
                        if events[0]["schema"] == GATE.FULL_LOGITS_TRACE_SCHEMA
                        else "token_trace"
                    )
                    reuse["evidence"]["trace"][trace_key]["sha256"] = hashlib.sha256(
                        content.encode()
                    ).hexdigest()
                cold_path = root / "cold-receipt.json"
                reuse_path = root / "reuse-receipt.json"
                cold_path.write_text(json.dumps(cold), newline="")
                reuse_path.write_text(json.dumps(reuse), newline="")
                with self.assertRaisesRegex(GATE.MatrixError, expected):
                    GATE.closed_receipt_keys(
                        matrix,
                        [cold_path, reuse_path],
                        **self.bind_kwargs(traces),
                    )

    def test_full_logits_rejects_row_partition_that_exceeds_native_readback(self) -> None:
        matrix = self.project()
        cell = next(cell for cell in matrix["cells"] if cell["provider"] == "cuda")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            receipt = self.receipt(cell, "token_transcript", "cold")
            receipt_path = root / "receipt.json"
            traces = self.write_token_traces(root, receipt)
            for path in traces:
                events = [json.loads(line) for line in path.read_text().splitlines()]
                for event in events:
                    if event.get("event") in {"token", "top_k", "logits"}:
                        event["compute"]["output_count"] = 2
                content = "".join(json.dumps(event) + "\n" for event in events)
                path.write_text(content, newline="")
                trace = receipt["evidence"]["trace"]
                key = "logits" if path.name.startswith("logits-") else "token_trace"
                trace[key]["sha256"] = hashlib.sha256(content.encode()).hexdigest()
            receipt_path.write_text(json.dumps(receipt), newline="")
            with self.assertRaisesRegex(GATE.MatrixError, "native output read size"):
                GATE.closed_receipt_keys(
                    matrix,
                    [receipt_path],
                    **self.bind_kwargs(traces),
                )

    def test_trace_rejects_unobserved_capture_executable_generation(self) -> None:
        events = [json.loads(line) for line in trace_content("hip", "HIP0", "reuse").splitlines()]
        compute = next(event for event in events if event["event"] == "compute_started")
        compute["capture_executable_generation"] = 77
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "fabricated-capture.jsonl"
            path.write_text("".join(json.dumps(event) + "\n" for event in events), newline="")
            with self.assertRaisesRegex(GATE.MatrixError, "not observed from a backend API"):
                GATE.parse_trace_artifact(path)

    def test_capture_policy_requires_native_generation_and_later_consumption(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            hip_path = Path(temp) / "hip-capture.jsonl"
            hip_path.write_text(trace_content("hip", "HIP0", "reuse"), newline="")
            hip = GATE.parse_trace_artifact(hip_path)
            self.assertEqual(hip["capture_state_modes"], {(True, True, True)})
            self.assertTrue(hip["capture_generation_observed"])
            self.assertTrue(hip["capture_generation_consumed"])
            GATE._require_trace_capture_policy(hip_path, hip, "enabled")
            with self.assertRaisesRegex(GATE.MatrixError, "lacks observed native disablement"):
                GATE._require_trace_capture_policy(hip_path, hip, "disabled")

            cpu_path = Path(temp) / "cpu-no-capture.jsonl"
            cpu_path.write_text(trace_content("cpu", "CPU", "cold"), newline="")
            cpu = GATE.parse_trace_artifact(cpu_path)
            self.assertFalse(cpu["capture_generation_observed"])
            self.assertFalse(cpu["capture_generation_consumed"])
            GATE._require_trace_capture_policy(cpu_path, cpu, "unsupported")
            with self.assertRaisesRegex(GATE.MatrixError, "lacks observed native enablement"):
                GATE._require_trace_capture_policy(cpu_path, cpu, "enabled")

    def test_capture_enabled_lane_allows_one_shot_graph_when_another_graph_consumes(self) -> None:
        events = [json.loads(line) for line in trace_content("hip", "HIP0", "reuse").splitlines()]
        token_start = next(
            index
            for index, event in enumerate(events)
            if event.get("event") in {"token", "top_k"}
        )
        one_shot_graph = [
            {"schema": "openasr.ggml-graph-lifecycle.v1", "provider": "hip", "device": "HIP0", "graph_instance": 20, "graph_generation": 21, "event": "created", "scheduler_enabled": False},
            {"schema": "openasr.ggml-graph-lifecycle.v1", "provider": "hip", "device": "HIP0", "graph_instance": 20, "graph_generation": 21, "event": "prepared", "prepare_generation": 22},
            {"schema": "openasr.ggml-graph-lifecycle.v1", "provider": "hip", "device": "HIP0", "graph_instance": 20, "graph_generation": 21, "event": "input_write", "input_generation": 23, "bytes": 16},
            {"schema": "openasr.ggml-graph-lifecycle.v1", "provider": "hip", "device": "HIP0", "graph_instance": 20, "graph_generation": 21, "event": "capture_state_observed", "phase": "before_compute", "capture_supported": True, "graph_tracked": True, "capture_enabled": True, "executable_present": False},
            {"schema": "openasr.ggml-graph-lifecycle.v1", "provider": "hip", "device": "HIP0", "graph_instance": 20, "graph_generation": 21, "event": "compute_started", "compute_sequence": 1, "prepare_generation": 22, "input_generation_consumed": 23},
            {"schema": "openasr.ggml-graph-lifecycle.v1", "provider": "hip", "device": "HIP0", "graph_instance": 20, "graph_generation": 21, "event": "capture_state_observed", "phase": "after_compute", "capture_supported": True, "graph_tracked": True, "capture_enabled": True, "executable_present": True},
            {"schema": "openasr.ggml-graph-lifecycle.v1", "provider": "hip", "device": "HIP0", "graph_instance": 20, "graph_generation": 21, "event": "capture_executable_created", "capture_executable_generation": 24, "change": "instantiated"},
            {"schema": "openasr.ggml-graph-lifecycle.v1", "provider": "hip", "device": "HIP0", "graph_instance": 20, "graph_generation": 21, "event": "compute_completed", "compute_sequence": 1, "output_generation": 25},
            {"schema": "openasr.ggml-graph-lifecycle.v1", "provider": "hip", "device": "HIP0", "graph_instance": 20, "graph_generation": 21, "event": "output_read", "compute_sequence": 1, "output_generation_consumed": 25, "bytes": 36},
        ]
        events[token_start:token_start] = one_shot_graph
        sequence = 0
        for event in events:
            if event.get("schema") == "openasr.ggml-graph-lifecycle.v1":
                sequence += 1
                event["sequence"] = sequence

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "hip-capture-with-one-shot-graph.jsonl"
            path.write_text("".join(json.dumps(event) + "\n" for event in events), newline="")
            semantics = GATE.parse_trace_artifact(path)
            self.assertEqual(semantics["computed_graph_count"], 2)
            self.assertEqual(semantics["capture_state_graph_count"], 2)
            self.assertTrue(semantics["capture_generation_consumed"])
            GATE._require_trace_capture_policy(path, semantics, "enabled")

            # The encoder/prefill path opts out in the native cgraph. Bind
            # both ABI observations and the drop of that exact generation.
            events = [event for event in events if not (
                event.get("graph_instance") == 20
                and event["event"] == "capture_executable_created"
            )]
            for event in events:
                if event.get("graph_instance") == 20 and event["event"] == "capture_state_observed":
                    event.update(graph_tracked=False, executable_present=False)
                    del event["capture_enabled"]
            events.append({
                "schema": "openasr.ggml-graph-lifecycle.v1", "event": "dropped",
                "graph_instance": 20, "graph_generation": 21, "sequence": sequence + 1,
                "provider": "hip", "device": "HIP0",
            })

            def validate(rows):
                path.write_text("".join(json.dumps(row) + "\n" for row in rows), newline="")
                summary = GATE.parse_trace_artifact(path)
                GATE._require_trace_capture_policy(path, summary, "enabled")

            validate(events)
            # Bind output to the successful first compute. Starting a replay,
            # then abandoning or poisoning it, cannot prove consumption.
            for poison in (False, True):
                partial = []
                for event in events:
                    if event.get("graph_instance") == 1 and event["sequence"] > 12:
                        continue
                    if "compute" in event:
                        event = {**event, "compute": {
                            **event["compute"], "compute_sequence": 1, "output_generation": 5,
                        }}
                    partial.append(event)
                    if poison and event.get("sequence") == 12:
                        partial.append({
                            "schema": "openasr.ggml-graph-lifecycle.v1", "event": "poisoned",
                            "graph_instance": 1, "graph_generation": 2, "sequence": 13,
                            "provider": "hip", "device": "HIP0", "reason": "compute_failed",
                        })
                with self.subTest(poison=poison), self.assertRaises(GATE.MatrixError):
                    validate(partial)
            for phase in ("before_compute", "after_compute", "dropped"):
                with self.subTest(missing=phase), self.assertRaises(GATE.MatrixError):
                    validate([event for event in events if not (
                        event.get("graph_instance") == 20
                        and event.get("phase", event["event"]) == phase
                    )])
            for change in ({"event": "existing_graph_observed"}, {"scheduler_enabled": True}):
                with self.subTest(change=change), self.assertRaises(GATE.MatrixError):
                    validate([
                        {**event, **change}
                        if event.get("graph_instance") == 20 and event["event"] == "created"
                        else event for event in events
                    ])

    def test_capture_disabled_policy_requires_observed_native_disablement(self) -> None:
        events = [json.loads(line) for line in trace_content("hip", "HIP0", "reuse").splitlines()]
        events = [
            event
            for event in events
            if event.get("event") != "capture_executable_created"
            and not (
                event.get("schema") == "openasr.ggml-graph-lifecycle.v1"
                and event.get("sequence", 0) >= 10
            )
        ]
        for event in events:
            if event.get("event") == "capture_state_observed":
                event["graph_tracked"] = True
                event["capture_enabled"] = False
                event["executable_present"] = False
            if event.get("event") in {"token", "top_k"}:
                event["compute"]["compute_sequence"] = 1
                event["compute"]["output_generation"] = 5
        for sequence, event in enumerate(events[1:], start=1):
            if event.get("schema") == "openasr.ggml-graph-lifecycle.v1":
                event["sequence"] = sequence
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "hip-capture-disabled.jsonl"
            path.write_text("".join(json.dumps(event) + "\n" for event in events), newline="")
            semantics = GATE.parse_trace_artifact(path)
            GATE._require_trace_capture_policy(path, semantics, "disabled")

    def test_trace_rejects_capture_generation_without_observed_enablement(self) -> None:
        events = [json.loads(line) for line in trace_content("hip", "HIP0", "reuse").splitlines()]
        events = [event for event in events if event.get("event") != "capture_state_observed"]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "capture-without-native-state.jsonl"
            path.write_text("".join(json.dumps(event) + "\n" for event in events), newline="")
            with self.assertRaisesRegex(GATE.MatrixError, "invalid capture executable generation"):
                GATE.parse_trace_artifact(path)

    def test_preexisting_capture_is_observed_before_the_compute_that_consumes_it(self) -> None:
        events = [json.loads(line) for line in trace_content("hip", "HIP0", "reuse").splitlines()]
        header = events[0]
        trace_events = [event for event in events[1:] if event.get("schema") != "openasr.ggml-graph-lifecycle.v1"]
        lifecycle = [event for event in events[1:] if event.get("schema") == "openasr.ggml-graph-lifecycle.v1"]
        first_compute = next(event for event in lifecycle if event.get("event") == "compute_started")
        state = next(
            event
            for event in lifecycle
            if event.get("event") == "capture_state_observed"
            and event.get("phase") == "before_compute"
        )
        state["graph_tracked"] = True
        state["capture_enabled"] = True
        state["executable_present"] = True
        capture = next(event for event in lifecycle if event.get("event") == "capture_executable_created")
        capture["event"] = "capture_executable_observed"
        capture["last_change"] = capture.pop("change")
        first_compute["capture_executable_generation"] = capture["capture_executable_generation"]
        created = next(event for event in lifecycle if event.get("event") == "created")
        prepared = next(event for event in lifecycle if event.get("event") == "prepared")
        first_input = next(
            event
            for event in lifecycle
            if event.get("event") == "input_write" and event.get("input_generation") == 4
        )
        moved = {id(event) for event in (created, prepared, first_input, state, capture, first_compute)}
        tail = [event for event in lifecycle if id(event) not in moved]
        ordered = [created, prepared, first_input, state, capture, first_compute, *tail]
        for sequence, event in enumerate(ordered, start=1):
            event["sequence"] = sequence
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "preexisting-capture.jsonl"
            path.write_text(
                "".join(json.dumps(event) + "\n" for event in [header, *ordered, *trace_events]), newline="")
            semantics = GATE.parse_trace_artifact(path)
            self.assertTrue(semantics["capture_generation_consumed"])
            GATE._require_trace_capture_policy(path, semantics, "enabled")

    def test_trace_rejects_capture_generation_without_native_change_kind(self) -> None:
        events = [json.loads(line) for line in trace_content("hip", "HIP0", "reuse").splitlines()]
        capture = next(event for event in events if event["event"] == "capture_executable_created")
        capture.pop("change")
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "capture-without-change.jsonl"
            path.write_text("".join(json.dumps(event) + "\n" for event in events), newline="")
            with self.assertRaisesRegex(GATE.MatrixError, "unknown or missing fields"):
                GATE.parse_trace_artifact(path)

    def test_trace_rejects_non_monotonic_lifecycle_sequence(self) -> None:
        events = [json.loads(line) for line in trace_content("cpu", "CPU", "cold").splitlines()]
        completed = next(event for event in events if event["event"] == "compute_completed")
        completed["sequence"] = 2
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "reordered-lifecycle.jsonl"
            path.write_text("".join(json.dumps(event) + "\n" for event in events), newline="")
            with self.assertRaisesRegex(GATE.MatrixError, "strictly increasing"):
                GATE.parse_trace_artifact(path)

    def test_trace_rejects_stale_output_generation_after_later_compute(self) -> None:
        events = [json.loads(line) for line in trace_content("cpu", "CPU", "reuse").splitlines()]
        output_index = next(index for index, event in enumerate(events) if event["event"] == "output_read")
        stale_output = events[output_index]
        stale_output["sequence"] = 9
        events[output_index:output_index] = [
            {"schema": "openasr.ggml-graph-lifecycle.v1", "sequence": 6, "provider": "cpu", "device": "CPU", "graph_instance": 1, "graph_generation": 2, "event": "input_write", "input_generation": 6, "bytes": 16},
            {"schema": "openasr.ggml-graph-lifecycle.v1", "sequence": 7, "provider": "cpu", "device": "CPU", "graph_instance": 1, "graph_generation": 2, "event": "compute_started", "compute_sequence": 2, "prepare_generation": 3, "input_generation_consumed": 6},
            {"schema": "openasr.ggml-graph-lifecycle.v1", "sequence": 8, "provider": "cpu", "device": "CPU", "graph_instance": 1, "graph_generation": 2, "event": "compute_completed", "compute_sequence": 2, "output_generation": 7},
        ]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "stale-output.jsonl"
            path.write_text("".join(json.dumps(event) + "\n" for event in events), newline="")
            with self.assertRaisesRegex(GATE.MatrixError, "completed output generation"):
                GATE.parse_trace_artifact(path)

    def test_trace_rejects_unbounded_actual_device_facts(self) -> None:
        events = [json.loads(line) for line in trace_content("vulkan", "Vulkan0", "cold").splitlines()]
        events[0]["actual_device"]["description"] = "x" * 257
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "unbounded-device.jsonl"
            path.write_text("".join(json.dumps(event) + "\n" for event in events), newline="")
            with self.assertRaisesRegex(GATE.MatrixError, "bounded live actual-device"):
                GATE.parse_trace_artifact(path)


if __name__ == "__main__":
    unittest.main()
