import copy
import unittest
from unittest.mock import patch

from backend_catalog import BackendCatalogError, release_deployment_transition, verify_backend_compatibility
import preview_backend_catalog_0493 as recovery


class CatalogRecoveryTest(unittest.TestCase):
    def setUp(self):
        def entry(index, version, fingerprint):
            return {
                "id": f"cuda-{fingerprint[:12]}-{index}",
                "version": version,
                "vendor": "cuda",
                "targets": [f"sm_{index}"],
                "host_abi": {"schema_version": 3, "fingerprint": fingerprint},
                "min_cli_version": version,
                "activation": {"state": "published-inert" if version != "0.2.3" else "local-trial"},
                "files": [{"sha256": "a" * 64, "url": f"https://example.test/{version}/{index}.dll"}],
            }

        self.archive = {"backends": [entry(i, "0.1.41", recovery.HISTORICAL_ABI) for i in range(21)]}
        self.current = {
            "generated_at": "2026-12-16T00:00:00Z",
            "models": [{"id": "model-v1"}],
            "backends": [
                *(entry(i, "0.2.0", recovery.HISTORICAL_ABI) for i in range(21)),
                entry(1, "0.2.2", "b" * 64),
                entry(1, "0.2.3", "c" * 64),
            ],
        }
        digests = patch.multiple(
            recovery,
            REPLACED_ENTRIES_SHA256=recovery._slot_sha256(recovery._historical_slot(self.current)),
            RESTORED_ENTRIES_SHA256=recovery._slot_sha256(recovery._historical_slot(self.archive)),
        )
        self.addCleanup(digests.stop)
        digests.start()

    def test_exact_recovery_requires_its_own_gate(self):
        candidate = recovery.recovery_preview(self.current, self.archive)
        recovery.verify_recovery(self.current, candidate)
        self.assertEqual(candidate["backends"][21:], self.current["backends"][21:])
        with self.assertRaisesRegex(BackendCatalogError, "changed its published lookup"):
            verify_backend_compatibility(self.current, candidate, release=True)

    def test_rejects_revoked_or_drifted_old_entries(self):
        for field, value in [
            ("activation", {"state": "revoked"}),
            ("min_cli_version", "0.2.1"),
        ]:
            with self.subTest(field=field):
                changed = copy.deepcopy(self.current)
                changed["backends"][0][field] = value
                with self.assertRaisesRegex(BackendCatalogError, "differs from the signed original"):
                    recovery.recovery_preview(changed, self.archive)

    def test_rejects_wrong_payload_other_abi_and_extra_contents(self):
        candidate = recovery.recovery_preview(self.current, self.archive)
        for index in (0, 21, 22):
            with self.subTest(index=index):
                changed = copy.deepcopy(candidate)
                changed["backends"][index]["files"][0]["sha256"] = "d" * 64
                with self.assertRaises(BackendCatalogError):
                    recovery.verify_recovery(self.current, changed)
        with self.assertRaisesRegex(BackendCatalogError, "outside the exact 21 entries"):
            recovery.verify_recovery(self.current, {**candidate, "models": []})
        with self.assertRaisesRegex(BackendCatalogError, "outside the exact 21 entries"):
            recovery.verify_recovery(
                self.current, {**candidate, "backends": candidate["backends"][:-1]}
            )

    def test_release_transition_keeps_legacy_bindings(self):
        self.assertEqual(release_deployment_transition("0.2.2"), "published-inert")
        self.assertEqual(release_deployment_transition("0.2.3"), "initial-publication")
