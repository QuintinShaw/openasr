import json
from pathlib import Path
import tomllib
import unittest


ROOT = Path(__file__).resolve().parents[2]


class PluginBuildContractTest(unittest.TestCase):
    def test_release_matrix_uses_matching_core_build_features(self):
        core = tomllib.loads((ROOT / "crates/openasr-core/Cargo.toml").read_text())
        builder = tomllib.loads((ROOT / "crates/openasr-plugin-build/Cargo.toml").read_text())
        self.assertEqual(builder["package"]["build"], "../openasr-core/build.rs")
        for feature in ("default", "openmp", "cuda", "hip", "vulkan"):
            self.assertEqual(builder["features"][feature], core["features"][feature])

        rows = json.loads((ROOT / "tooling/release-manifest/release_binaries_matrix.json").read_text())
        plugins = [row for row in rows if row.get("distribution") == "plugin"]
        self.assertTrue(plugins)
        for row in plugins:
            with self.subTest(target=row["target"]):
                self.assertTrue(row["os"].startswith("windows-"))
                self.assertTrue(row["target"].startswith("x86_64-pc-windows-msvc-"))
                self.assertFalse(row.get("rust_target"))
                self.assertEqual(row["features"], row["provider"])
                self.assertIn(row["provider"], ("cuda", "hip", "vulkan"))


if __name__ == "__main__":
    unittest.main()
