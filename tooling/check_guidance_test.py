import tempfile
import unittest
from pathlib import Path

if __package__:
    from .check_guidance import CONTRACT, GUIDES, check
else:
    from check_guidance import CONTRACT, GUIDES, check


class GuidanceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        policy = self.root / CONTRACT
        policy.parent.mkdir(parents=True)
        policy.write_text("AGENTS.md\n\nRetiredApi\n")
        (self.root / "AGENTS.md").write_text("CurrentApi")
        base = self.root / GUIDES
        base.mkdir(parents=True)
        self.guide = base / "workflows.md"
        self.example = "```sh\n" + "".join(
            f"openasr {cmd} clip.wav --offline\n" for cmd in ("align", "transcribe", "live")
        ) + "```\n"
        self.guide.write_text(self.example)
        (base / "first-transcription.md").write_text(self.example)
        (base / "http-api.md").write_text("HTTP reference")

    def test_valid(self):
        self.assertEqual(check(self.root), [])

    def test_retired(self):
        (self.root / "AGENTS.md").write_text("use RetiredApi")
        self.assertIn("RetiredApi", check(self.root)[0])

    def test_unsafe_or_missing_example(self):
        for flag in ("", "--yes", "--offline -y", "# --offline", "&& echo --offline", "-- --offline"):
            self.guide.write_text(self.example.replace("--offline", flag, 1))
            self.assertTrue(check(self.root), flag)
        self.guide.write_text(self.example + "```sh\nenv X=x openasr align input\n```\n")
        self.assertTrue(check(self.root))
        self.guide.write_text("no commands")
        self.assertTrue(check(self.root))

    def test_missing_embedded_guide(self):
        self.guide.unlink()
        with self.assertRaises(FileNotFoundError):
            check(self.root)

    def test_nested_guide_checks_cross_file_anchors(self):
        guide = self.root / "tooling/example/README.md"
        guide.parent.mkdir(parents=True)
        guide.write_text("[policy](../../AGENTS.md#policy)")
        self.assertTrue(any("broken anchor" in e for e in check(self.root)))
        (self.root / "AGENTS.md").write_text("## Policy")
        self.assertEqual(check(self.root), [])

    def test_broken_internal_link_and_anchor(self):
        (self.root / "README.md").write_text("# Top\n\n## Step 1 — Setup\n\nSee [ok](#step-1--setup)\n")
        self.assertEqual(check(self.root), [])

        (self.root / "README.md").write_text("# Top\n\nSee [bad](missing.md)\n")
        self.assertTrue(any("broken link target" in e for e in check(self.root)))

        (self.root / "README.md").write_text("# Top\n\nSee [bad](#nonexistent)\n")
        self.assertTrue(any("broken local anchor" in e for e in check(self.root)))

        (self.root / "README.md").write_text("# Top\n\nSee [escape](../../issues)\n")
        self.assertTrue(any("escapes repository root" in e for e in check(self.root)))
