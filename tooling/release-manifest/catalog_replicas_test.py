"""Exercise release scripts offline, including partial rollout and retry."""
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class CatalogReplicas(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.env = {"PATH": f"{self.base}:{os.defpath}"}
        self.log = self.base / "seen"

    def executable(self, path, script):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/bin/sh\nset -eu\n" + script)
        path.chmod(0o700)

    def test_serve_both_files_without_redirects_before_binding(self):
        self.executable(self.base / "sleep", ":\n")
        self.executable(self.base / "curl", r"""
while [ "$1" != '--output' ]; do shift; done
file=$2
for url in "$@"; do :; done
echo "$url" >>seen
case "$url" in
  *signature.json*) cp sig "$file" ;;
  *) cp catalog "$file" ;;
esac
case "$url" in
  https://catalog.openasr.cn/v1/catalog.signature.json)
    case "$FAULT" in
      redirect) echo 302; exit 0 ;;
      stale) echo previous >"$file" ;;
      retry) if [ ! -e tried ]; then touch tried; echo previous >"$file"; fi ;;
    esac ;;
esac
echo 200
""")
        for name in ("catalog", "sig"):
            (self.base / name).write_text(name)
        for fault in ("redirect", "stale", "retry"):
            with self.subTest(fault=fault):
                self.log.write_text("")
                result = subprocess.run(
                    [ROOT / "scripts/verify-catalog-endpoints.sh", "catalog", "sig"],
                    cwd=self.base, env=dict(self.env, FAULT=fault), capture_output=True,
                    timeout=20,
                )
                self.assertEqual(result.returncode == 0, fault == "retry")
                requests = self.log.read_text().splitlines()
                self.assertIn("https://catalog.openasr.org/v1/catalog.json", requests)
                self.assertIn("https://catalog.openasr.org/v1/catalog.signature.json", requests)
                self.assertIn("https://catalog.openasr.cn/v1/catalog.json", requests)
                self.assertGreaterEqual(requests.count(
                    "https://catalog.openasr.cn/v1/catalog.signature.json"), 2)

    def test_probe_edgeone_requires_exact_fresh_and_cached_pairs(self):
        self.executable(self.base / "curl", r"""
[ "$1" = --disable ]
while [ "$1" != '--output' ]; do shift; done
file=$2
for url in "$@"; do :; done
echo "$url" >>seen
case "$url" in
  *signature.json*) cp sig "$file" ;;
  *) cp catalog "$file" ;;
esac
case "$FAULT:$url" in
  redirect:*catalog.json) echo 302; exit 0 ;;
  stale:*catalog.json\?*) echo previous >"$file" ;;
  signature:*signature.json\?*) echo ' ' >>"$file" ;;
  timeout:*signature.json) exit 28 ;;
  missing:*signature.json) echo 404; exit 0 ;;
  newer:*catalog.json) echo changed >"$file" ;;
  newer:*signature.json) echo '{"catalog_epoch":11}' >"$file" ;;
esac
echo 200
""")
        (self.base / "catalog").write_text("candidate")
        (self.base / "sig").write_text('{"catalog_epoch":10}')
        for fault in ("none", "redirect", "stale", "signature", "timeout", "missing", "newer"):
            with self.subTest(fault=fault):
                self.log.write_text("")
                result = subprocess.run(
                    [ROOT / "scripts/verify-catalog-endpoints.sh", "catalog", "sig", "--probe-edgeone"],
                    cwd=self.base, env=dict(self.env, FAULT=fault, GITHUB_RUN_ID="42"),
                    capture_output=True, text=True, timeout=10,
                )
                self.assertEqual(self.log.read_text().splitlines(), [
                    f"https://catalog.openasr.cn/v1/{name}{suffix}"
                    for suffix in ("?cb=probe-42-1", "")
                    for name in ("catalog.json", "catalog.signature.json")
                ])
                if fault == "newer":
                    self.assertEqual(result.returncode, 2)
                    self.assertIn("higher catalog epoch", result.stderr)
                    self.assertFalse(result.stdout)
                else:
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(result.stdout.strip(), "current" if fault == "none" else "deploy")

    @unittest.skipUnless(shutil.which("jq"), "release host uses jq")
    def test_deploy_never_creates_a_missing_project_or_logs_credentials(self):
        target = self.base / "scripts/deploy-catalog-edgeone.sh"
        target.parent.mkdir()
        shutil.copy2(ROOT / "scripts" / target.name, target)
        cli = self.base / "cloudflare/catalog/node_modules/.bin/edgeone"
        self.executable(cli, r"""
echo "$*" >>seen
echo "$EDGEONE_PAGES_API_TOKEN" >&2
if [ "$2" = link ]; then
  case "$*" in *"--mode link_existing"*"--skip-env-sync"*) ;; *) exit 1 ;; esac
else
  echo "Deploying site ($EDGEONE_PAGES_API_TOKEN)"
  [ "$2" = deploy ] && [ "$EDGEONE_PAGES_API_REGION" = china ] || exit 1
  case "$*" in *"--env production"*"--area overseas"*"--skip-ai-gateway-sync"*) ;; *) exit 1 ;; esac
fi
case "$RESOLVED" in
  missing) exit 0 ;;
  conflicting) echo '{"status":"error","projectId":"other"}'; RESOLVED=ours ;;
esac
printf '{"status":"success","projectId":"%s"}\n' "$RESOLVED"
""")
        (self.base / "site/edge-functions").mkdir(parents=True)
        (self.base / "site/edge-functions/[[default]].js").touch()
        for secret, resolved, expected in (("", "ours", False), ("private-test", "other", False),
                                           ("private-test", "missing", False),
                                           ("private-test", "ours", True),
                                           ("private-test", "conflicting", False)):
            self.log.write_text("")
            result = subprocess.run(
                [target, self.base], cwd=self.base, capture_output=True, timeout=10,
                env=dict(self.env, PATH=os.environ["PATH"], RESOLVED=resolved,
                         EDGEONE_PAGES_API_TOKEN=secret, EDGEONE_CATALOG_PROJECT_ID="ours")
            )
            self.assertEqual(result.returncode == 0, expected)
            self.assertNotIn(b"private-test", result.stdout + result.stderr)
            self.assertEqual("makers deploy" in self.log.read_text(), expected)

    def test_transient_lookup_only_and_redacted_diagnostics(self):
        target = ROOT / "scripts/deploy-catalog-edgeone.sh"
        (self.base / "scripts").mkdir()
        script = self.base / "scripts" / target.name
        shutil.copy2(target, script)
        (self.base / "site/edge-functions").mkdir(parents=True)
        (self.base / "site/edge-functions/[[default]].js").touch()
        self.executable(self.base / "cloudflare/catalog/node_modules/.bin/edgeone", r"""
echo "$2" >>seen
case "$RESOLVED-$2" in
  transient-link) if [ "$(wc -l <seen)" -eq 1 ]; then echo ECONNRESET >&2; exit 1; fi ;;
  timeout-deploy) echo "ETIMEDOUT $EDGEONE_PAGES_API_TOKEN" >&2; exit 1 ;;
  partial-link) mkdir .edgeone; echo EAI_AGAIN >&2; exit 1 ;;
  denied-link) echo "401 $EDGEONE_PAGES_API_TOKEN" >&2; exit 1 ;;
  duplicate-link) echo '{"status":"success","projectId":"other","projectId":"ours"}'; exit ;;
esac
echo '{"status":"success","projectId":"ours"}'
""")
        for mode, calls, status in (("transient", ["link", "link", "deploy"], 0),
                                    ("timeout", ["link", "deploy"], 1),
                                    ("denied", ["link"], 1),
                                    ("duplicate", ["link"], 1),
                                    ("partial", ["link"], 1)):
            self.log.write_text("")
            result = subprocess.run(
                [script, self.base], cwd=self.base, capture_output=True, timeout=12,
                env=dict(self.env, PATH=os.environ["PATH"], RESOLVED=mode,
                         EDGEONE_PAGES_API_TOKEN="private-test", EDGEONE_CATALOG_PROJECT_ID="ours")
            )
            self.assertEqual(result.returncode, status, mode)
            self.assertNotIn(b"private-test", result.stdout + result.stderr)
            self.assertEqual(self.log.read_text().splitlines(), calls, mode)


if __name__ == "__main__":
    unittest.main()
