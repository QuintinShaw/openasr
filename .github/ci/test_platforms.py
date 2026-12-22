"""Exercise the actual pathspecs against two-parent Git trees, without a network."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest


SELECTOR = Path(__file__).with_name('platforms.sh').resolve()
APPLE = {'skip_audio', 'skip_ios'}
NATIVE = APPLE | {'skip_windows'}


class PlatformSelection(unittest.TestCase):
    def fixture(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
        self.env['GIT_CONFIG_GLOBAL'] = os.devnull
        self.git('init', '-q')
        self.git('config', 'user.name', 'Test')
        self.git('config', 'user.email', 'test@example.org')
        self.base = self.commit('crates/openasr-system-audio/src/lib.rs')

    def git(self, *args):
        return subprocess.check_output(['git', *args], cwd=self.root, env=self.env, text=True).strip()

    def commit(self, *names):
        for name in names:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('fixture')
        self.git('add', '-A')
        return self.git('commit-tree', self.git('write-tree'), '-m', 'fixture')

    def select(self, *paths, mismatch=False):
        head = self.commit(*paths)
        merge = self.git('commit-tree', head + '^{tree}', '-p', self.base, '-p', head, '-m', 'merge')
        self.git('update-ref', 'HEAD', merge)
        env = dict(self.env, BASE=self.base, HEAD_SHA=merge if mismatch else head)
        lines = subprocess.check_output(['bash', SELECTOR], cwd=self.root, env=env, text=True)
        return {line.removesuffix('=true') for line in lines.splitlines()}

    def test_scopes(self):
        for path, expected in [
            ('tooling/modelbench/bench.py', NATIVE),
            ('tooling/publish-model/scripts/render_card.py', NATIVE),
            ('crates/openasr-cli/src/main.rs', APPLE | {'no_core'}),
            ('crates/openasr-core/src/audio/model.rs', {'skip_audio'}),
            ('tooling/release-manifest/hosted_backend.py', APPLE | {'delivery_only', 'no_core'}),
            ('tooling/release-manifest/backend_reuse.json', APPLE),
            ('scripts/deploy-catalog-edgeone.sh', NATIVE | {'delivery_only', 'no_core'}),
            ('tooling/system-audio-check/src/lib.rs', set()),
            ('crates/openasr-system-audio/src/macos.rs', set()),
            ('crates/openasr-core/Cargo.toml', set()),
            ('Cargo.lock', set()), ('.github/workflows/ci.yml', set()),
            ('.cargo/config.toml', set()), ('unknown\nfile.rs', set()),
        ]:
            with self.subTest(path=path):
                self.fixture()
                self.assertEqual(self.select(path), expected)

    def test_mixed_inputs_and_wrong_parent(self):
        self.fixture()
        tool = 'tooling/modelbench/runner.py'
        self.assertEqual(self.select(tool, mismatch=True), set())
        self.assertEqual(self.select(tool, 'crates/openasr-core/src/lib.rs'), {'skip_audio'})
        self.assertEqual(self.select('Cargo.toml'), set())

    def test_rename_out_of_audio(self):
        self.fixture()
        (self.root / 'crates/openasr-system-audio/src/lib.rs').unlink()
        self.assertEqual(self.select('tooling/modelbench/moved.py'), set())


if __name__ == '__main__':
    unittest.main()
