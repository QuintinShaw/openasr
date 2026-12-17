# Sourced by local release scripts before running external tools. Keep the
# seed out of command traces, exported variables, Cargo and network clients.
set +ax
unset signing_key_seed
signing_key_seed="${OPENASR_CATALOG_SIGNING_KEY_SEED_HEX:-}"
unset OPENASR_CATALOG_SIGNING_KEY_SEED_HEX

require_local_signing_seed() {
  if [ "${CI:-}" = "true" ] || [ "${GITHUB_ACTIONS:-}" = "true" ]; then
    echo "refusing to use the production catalog seed in CI" >&2
    return 1
  fi
  [[ "$signing_key_seed" =~ ^[0-9a-fA-F]{64}$ ]] || {
    echo "OPENASR_CATALOG_SIGNING_KEY_SEED_HEX must contain the production 64-hex seed" >&2
    return 1
  }
}

# Resolve the current checkout's binary, including custom CARGO_TARGET_DIR.
# All callers set pipefail so a build failure cannot return a stale path.
build_catalog_signer() {
  (cd "$REPO_ROOT" && cargo build --locked --quiet -p openasr-cli --bin openasr \
    --message-format=json-render-diagnostics) | python3 -c '
import json
import os
from pathlib import Path
import sys

executables = set()
for line in sys.stdin:
    event = json.loads(line)
    target = event.get("target", {})
    executable = event.get("executable")
    if (event.get("reason") == "compiler-artifact" and target.get("name") == "openasr"
            and "bin" in target.get("kind", []) and isinstance(executable, str)):
        executables.add(Path(executable))
if len(executables) != 1:
    raise SystemExit(f"expected one freshly built signer, found {len(executables)}")
path = executables.pop()
if not path.is_absolute() or not path.is_file() or not os.access(path, os.X_OK):
    raise SystemExit("freshly built signer is not executable")
print(path)
'
}
