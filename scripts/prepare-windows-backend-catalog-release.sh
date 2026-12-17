#!/usr/bin/env bash
# Prepare the exact signed model/backend catalog update for a draft core release.
#
# This is deliberately LOCAL ONLY: it consumes the production catalog signing
# seed, but it does not push, deploy, publish, or undraft anything.  A release
# remains incomplete until the resulting catalog commit is reviewed, pushed,
# deployed by deploy-catalog.yml, and release-core.yml's publish-release job
# runs finalize-core-release.sh to verify the live bytes before undrafting.

set -euo pipefail

script="${BASH_SOURCE[0]}"
[[ "$script" == */* ]] || script="./$script"
SCRIPT_DIR="$(CDPATH='' cd -- "${script%/*}" && pwd)"
# shellcheck source=tooling/release-manifest/local_signer.sh
source "$SCRIPT_DIR/../tooling/release-manifest/local_signer.sh"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "$REPO_ROOT"

# A reference is scoped to the GPU set only. Never report whole-release
# completeness, issue new signatures, or overwrite an existing catalog here.
if [[ "${1:-}" == "--backend-reference" ]]; then
  shift
  unset OPENASR_CATALOG_SIGNING_KEY_SEED_HEX signing_key_seed
  exec python3 tooling/release-manifest/backend_reference.py prepare "$@"
fi

fail() {
  printf '\nCATALOG PREPARATION FAILED for %s\n%s\n' "${tag:-<unknown>}" "$1" >&2
  exit 1
}

trap 'fail "aborted at line $LINENO"' ERR

[ "$#" -eq 1 ] || fail "usage: $(basename "$0") vX.Y.Z"
version="${1#v}"
[[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || fail "version must be X.Y.Z or vX.Y.Z"
tag="v${version}"

require_local_signing_seed
command -v gh >/dev/null 2>&1 || fail "gh is required"
command -v cargo >/dev/null 2>&1 || fail "cargo is required"
command -v python3 >/dev/null 2>&1 || fail "python3 is required"
gh auth status >/dev/null 2>&1 || fail "gh is not authenticated"

dirty="$(git status --porcelain --untracked-files=normal)"
[ -z "$dirty" ] || fail "the open-core worktree must be clean before catalog preparation"
is_draft="$(gh release view "$tag" --json isDraft --jq .isDraft 2>/dev/null)" \
  || fail "GitHub release ${tag} does not exist"
[ "$is_draft" = "true" ] || fail "release ${tag} is not a draft; backend catalog must be live before publication"

echo "==> preflighting local catalog signer toolchain"
cargo test -p openasr-core bundled_catalog_json_parses_and_matches_registry_cards --no-run >/dev/null

workdir="$(mktemp -d "${TMPDIR:-/tmp}/openasr-backend-catalog.XXXXXX")"
restore=1
cleanup() {
  if [ "$restore" = "1" ]; then
    for name in catalog.json catalog.signature.json catalog.public.json catalog.public.signature.json catalog.epoch; do
      if [ -f "$workdir/original-$name" ]; then
        cp "$workdir/original-$name" "model-registry/$name"
      fi
    done
  fi
  rm -rf "$workdir"
}
trap cleanup EXIT

for name in catalog.json catalog.signature.json catalog.public.json catalog.public.signature.json catalog.epoch; do
  cp "model-registry/$name" "$workdir/original-$name"
done

echo "==> downloading backend entries for ${tag}"
python3 tooling/release-manifest/gh_release.py download-packs "$tag" "$workdir"
shopt -s nullglob
backend_entries=("$workdir"/backend-pack-*.json)
backend_entry_args=()
for entry in "${backend_entries[@]}"; do
  backend_entry_args+=(--entry "$entry")
done

echo "==> downloading signed plugin and vendor payloads from CDN"
python3 - "$workdir" "$version" <<'PY'
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, "tooling/release-manifest")
import gh_release
import release_completeness

root, version = Path(sys.argv[1]), sys.argv[2]
names = release_completeness.verified_backend_payloads(version, root)

def download(name):
    gh_release.download_url(f"https://dl.openasr.org/core/v{version}/{name}", root / name)

with ThreadPoolExecutor(max_workers=4) as pool:
    list(pool.map(download, names))
PY

echo "==> verifying every unique payload against all target entries"
python3 tooling/release-manifest/backend_catalog.py verify-assets \
  "${backend_entry_args[@]}" \
  --asset-directory "$workdir" \
  --version "$version"

python3 tooling/release-manifest/backend_catalog.py merge \
  --catalog model-registry/catalog.json \
  "${backend_entry_args[@]}" \
  --out "$workdir/catalog.merged.json"

# Payload first, metadata last: refuse to sign URLs that are not already live.
# deploy-catalog.yml repeats this read-only gate, and the finalizer checks the
# deployed signed projection once more before publishing the draft release.
python3 tooling/release-manifest/backend_catalog.py verify-cdn \
  --catalog "$workdir/catalog.merged.json" \
  --version "$version"

python3 - "$workdir/catalog.merged.json" <<'PY'
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

path = Path(sys.argv[1])
catalog = json.loads(path.read_text(encoding="utf-8"))
catalog["generated_at"] = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
path.write_bytes((json.dumps(catalog, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
PY

old_epoch="$(tr -d '[:space:]' < model-registry/catalog.epoch)"
[[ "$old_epoch" =~ ^[0-9]+$ ]] || fail "model-registry/catalog.epoch is invalid"
new_epoch="$((old_epoch + 1))"
# A retired signed candidate already used this epoch. Do not issue another
# signed catalog at the same sequence number.
if [[ "$new_epoch" == 2026081515 ]]; then
  new_epoch=2026081516
fi
cp "$workdir/catalog.merged.json" model-registry/catalog.json
printf '%s\n' "$new_epoch" > model-registry/catalog.epoch

echo "==> signing full + public catalogs at epoch ${new_epoch}"
OPENASR_CATALOG_SIGNING_KEY_SEED_HEX="$signing_key_seed" \
  OPENASR_CATALOG_EPOCH="$new_epoch" \
  tooling/publish-model/scripts/publish_catalog.sh
unset signing_key_seed

python3 tooling/release-manifest/backend_catalog.py verify-catalog \
  --catalog model-registry/catalog.json \
  "${backend_entry_args[@]}"
python3 tooling/release-manifest/backend_catalog.py verify-catalog \
  --catalog model-registry/catalog.public.json \
  "${backend_entry_args[@]}"
python3 tooling/release-manifest/backend_hardware_evidence.py \
  "${backend_entry_args[@]}" \
  --catalog model-registry/catalog.public.json --version "$version" >/dev/null
python3 tooling/publish-model/scripts/check_catalog_consistency.py

restore=0
echo
echo "CATALOG-PREPARED for ${tag}"
echo "  signed initial-state backend entries: ${#backend_entries[@]}"
echo "  hardware-qualified exact entries: 0 (qualification is post-publication)"
echo "  epoch: ${old_epoch} -> ${new_epoch}"
echo "  next: review and commit model-registry/catalog{,.public}{,.signature}.json + catalog.epoch"
echo "  then push the catalog commit and dispatch Release core again."
echo "  Stage 2 deploys the catalog and publishes the draft after core-release approval."
