#!/usr/bin/env bash
# Copy every signed Windows CUDA/HIP/Vulkan provider byte to
# https://dl.openasr.org/core/vX.Y.Z/.
#
# The signed catalog's files[].url values point only at this prefix. GitHub
# release mirrors are provenance, not a runtime download fallback. The
# primary caller is release-core.yml's `sync-backend-cdn` job, which passes
# --allow-ci and reads B2 write credentials from the core-release Environment.
# A local run without CI still sources ~/.openasr/b2-release.env.

set -euo pipefail
umask 077

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "$REPO_ROOT"

fail() {
  printf '\nBACKEND CDN SYNC FAILED for %s\n%s\n' "${tag:-<unknown>}" "$1" >&2
  exit 1
}

trap 'fail "aborted at line $LINENO"' ERR

allow_ci=false
publish_cnb=false
tag_arg=""
for arg in "$@"; do
  case "$arg" in
    --publish-cnb-assets) publish_cnb=true ;;
    --allow-ci) allow_ci=true ;;
    -*) fail "unknown flag: ${arg}" ;;
    *)
      [ -z "$tag_arg" ] || fail "usage: $(basename "$0") vX.Y.Z [--allow-ci] [--publish-cnb-assets]"
      tag_arg="$arg"
      ;;
  esac
done
[ -n "$tag_arg" ] || fail "usage: $(basename "$0") vX.Y.Z [--allow-ci] [--publish-cnb-assets]"
version="${tag_arg#v}"
[[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || fail "version must be X.Y.Z or vX.Y.Z"
tag="v${version}"

if [ "${CI:-}" = "true" ] || [ "${GITHUB_ACTIONS:-}" = "true" ]; then
  [ "$allow_ci" = "true" ] || fail "refusing to use B2 write credentials in CI without --allow-ci"
fi
[ -n "${B2_S3_ENDPOINT:-}" ] && [ -n "${B2_APPLICATION_KEY_ID:-}" ] && [ -n "${B2_APPLICATION_KEY:-}" ] \
  || fail "source ~/.openasr/b2-release.env or set the core-release Environment secrets (B2_S3_ENDPOINT / B2_APPLICATION_KEY_ID / B2_APPLICATION_KEY)"
command -v gh >/dev/null 2>&1 || fail "gh is required"
command -v python3 >/dev/null 2>&1 || fail "python3 is required"
gh auth status >/dev/null 2>&1 || fail "gh is not authenticated"
repository="QuintinShaw/openasr"
[ "$(gh release view "$tag" --repo "$repository" --json isDraft --jq .isDraft)" = "true" ] \
  || fail "CDN staging requires a draft for ${tag}"

if [ -z "${SSL_CERT_FILE:-}" ]; then
  certifi="$(python3 -c 'import certifi; print(certifi.where())' 2>/dev/null || true)"
  if [ -n "$certifi" ]; then
    export SSL_CERT_FILE="$certifi"
  fi
fi

workdir="$(mktemp -d "${TMPDIR:-/tmp}/openasr-backend-cdn.XXXXXX")"
lock_token="$workdir/release-lock-token"
lock_acquired=false
cleanup() {
  if [ "$lock_acquired" = true ]; then
    scripts/qualification-release-lock.sh release "$tag" "$lock_token" \
      || printf 'warning: CDN staging lock requires manual cleanup\n' >&2
  fi
  rm -rf -- "$workdir"
}
trap cleanup EXIT

# Use the same remote mutex for CI and local fallback. A different signer
# or draft upload cannot swap subjects while we are staging them.
scripts/qualification-release-lock.sh acquire "$tag" "$lock_token"
lock_acquired=true
[ "$(gh release view "$tag" --repo "$repository" --json isDraft --jq .isDraft)" = "true" ] \
  || fail "${tag} stopped being a draft while acquiring the CDN lock"

echo "==> downloading backend entries for ${tag}"
python3 tooling/release-manifest/gh_release.py download-packs "$tag" "$workdir" --repo "$repository"

echo "==> verifying shared payloads and all target bindings"
python3 - "$workdir" "$version" <<'PY' > "$workdir/sync-files.txt"
import os
import sys
from pathlib import Path

sys.path.insert(0, "tooling/release-manifest")
import backend_catalog
import gh_release
import release_completeness

root, version = Path(sys.argv[1]), sys.argv[2]
names = release_completeness.verified_backend_payloads(
    version, root, os.environ.get("OPENASR_RELEASE_SOURCE_DIGEST")
)
gh_release.download_assets(f"v{version}", names, root, repository="QuintinShaw/openasr")
entries = sorted(root.glob("backend-pack-*.json"))
report = backend_catalog.verify_release_assets(entries, root, version)
print(f"verified {report['verified_files']} unique objects for {len(entries)} targets", file=sys.stderr)
backend_catalog._write_utf8_lf(root / "cdn-catalog.json", {
    "backends": release_completeness.load_pack_entries(root),
})
for name in names:
    print(root / name)
PY

sync_files=()
while IFS= read -r line || [ -n "$line" ]; do
  [ -n "$line" ] || continue
  sync_files+=("$line")
done < "$workdir/sync-files.txt"
[ "${#sync_files[@]}" -gt 0 ] || fail "no signed backend files to upload"

echo "==> synchronizing ${#sync_files[@]} objects to core/v${version}/"
python3 tooling/release-manifest/b2_sync.py sync --version "$version" "${sync_files[@]}"

python3 tooling/release-manifest/backend_catalog.py verify-cdn \
  --catalog "$workdir/cdn-catalog.json" --version "$version"

if [ "${publish_cnb:-false}" = true ]; then
  : "${CNB_TOKEN:?CNB publication requires a credential}"
  : "${OPENASR_RELEASE_SOURCE_DIGEST:?CNB staging requires a verified tag commit}"
  OPENASR_CNB_API=https://api.cnb.cool OPENASR_CNB_REPO=openasr/openasr \
    OPENASR_CNB_GITHUB_REPO=QuintinShaw/openasr OPENASR_CNB_STRICT=1 scripts/sync-release-to-cnb.sh "$tag" "${sync_files[@]}"
  python3 tooling/release-manifest/verify_china.py "$workdir/cdn-catalog.json" "$version"
fi

scripts/qualification-release-lock.sh release "$tag" "$lock_token"
lock_acquired=false

echo
echo "BACKEND-CDN-SYNCED for ${tag}"
echo "  synchronized ${#sync_files[@]} signed objects to https://dl.openasr.org/core/v${version}/"
echo "  runtime-selectable entries: 0 (hardware/token qualification is post-publication)"
echo "  next: load the production catalog signing seed, check out the ${tag} commit, and run:"
echo "    scripts/sign-and-verify-qualification-manifests.sh ${tag}"
echo "    scripts/prepare-windows-backend-catalog-release.sh ${tag}"
