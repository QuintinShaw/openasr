#!/usr/bin/env bash
# Verify a GitHub Release (draft or public) has the required subject set.
# Draft releases are invisible to contents:read tokens; callers must supply
# a token that can see the release.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "$REPO_ROOT"

# A reference is scoped to the GPU set only. Never report whole-release
# completeness, issue new signatures, or overwrite an existing catalog here.
if [[ "${1:-}" == "--backend-reference" ]]; then
  shift
  unset OPENASR_CATALOG_SIGNING_KEY_SEED_HEX signing_key_seed
  exec python3 tooling/release-manifest/backend_reference.py verify "$@"
fi

[ "$#" -ge 1 ] && [ "$#" -le 2 ] || {
  echo "usage: $(basename "$0") vX.Y.Z [owner/repo]" >&2
  exit 1
}
tag="$1"
[[ "$tag" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]] || {
  echo "tag must be vX.Y.Z" >&2
  exit 1
}
version="${tag#v}"
repository="${2:-${GITHUB_REPOSITORY:-QuintinShaw/openasr}}"
command -v gh >/dev/null 2>&1 || { echo "gh is required" >&2; exit 1; }
command -v python3 >/dev/null 2>&1 || { echo "python3 is required" >&2; exit 1; }

backend_version="$(python3 tooling/release-manifest/hosted_backend.py source "$tag")"
if [ "$backend_version" != "$version" ]; then
  [ "$repository" = "QuintinShaw/openasr" ] || exit 1
  python3 tooling/release-manifest/hosted_backend.py verify "$tag"
  # Check the complete original release, including detached signatures.
  version="$backend_version"
  tag="v$version"
  REQUIRE_QUALIFICATION_SIGNATURES=true
fi

pack_dir="$(mktemp -d)"
actual_file="$(mktemp)"
cleanup() { rm -rf -- "$pack_dir" "$actual_file"; }
trap cleanup EXIT

python3 tooling/release-manifest/gh_release.py download-packs "$tag" "$pack_dir" --repo "$repository"
gh release view "$tag" --repo "$repository" --json assets \
  --jq '.assets[].name' | sort > "$actual_file"
python3 tooling/release-manifest/release_completeness.py compare \
  --version "$version" \
  --pack-dir "$pack_dir" \
  --actual-file "$actual_file"

qualification_args=()
if [ "${REQUIRE_QUALIFICATION_SIGNATURES:-false}" = true ] || grep -q -- '-qualification-index.signature.json$' "$actual_file"; then
  qualification_args+=(--signed)
fi
python3 tooling/release-manifest/gh_release.py download-qualifications "$tag" "$pack_dir" \
  --repo "$repository" "${qualification_args[@]}"
