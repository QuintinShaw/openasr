#!/usr/bin/env bash
# Local operator only. Regenerate from fixed inputs; never sign a supplied JSON file.
set -euo pipefail
set +ax
umask 077
# shellcheck source=tooling/release-manifest/local_signer.sh
source "${BASH_SOURCE[0]%/*}/../tooling/release-manifest/local_signer.sh"
[[ $# == 8 && ( $1 == review || $1 =~ ^[a-f0-9]{64}$ ) ]] || {
  echo 'usage: bash scripts/sign-private-cuda-candidate.sh review|REVIEWED_SHA256 NEW_DIR VERSION BUILD_MANIFEST HOST_ABI PLUGIN VENDOR_ZIP VENDOR_TREE' >&2
  exit 2
}
if [[ $1 == review ]]; then
  unset signing_key_seed
else
  require_local_signing_seed
fi
REPO_ROOT=$(cd "${BASH_SOURCE[0]%/*}/.." && pwd -P)
export CARGO_NET_OFFLINE=true
python3 -B "$REPO_ROOT/tooling/release-manifest/private_cuda_candidate.py" \
  --output-directory "$2" --version "$3" --build-manifest "$4" --host-abi "$5" \
  --plugin "$6" --vendor-archive "$7" --vendor-tree "$8"
if [[ $1 == review ]]; then
  exec cargo run --offline --locked --quiet --manifest-path "$REPO_ROOT/Cargo.toml" \
    -p openasr-cli --example private_cuda_install -- review "$2" "$5"
fi
signer=$(build_catalog_signer)
catalog="$2/catalog.json"
actual=$(python3 -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$catalog")
[[ "$actual" == "$1" ]] || { echo 'Candidate differs from reviewed bytes' >&2; exit 1; }
# The private identity has no public epoch or network endpoint. The digest,
# independently carried to the installer, selects a single reviewed candidate.
OPENASR_CATALOG_SIGNING_KEY_SEED_HEX="$signing_key_seed" \
  "$signer" __openasr-sign-catalog-manifest "$catalog" --epoch 1 \
  --catalog-url https://candidate.openasr.invalid/v1/catalog.json \
  --out "$2/catalog.signature.json"
unset signing_key_seed
