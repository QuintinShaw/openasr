#!/usr/bin/env bash
# Compare both the public catalog and signature over verified HTTPS. A 3xx
# pointing at the other replica would hide an independently broken host.
set -euo pipefail

expected="${1:?expected public catalog}"
signature="${2:?expected catalog signature}"
hosts=(catalog.openasr.org catalog.openasr.cn)
if [[ ${3:-} == --legacy && $# == 3 ]]; then
  script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
  python3 "$script_dir/../tooling/publish-model/scripts/check_catalog_consistency.py" \
    --catalog-pair "$expected" "$signature"
  hosts=(catalog.bug.im)
elif [[ $# != 2 ]]; then
  echo "usage: $0 <catalog> <signature> [--legacy]" >&2
  exit 2
fi
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
fetch_exact() {
  local url="$1" file="$2" status
  status=$(curl --silent --show-error --connect-timeout 10 --max-time 30 \
    --output "$work/response" --write-out '%{http_code}' "$url") || return 1
  [[ "$status" == 200 ]] && cmp -s "$file" "$work/response"
}

# A fresh edge request tests the deployment. Only the normal client URLs
# prove the rollout has reached existing caches (max-age=300).
for host in "${hosts[@]}"; do
  url="https://$host/v1"
  for attempt in {1..34}; do
    bust="cb=${GITHUB_RUN_ID:-$$}-${GITHUB_RUN_ATTEMPT:-1}-$attempt"
    if fetch_exact "$url/catalog.json?$bust" "$expected" &&
       fetch_exact "$url/catalog.signature.json?$bust" "$signature" &&
       fetch_exact "$url/catalog.json" "$expected" &&
       fetch_exact "$url/catalog.signature.json" "$signature"; then
      echo "$host serves the signed public pair"
      break
    fi
    if (( attempt == 34 )); then
      echo "$host did not serve both committed files" >&2
      exit 1
    fi
    echo "Waiting for $host to serve both files (attempt $attempt)"
    sleep 10
  done
done
