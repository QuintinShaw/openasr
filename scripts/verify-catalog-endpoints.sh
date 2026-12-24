#!/usr/bin/env bash
# Compare both the public catalog and signature over verified HTTPS. A 3xx
# pointing at the other replica would hide an independently broken host.
set -euo pipefail

expected="${1:?expected public catalog}"
signature="${2:?expected catalog signature}"
hosts=(catalog.openasr.org catalog.openasr.cn)
if [[ $# != 2 && ( $# != 3 || ${3:-} != --probe-edgeone ) ]]; then
  echo "usage: $0 <catalog> <signature> [--probe-edgeone]" >&2
  exit 2
fi
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
fetch_exact() {
  local url="$1" file="$2" status
  status=$(curl --disable --silent --show-error --connect-timeout 10 --max-time 30 \
    --output "$work/response" --write-out '%{http_code}' "$url") || return 1
  [[ "$status" == 200 ]] || return 1
  if cmp -s "$file" "$work/response"; then return 0; fi
  if [[ $probe == yes && "$file" == "$signature" ]]; then
    # A newer epoch may have appeared since the signed compatibility gate.
    python3 - "$signature" "$work/response" <<'PY' || exit 2
import json, sys
from pathlib import Path

candidate = json.loads(Path(sys.argv[1]).read_bytes())["catalog_epoch"]
try:
    live = json.loads(Path(sys.argv[2]).read_bytes())["catalog_epoch"]
except (ValueError, KeyError, TypeError):
    live = None
if isinstance(live, int) and live > candidate:
    raise SystemExit("EdgeOne serves a higher catalog epoch; refusing rollback")
PY
  fi
  return 1
}

# Probe both signatures even if a catalog differs, without waiting for rollout.
probe=no
if [[ ${3:-} == --probe-edgeone ]]; then
  probe=yes
  result=current
  url=https://catalog.openasr.cn/v1
  for suffix in "?cb=probe-${GITHUB_RUN_ID:-$$}-${GITHUB_RUN_ATTEMPT:-1}" ""; do
    fetch_exact "$url/catalog.json$suffix" "$expected" || result=deploy
    fetch_exact "$url/catalog.signature.json$suffix" "$signature" || result=deploy
  done
  echo "$result"
  exit 0
fi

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
