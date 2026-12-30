#!/usr/bin/env bash
# Compare the checked-in candidate with both currently served signed pairs.
set -euo pipefail

transition="${1:?catalog transition required}"
subject="${2:?release tag required}"
candidate="model-registry/catalog.public.json"
signature="model-registry/catalog.public.signature.json"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
compat=()
case "$transition" in
  published-inert|initial-publication) compat+=(--release --release-version "${subject#v}") ;;
  activated|revoked|model-addition) ;;
  *) exit 2 ;;
esac

for host in catalog.openasr.org catalog.openasr.cn; do
  url="https://$host/v1"
  curl -fsS --retry 3 --max-time 30 -H 'Cache-Control: no-cache' \
    "$url/catalog.json?before-compat=${GITHUB_RUN_ID:-local}" -o "$work/catalog.json"
  curl -fsS --retry 3 --max-time 30 -H 'Cache-Control: no-cache' \
    "$url/catalog.signature.json?before-compat=${GITHUB_RUN_ID:-local}" -o "$work/catalog.signature.json"
  python3 tooling/publish-model/scripts/check_catalog_consistency.py \
    --catalog-pair "$work/catalog.json" "$work/catalog.signature.json"
  python3 tooling/release-manifest/backend_catalog.py verify-compatibility \
    --previous "$work/catalog.json" --candidate "$candidate" ${compat[@]+"${compat[@]}"}
  python3 - "$work/catalog.signature.json" "$signature" <<'PY'
import json
from pathlib import Path
import sys

current, candidate = (json.loads(Path(path).read_bytes()) for path in sys.argv[1:])
if current != candidate and current["catalog_epoch"] >= candidate["catalog_epoch"]:
    raise SystemExit("changed catalog requires an epoch above both live replicas")
PY
done
