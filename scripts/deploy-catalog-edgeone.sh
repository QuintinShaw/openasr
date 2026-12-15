#!/usr/bin/env bash
# The catalog-cn GitHub environment limits this credential to main.
# Build with the locked CLI before passing this script a scoped credential.
set -euo pipefail

: "${EDGEONE_PAGES_API_TOKEN:?missing EdgeOne catalog deployment credential}"
: "${EDGEONE_CATALOG_PROJECT_ID:?missing EdgeOne catalog project binding}"
export EDGEONE_PAGES_API_REGION=china
cli="$(cd "$(dirname "$0")/../cloudflare/catalog" && pwd)/node_modules/.bin/edgeone"
project=openasr-catalog-cn
cd "${1:?expected isolated build directory}"
test -f 'site/edge-functions/[[default]].js'
test ! -e .edgeone

# Resolve an existing project under the injected account. A miss or an
# unexpected ID must never silently create a new project in a default area.
# Suppress signed preview URLs and any provider diagnostics containing them.
check_result() {
  jq -e --arg project "$EDGEONE_CATALOG_PROJECT_ID" \
    '.status == "success" and .projectId == $project' > /dev/null
}
if ! "$cli" makers link --name "$project" --mode link_existing --skip-env-sync --json 2>/dev/null | check_result; then
  echo "EdgeOne catalog authorization or project binding failed" >&2
  exit 1
fi
if ! "$cli" makers deploy site --env production --area overseas \
  --platform github-actions --skip-ai-gateway-sync --json 2>/dev/null | check_result; then
  echo "EdgeOne catalog deployment failed" >&2
  exit 1
fi
echo "EdgeOne catalog deployed to the bound production project"
