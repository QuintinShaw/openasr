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
test ! -e .edgeone && test ! -L .edgeone || exit 1

# Resolve an existing project under the injected account. A miss or an
# unexpected ID must never silently create a new project in a default area.
# Keep credentials, signed URLs and provider diagnostics out of runner logs.
export NODE_OPTIONS=--dns-result-order=ipv4first
python3 - "$cli" "$project" <<'PY'
import json
import os
import re
import subprocess
import sys
import time

cli, project = sys.argv[1:]
expected = os.environ["EDGEONE_CATALOG_PROJECT_ID"]


def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError
    return result


def run(stage, *args):
    try:
        process = subprocess.run([cli, "makers", stage, *args, "--json"],
                                 capture_output=True, timeout=90 if stage == "link" else 600)
    except subprocess.TimeoutExpired:
        sys.exit(f"EdgeOne {stage}: command timed out")
    # Progress may precede the single JSON result. Reject ambiguous replies.
    try:
        rows = [json.loads(line, object_pairs_hook=unique)
                for line in process.stdout.splitlines() if line.lstrip().startswith(b"{")]
    except (ValueError, RecursionError):
        sys.exit(f"EdgeOne {stage}: malformed response")
    if len(rows) > 1:
        sys.exit(f"EdgeOne {stage}: competing responses")
    if rows and rows[0].get("status") == "success":
        if process.returncode or rows[0].get("projectId") != expected:
            sys.exit(f"EdgeOne {stage}: inconsistent binding or exit status")
        return True
    diagnostics = process.stdout + b"\n" + process.stderr
    for category, pattern in (
        ("authorization", rb"unauthorized|forbidden|accessdenied|invalid token|\b40[13]\b"),
        ("tls", rb"certificate|cert_has_expired"),
        ("dns", rb"ENOTFOUND|EAI_AGAIN"),
        ("timeout", rb"ETIMEDOUT|ECONNABORTED|timed? ?out"),
        ("connection", rb"ECONNRESET|ENETUNREACH|socket hang up|socket disconnected"),
        ("rate limit", rb"too many requests|\b429\b"),
        ("upstream", rb"\b50[234]\b"),
    ):
        if re.search(pattern, diagnostics, re.I):
            print(f"EdgeOne {stage}: {category}", file=sys.stderr)
            return False if category in ("dns", "timeout", "connection", "upstream") else None
    sys.exit(f"EdgeOne {stage}: provider error" if rows else f"EdgeOne {stage}: missing response")


for attempt in range(3):
    result = run("link", "--name", project, "--mode", "link_existing", "--skip-env-sync")
    if result:
        break
    if result is None or attempt == 2 or os.path.lexists(".edgeone"):
        sys.exit("EdgeOne catalog authorization or project binding failed")
    time.sleep(3 * (attempt + 1))

# Never retry a potentially committed upload from this script.
if not run("deploy", "site", "--env", "production", "--area", "overseas",
           "--platform", "github-actions", "--skip-ai-gateway-sync"):
    sys.exit("EdgeOne catalog deployment failed")
print("EdgeOne catalog deployed to the bound production project")
PY
