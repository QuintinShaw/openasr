#!/usr/bin/env bash
# Measure release-card metrics per pack in a fresh process, sequentially.
# Usage: tooling/publish-model/scripts/bench.sh <model-id> [audio.wav]
source "$(dirname "$0")/lib.sh"

MODEL="${1:?usage: bench.sh <model-id> [audio.wav]}"
AUDIO="${2:-$REPO_ROOT/fixtures/jfk.wav}"
[[ -f "$AUDIO" ]] || die "audio clip not found: $AUDIO"
BIN="$(openasr_bin)"
FAMILY="$(cat_field "$MODEL" family)"
WORK="$(work_root "$MODEL")"
mkdir -p "$WORK"
SCRATCH="$(mktemp -d "$WORK/bench.XXXXXX")"
trap 'rm -rf "$SCRATCH"' EXIT

run_backend() {
  local backend="$1" out="$2" q pack
  log "benchmarking $MODEL on $backend (sequential, best-of-3)"
  for q in $(cat_quants "$MODEL"); do
    pack="$(pack_file "$MODEL" "$q")"
    [[ -f "$pack" ]] || { log "skip $q (pack missing: $pack)"; continue; }
    OPENASR_GGML_BACKEND="$backend" "$BIN" bench-entry --id "$MODEL-$q" \
      --family "$FAMILY" --quant "$q" --pack "$pack" --audio "$AUDIO" \
      --runs 3 >>"$out" || return 1
  done
}

CPU_OUTPUT="$SCRATCH/cpu"
METAL_OUTPUT="$SCRATCH/metal"
run_backend cpu "$CPU_OUTPUT"
if ! run_backend metal "$METAL_OUTPUT"; then
  log "metal run failed (non-Metal host?); RTF-metal will be n/a"
  : >"$METAL_OUTPUT"
fi

python3 "$PUB_DIR/_merge_metrics.py" "$MODEL" "$CPU_OUTPUT" "$METAL_OUTPUT" >"$SCRATCH/metrics.json"
mv "$SCRATCH/metrics.json" "$(metrics_json "$MODEL")"
log "metrics -> $(metrics_json "$MODEL")"
