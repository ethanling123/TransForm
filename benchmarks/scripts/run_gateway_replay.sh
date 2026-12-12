#!/bin/bash
# Replay a recording of tool calls through the gateway on this machine (no shaped link), for the bytes on the wire.
#   passthrough   every result forwarded as the upstream sent it (the baseline)
#   transform     results over the inline cutoff through the selector
#   slim          the selector with the short descriptor and results over 512 bytes delivered (TRANSFORM_GATEWAY_SLIM=1)
#   http_gzip, http_zstd, http_br   passthrough with the HTTP response compressed (benchmarks/gateway/http_compression.py)
# Writes results/gateway/<name>_<mode>.csv; benchmarks.analysis.gateway_replay turns them into tables.
#   benchmarks/scripts/run_gateway_replay.sh results/mcpmark/claude-sonnet-4_run-1.jsonl
#   MODES="http_zstd http_br" REPS=3 PORT=8011 benchmarks/scripts/run_gateway_replay.sh calls.jsonl
cd "$(dirname "$0")/../.." || exit 1
ROOT=$PWD
RECORDING=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
NAME=$(basename "$1" .jsonl)
PORT=${PORT:-8011}
SCRATCH=$(mktemp -d)
mkdir -p results/gateway
echo "{\"mcpServers\": {\"replay\": {\"command\": \"$ROOT/python-server/.venv/bin/python\", \"args\": [\"$ROOT/benchmarks/gateway/replay_upstream.py\", \"$RECORDING\"]}}}" > "$SCRATCH/servers.json"
for mode in ${MODES:-passthrough transform slim http_gzip http_zstd http_br}; do
  pass=0; encoding=; slim=; cutoff=4096
  case $mode in passthrough) pass=1 ;; http_*) pass=1; encoding=${mode#http_} ;; esac
  case $mode in slim) slim=1; cutoff=512 ;; esac
  (cd python-server && TRANSFORM_SCRATCH_DIR="$SCRATCH" TRANSFORM_GATEWAY_SLIM=$slim FORMAT_HINTS_JSON_OBVIOUS_WINNER_BYTES=$cutoff TRANSFORM_GATEWAY_PASSTHROUGH=$pass TRANSFORM_GATEWAY_CONFIG="$SCRATCH/servers.json" \
     TRANSFORM_PUBLIC_ORIGIN=http://localhost:$PORT PYTHONPATH="$ROOT" REPLAY_HTTP_ENCODING=$encoding \
     exec .venv/bin/python -m uvicorn benchmarks.gateway.http_compression:gateway --factory --port "$PORT" --log-level warning) > "$SCRATCH/$mode.log" 2>&1 &
  server=$!
  until curl -s -o /dev/null "localhost:$PORT/ping"; do kill -0 $server 2>/dev/null || { cat "$SCRATCH/$mode.log"; exit 1; }; sleep 0.3; done
  .venv/bin/python -m benchmarks.gateway.replay --recording "$RECORDING" --url "http://localhost:$PORT/gateway/" \
    --out "results/gateway/${NAME}_$mode.csv" --label "$mode" --reps "${REPS:-1}" --http-encoding "$encoding" 2>&1 | grep -v "HTTP Request"
  kill $server; wait $server 2>/dev/null
done
rm -rf "$SCRATCH"
