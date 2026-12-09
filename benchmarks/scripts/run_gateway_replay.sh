#!/bin/bash
# Replay a recording of tool calls through the gateway on this machine (no shaped link): once forwarding every result
# unchanged, once through the selector. Writes results/gateway/<name>_<mode>.csv.
#   benchmarks/scripts/run_gateway_replay.sh results/mcpmark/claude-sonnet-4_run-1.jsonl
#   REPS=3 PORT=8011 benchmarks/scripts/run_gateway_replay.sh calls.jsonl
cd "$(dirname "$0")/../.." || exit 1
ROOT=$PWD
RECORDING=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
NAME=$(basename "$1" .jsonl)
PORT=${PORT:-8011}
SCRATCH=$(mktemp -d)
mkdir -p results/gateway
echo "{\"mcpServers\": {\"replay\": {\"command\": \"$ROOT/python-server/.venv/bin/python\", \"args\": [\"$ROOT/benchmarks/gateway/replay_upstream.py\", \"$RECORDING\"]}}}" > "$SCRATCH/servers.json"
for mode in ${MODES:-passthrough transform}; do
  pass=0; [ "$mode" = passthrough ] && pass=1
  (cd python-server && TRANSFORM_SCRATCH_DIR="$SCRATCH" TRANSFORM_GATEWAY_PASSTHROUGH=$pass TRANSFORM_GATEWAY_CONFIG="$SCRATCH/servers.json" \
     TRANSFORM_PUBLIC_ORIGIN=http://localhost:$PORT exec .venv/bin/python -m uvicorn gateway:app --port "$PORT" --log-level warning) > "$SCRATCH/$mode.log" 2>&1 &
  server=$!
  until curl -s -o /dev/null "localhost:$PORT/ping"; do kill -0 $server 2>/dev/null || { cat "$SCRATCH/$mode.log"; exit 1; }; sleep 0.3; done
  .venv/bin/python -m benchmarks.gateway.replay --recording "$RECORDING" --url "http://localhost:$PORT/gateway/" \
    --out "results/gateway/${NAME}_$mode.csv" --label "$mode" --reps "${REPS:-1}" 2>&1 | grep -v "HTTP Request"
  kill $server; wait $server 2>/dev/null
done
rm -rf "$SCRATCH"
