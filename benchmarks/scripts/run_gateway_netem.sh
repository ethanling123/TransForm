#!/bin/bash
# Replay a recording of tool calls through the gateway on kernel-shaped links. Needs Docker running.
#   passthrough   every result forwarded as the upstream sent it (the baseline)
#   rules         results over the inline cutoff through the selector, each behind a link
#   rules_inline  the same plus the inline rule (FORMAT_INLINE_MAX_BYTES with the round-trip time configured)
#   cost_inline   rules_inline with FORMAT_COST_AWARE=1: codec sizes from a sample, compute time counted (not in the default set)
#   model         FORMAT_DELIVERY_COST=1 with the round-trip time configured: inline text, a blob in the reply or a link, by one score
#   model_cost    model with FORMAT_COST_AWARE=1 (neither is in the default set)
#   model_learned, model_cost_learned   the same two with no link configured: FORMAT_LEARN_LINK=1 and the client reports
#                 round-trip times and probe downloads first (benchmarks/gateway/learn_link.py)
#   slim          model_cost with the short descriptor (TRANSFORM_GATEWAY_SLIM=1) and results over 512 bytes delivered
#   http_auto     passthrough with the encoding chosen per response by cost (FORMAT_TRANSPORT_CODEC=auto, transport_codec.py)
#   http_gzip, http_zstd, http_br   passthrough with the HTTP response compressed (benchmarks/gateway/http_compression.py;
#                 not in the default set); as a suffix, any other setting with its responses compressed (model_cost_http_br)
# SUFFIX=_r2 adds to the file name, for a repeat of a run.
# Writes results/gateway/<name>_<link>_<setting>.csv.
#   benchmarks/scripts/run_gateway_netem.sh results/mcpmark/claude-sonnet-4_run-1.jsonl [profile ...]     default: lan wan cellular
#   CONFIGS="passthrough rules" REPS=1 MIN_BYTES=4096 benchmarks/scripts/run_gateway_netem.sh calls.jsonl wan
cd "$(dirname "$0")/../.." || exit 1
export RECORDING=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
NAME=$(basename "$1" .jsonl)
shift
mkdir -p results/gateway
COMPOSE="docker compose -f benchmarks/netem_docker/compose_gateway.yml"
docker build -q -f benchmarks/netem_docker/Dockerfile -t transform-netem . >/dev/null || exit 1

shape() {  # delay_ms rate_mbit loss_pct
  case $1 in
    lan) echo "1 1000 0" ;; wan) echo "40 50 0" ;; cellular) echo "80 10 0.1" ;;
    *) echo "unknown profile $1" >&2; exit 1 ;;
  esac
}
run() {  # profile delay rate loss setting
  export OUT=${NAME}_$1_$5$SUFFIX NETEM_DELAY_MS=$2 NETEM_RATE_MBIT=$3 NETEM_LOSS_PCT=$4 REPLAY_ARGS="--reps ${REPS:-1} --min-bytes ${MIN_BYTES:-0}"
  unset FORMAT_INLINE_MAX_BYTES FORMAT_LATENCY_RTT_MS TRANSFORM_GATEWAY_PASSTHROUGH FORMAT_COST_AWARE FORMAT_DELIVERY_COST REPLAY_HTTP_ENCODING
  unset FORMAT_LEARN_LINK LINK_MBPS TRANSFORM_GATEWAY_SLIM FORMAT_DELIVERY_DESCRIPTOR_BYTES FORMAT_HINTS_JSON_OBVIOUS_WINNER_BYTES
  local setting=$5
  case $setting in *http_*)  # http_<codec> alone is passthrough compressed; <setting>_http_<codec> is that setting compressed
    setting=${5%http_*}; setting=${setting%_}; setting=${setting:-passthrough}
    export REPLAY_HTTP_ENCODING=${5##*http_} REPLAY_ARGS="$REPLAY_ARGS --http-encoding ${5##*http_}" ;;
  esac
  case $setting in
    passthrough) export TRANSFORM_GATEWAY_PASSTHROUGH=1 ;;
    rules) ;;
    rules_inline) export FORMAT_INLINE_MAX_BYTES=1000000 FORMAT_LATENCY_RTT_MS=$((2 * $2)) ;;
    cost_inline) export FORMAT_COST_AWARE=1 FORMAT_INLINE_MAX_BYTES=1000000 FORMAT_LATENCY_RTT_MS=$((2 * $2)) ;;
    model) export FORMAT_DELIVERY_COST=1 FORMAT_LATENCY_RTT_MS=$((2 * $2)) ;;
    model_cost) export FORMAT_DELIVERY_COST=1 FORMAT_COST_AWARE=1 FORMAT_LATENCY_RTT_MS=$((2 * $2)) ;;
    slim) export FORMAT_DELIVERY_COST=1 FORMAT_COST_AWARE=1 FORMAT_LATENCY_RTT_MS=$((2 * $2)) TRANSFORM_GATEWAY_SLIM=1 \
                 FORMAT_DELIVERY_DESCRIPTOR_BYTES=100 FORMAT_HINTS_JSON_OBVIOUS_WINNER_BYTES=512 ;;
    model_learned) export FORMAT_DELIVERY_COST=1 FORMAT_LEARN_LINK=1 LINK_MBPS=0 REPLAY_ARGS="$REPLAY_ARGS --learn-link" ;;
    model_cost_learned) export FORMAT_DELIVERY_COST=1 FORMAT_COST_AWARE=1 FORMAT_LEARN_LINK=1 LINK_MBPS=0 REPLAY_ARGS="$REPLAY_ARGS --learn-link" ;;
    *) echo "unknown setting $5" >&2; exit 1 ;;
  esac
  echo "== $1 $5"
  $COMPOSE up --abort-on-container-exit --exit-code-from client 2>&1 | grep -E "calls,|learned|Error|Traceback"
  $COMPOSE down -v >/dev/null 2>&1
}
for profile in ${@:-lan wan cellular}; do
  for setting in ${CONFIGS:-passthrough rules rules_inline}; do run $profile $(shape $profile) $setting; done
done
