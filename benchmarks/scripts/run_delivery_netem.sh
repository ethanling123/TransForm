#!/bin/bash
# The delivery cost model against the selector's rules on kernel-shaped links: tables of 100 to 25,600 rows, each arm
# forced (the reference), then the selector, under four server settings. Needs Docker running.
#   rules           the selector as it was: fixed inline cutoff, blob by transfer and decode time
#   rules_inline    the same plus the separate inline rule (FORMAT_INLINE_MAX_BYTES with the round-trip time configured)
#   model           FORMAT_DELIVERY_COST=1 with the link speed and round-trip time configured
#   model_learned   FORMAT_DELIVERY_COST=1 with both learned from client reports (FORMAT_LEARN_LINK=1)
# Writes results/netem_docker/delivery_<link>_<setting>.csv.
#   benchmarks/scripts/run_delivery_netem.sh [profile ...]        default: lan wan cellular
#   CONFIGS="rules model" benchmarks/scripts/run_delivery_netem.sh wan
cd "$(dirname "$0")/../.." || exit 1
mkdir -p results/netem_docker
COMPOSE="docker compose -f benchmarks/netem_docker/compose.yml"
docker build -q -f benchmarks/netem_docker/Dockerfile -t transform-netem . >/dev/null || exit 1

ARGS="--text-arm --rows ${ROWS:-100,400,1600,6400,25600} --reps ${REPS:-7}"
shape() {  # delay_ms rate_mbit loss_pct
  case $1 in
    lan) echo "1 1000 0" ;; wan) echo "40 50 0" ;; cellular) echo "80 10 0.1" ;;
    *) echo "unknown profile $1" >&2; exit 1 ;;
  esac
}
run() {  # profile delay rate loss setting
  export PROFILE=delivery_$1_$5 NETEM_DELAY_MS=$2 NETEM_RATE_MBIT=$3 NETEM_LOSS_PCT=$4 FORMAT_TEXT_ARMS=1 QUICK_ARGS="$ARGS"
  unset FORMAT_INLINE_MAX_BYTES FORMAT_LATENCY_RTT_MS FORMAT_LEARN_LINK FORMAT_DELIVERY_COST SERVER_MBPS
  case $5 in
    rules) ;;
    rules_inline) export FORMAT_INLINE_MAX_BYTES=1000000 FORMAT_LATENCY_RTT_MS=$((2 * $2)) ;;
    model) export FORMAT_DELIVERY_COST=1 FORMAT_LATENCY_RTT_MS=$((2 * $2)) ;;
    model_learned) export FORMAT_DELIVERY_COST=1 FORMAT_LEARN_LINK=1 SERVER_MBPS= QUICK_ARGS="$ARGS --learn" ;;
    *) echo "unknown setting $5" >&2; exit 1 ;;
  esac
  echo "== $1 $5"
  $COMPOSE up --abort-on-container-exit --exit-code-from client 2>&1 | grep -E "learned link|text arm|Error|Traceback"
  $COMPOSE down -v >/dev/null 2>&1
}
for profile in ${@:-lan wan cellular}; do
  for setting in ${CONFIGS:-rules rules_inline model model_learned}; do run $profile $(shape $profile) $setting; done
done
