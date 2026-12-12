#!/bin/bash
# One table at five sizes on kernel-shaped links: each arm forced, then the selector, under three server settings.
# Needs Docker running.
#   rules           fixed inline cutoff, then the blob with the least transfer and decode time, behind a link
#   rules_inline    the same plus the inline rule (FORMAT_INLINE_MAX_BYTES with the round-trip time configured)
#   model           FORMAT_DELIVERY_COST=1 with the link speed and round-trip time configured
# Writes results/netem_docker/delivery_<link>_<setting>.csv; benchmarks.analysis.delivery_cost turns them into a table.
#   benchmarks/scripts/run_delivery_netem.sh [profile ...]        default: lan wan cellular
#   CONFIGS="rules model" benchmarks/scripts/run_delivery_netem.sh wan
cd "$(dirname "$0")/../.." || exit 1
mkdir -p results/netem_docker
COMPOSE="docker compose -f benchmarks/netem_docker/compose.yml"
docker build -q -f benchmarks/netem_docker/Dockerfile -t transform-netem . >/dev/null || exit 1

ARGS="--rows ${ROWS:-100,400,1600,6400,25600} --reps ${REPS:-7}"
shape() {  # delay_ms rate_mbit loss_pct
  case $1 in
    lan) echo "1 1000 0" ;; wan) echo "40 50 0" ;; cellular) echo "80 10 0.1" ;;
    *) echo "unknown profile $1" >&2; exit 1 ;;
  esac
}
run() {  # profile delay rate loss setting
  export PROFILE=delivery_$1_$5 NETEM_DELAY_MS=$2 NETEM_RATE_MBIT=$3 NETEM_LOSS_PCT=$4 FORMAT_TEXT_ARMS=1 QUICK_ARGS="$ARGS"
  unset FORMAT_INLINE_MAX_BYTES FORMAT_LATENCY_RTT_MS FORMAT_DELIVERY_COST
  case $5 in
    rules) ;;
    rules_inline) export FORMAT_INLINE_MAX_BYTES=1000000 FORMAT_LATENCY_RTT_MS=$((2 * $2)) ;;
    model) export FORMAT_DELIVERY_COST=1 FORMAT_LATENCY_RTT_MS=$((2 * $2)) ;;
    *) echo "unknown setting $5" >&2; exit 1 ;;
  esac
  echo "== $1 $5"
  $COMPOSE up --abort-on-container-exit --exit-code-from client 2>&1 | grep -E "text arm|Error|Traceback"
  $COMPOSE down -v >/dev/null 2>&1
}
for profile in ${@:-lan wan cellular}; do
  for setting in ${CONFIGS:-rules rules_inline model}; do run $profile $(shape $profile) $setting; done
done
