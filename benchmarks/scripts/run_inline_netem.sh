#!/bin/bash
# Inline bytes in the tool result against descriptor plus fetch, on kernel-shaped links (REPORT.md section 17, item 2).
# Four server settings per link: off, always inline, the inline rule with the link configured, and with the link learned
# from client reports. Needs Docker running. Writes results/netem_docker/inline[_large]_<link>_<setting>.csv.
#   benchmarks/scripts/run_inline_netem.sh [profile ...]            default: lan wan cellular; results of 2K to 20K rows
#   LARGE=1 benchmarks/scripts/run_inline_netem.sh                  results of 10K to 80K rows, nine repetitions
#   CONFIGS="off always" benchmarks/scripts/run_inline_netem.sh wan
cd "$(dirname "$0")/../.." || exit 1
mkdir -p results/netem_docker
COMPOSE="docker compose -f benchmarks/netem_docker/compose.yml"
docker build -q -f benchmarks/netem_docker/Dockerfile -t transform-netem . >/dev/null || exit 1

if [ -n "$LARGE" ]; then PREFIX=inline_large CAP=4000000 ARGS="--breakdown --large --reps 9"; else PREFIX=inline CAP=1000000 ARGS="--breakdown"; fi
shape() {  # delay_ms rate_mbit loss_pct
  case $1 in
    lan) echo "1 1000 0" ;; wan) echo "40 50 0" ;; cellular) echo "80 10 0.1" ;;
    *) echo "unknown profile $1" >&2; exit 1 ;;
  esac
}
run() {  # profile delay rate loss setting
  export PROFILE=${PREFIX}_$1_$5 NETEM_DELAY_MS=$2 NETEM_RATE_MBIT=$3 NETEM_LOSS_PCT=$4 QUICK_ARGS="$ARGS"
  unset FORMAT_INLINE_MAX_BYTES FORMAT_LATENCY_RTT_MS FORMAT_LEARN_LINK SERVER_MBPS
  case $5 in
    off) ;;
    always) export FORMAT_INLINE_MAX_BYTES=$CAP ;;
    configured) export FORMAT_INLINE_MAX_BYTES=$CAP FORMAT_LATENCY_RTT_MS=$((2 * $2)) ;;
    learned) export FORMAT_INLINE_MAX_BYTES=$CAP FORMAT_LEARN_LINK=1 SERVER_MBPS= QUICK_ARGS="$ARGS --learn" ;;
    *) echo "unknown setting $5" >&2; exit 1 ;;
  esac
  echo "== $1 $5"
  $COMPOSE up --abort-on-container-exit --exit-code-from client 2>&1 | grep -E "learned link|selector call|Error|Traceback"
  $COMPOSE down -v >/dev/null 2>&1
}
for profile in ${@:-lan wan cellular}; do
  for setting in ${CONFIGS:-off always configured learned}; do run $profile $(shape $profile) $setting; done
done
