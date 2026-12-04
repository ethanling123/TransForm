#!/bin/bash
# Sizing the arms from a row sample against full encodes on kernel-shaped links: four larger tables, uploaded fresh each
# repetition, then the selector call (min_latency) and the fetch. Needs Docker running.
# Writes results/netem_docker/sizing_<link>_{full,sample}.csv.
#   benchmarks/scripts/run_sample_sizing_netem.sh [profile ...]        default: lan wan cellular
cd "$(dirname "$0")/../.." || exit 1
mkdir -p results/netem_docker
COMPOSE="docker compose -f benchmarks/netem_docker/compose.yml"
docker build -q -f benchmarks/netem_docker/Dockerfile -t transform-netem . >/dev/null || exit 1

shape() {  # delay_ms rate_mbit loss_pct
  case $1 in
    lan) echo "1 1000 0" ;; wan) echo "40 50 0" ;; cellular) echo "80 10 0.1" ;;
    *) echo "unknown profile $1" >&2; exit 1 ;;
  esac
}
for profile in ${@:-lan wan cellular}; do
  set -- $(shape $profile)
  for mode in full sample; do
    echo "== $profile $mode"
    PROFILE=sizing_${profile}_$mode NETEM_DELAY_MS=$1 NETEM_RATE_MBIT=$2 NETEM_LOSS_PCT=$3 QUICK_ARGS="--sizing --reps ${REPS:-5}" \
      FORMAT_HINTS_SAMPLE_ROWS=$([ $mode = sample ] && echo 2000 || echo 0) \
      $COMPOSE up --abort-on-container-exit --exit-code-from client 2>&1 | grep -E "sizing |Error|Traceback"
    $COMPOSE down -v >/dev/null 2>&1
  done
done
