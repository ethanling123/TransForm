#!/bin/bash
# Compressed JSON against the other table arms on kernel-shaped links: tables of 100 to 6,400 rows, each arm forced, then
# the selector with the arm as a candidate (FORMAT_TEXT_ARMS=1). Needs Docker running.
# Writes results/netem_docker/text_arm_<link>.csv.
#   benchmarks/scripts/run_text_arm_netem.sh [profile ...]        default: lan wan cellular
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
  echo "== $profile"
  PROFILE=text_arm_$profile NETEM_DELAY_MS=$1 NETEM_RATE_MBIT=$2 NETEM_LOSS_PCT=$3 FORMAT_TEXT_ARMS=1 QUICK_ARGS="--text-arm --reps ${REPS:-7}" \
    $COMPOSE up --abort-on-container-exit --exit-code-from client 2>&1 | grep -E "text arm|Error|Traceback"
  $COMPOSE down -v >/dev/null 2>&1
done
