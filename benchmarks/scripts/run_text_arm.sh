#!/bin/bash
# The selector on BIRD dev and Spider dev without and with compressed JSON as a candidate arm (FORMAT_TEXT_ARMS=0, then 1),
# back to back on localhost so the latencies compare. Same server settings as run_matrix.sh and run_dataset.sh.
# Writes results/text_arm/{bird,spider}_selector_{off,on}.csv.
#   benchmarks/scripts/run_text_arm.sh [bird] [spider]        default: both
cd "$(dirname "$0")/../.." && source benchmarks/scripts/common.sh
mkdir -p results/text_arm

run() {  # name dev.json sqlite-root sql-field exclude
  for arm in off on; do
    stop_servers
    start_python_server text_arm_$1_$arm FORMAT_TEXT_ARMS=$([ $arm = on ] && echo 1 || echo 0) BIRD_SQLITE_ROOT=$3 PARQUET_ENCODING_STRATEGY=data_driven
    $PY -m benchmarks.sweeps.selector --dev $2 --sql-field $4 --exclude "$5" --out results/text_arm/$1_selector_$arm.csv \
      > results/logs/text_arm_$1_$arm.log 2>&1
    echo "$1 $arm: $(tail -1 results/logs/text_arm_$1_$arm.log)"
  done
  stop_servers
}
for name in ${@:-bird spider}; do
  case $name in
    bird) run bird data/dev_20240627/dev.json $PWD/data/dev_20240627 SQL 518,701 ;;
    spider) run spider data/spider_data/dev.json $PWD/data/spider_root query "" ;;
    *) echo "unknown dataset $name" >&2; exit 1 ;;
  esac
done
