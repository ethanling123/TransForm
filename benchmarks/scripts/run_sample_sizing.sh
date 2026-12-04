#!/bin/bash
# Sizing the arms from a row sample (FORMAT_HINTS_SAMPLE_ROWS=2000) against full encodes, through the server:
# BIRD dev and Spider dev under all three targets, back to back on localhost, compressed JSON arm on in both.
# Writes results/size_predictor/{bird,spider}_selector_{full,sample}.csv.
#   benchmarks/scripts/run_sample_sizing.sh [bird] [spider]        default: both
cd "$(dirname "$0")/../.." && source benchmarks/scripts/common.sh
mkdir -p results/size_predictor

run() {  # name dev.json sqlite-root sql-field exclude
  for mode in full sample; do
    stop_servers
    start_python_server sample_sizing_$1_$mode FORMAT_TEXT_ARMS=1 FORMAT_HINTS_SAMPLE_ROWS=$([ $mode = sample ] && echo 2000 || echo 0) \
      BIRD_SQLITE_ROOT=$3 PARQUET_ENCODING_STRATEGY=data_driven
    $PY -m benchmarks.sweeps.selector --dev $2 --sql-field $4 --exclude "$5" --targets min_bytes,min_latency,min_time_to_first_rows \
      --out results/size_predictor/$1_selector_$mode.csv > results/logs/sample_sizing_$1_$mode.log 2>&1
    echo "$1 $mode: $(grep 'done:' results/logs/sample_sizing_$1_$mode.log)"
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
