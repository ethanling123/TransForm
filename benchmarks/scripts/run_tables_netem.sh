#!/bin/bash
# Table results on kernel-shaped links: each sent as JSON, as JSON with Content-Encoding, or through the selector.
# Needs Docker running and the data of the set under data/.
#   json            JSON records in the reply as the MCP library sends them, as text and as structured content
#   jsononce        the records once, as compact JSON text (also jsononce_http_zstd, jsononce_http_br)
#   json_http_zstd, json_http_br   the same reply with that Content-Encoding (FORMAT_TRANSPORT_CODEC)
#   json_http_auto  the encoding chosen per reply by cost (python-server/transport_codec.py)
#   selector        min_latency, the selector's rules with the link speed configured
#   model_cost      the same with FORMAT_DELIVERY_COST=1, FORMAT_COST_AWARE=1 and the round-trip time configured
#   <selector setting>_http_auto   that setting with its replies encoded as well
# DATASET picks the results: bird (default; every query of BIRD dev run on the server), spider (Spider dev), tpcds
# (slices of catalog_sales, each three times), lineitem, acs or ontime (slices of the tables that
# benchmarks/datasets/hostage.py writes, each three times), or live (the queries a model wrote,
# results/live/calls.json). Writes results/tables/<set><link>_<setting>$SUFFIX.csv, <set> being empty or the set's
# name and an underscore.
#   benchmarks/scripts/run_tables_netem.sh [profile ...]        default: lan wan cellular
#   CONFIGS="json model_cost" LIMIT=200 benchmarks/scripts/run_tables_netem.sh wan
#   DATASET=tpcds benchmarks/scripts/run_tables_netem.sh;  SUFFIX=_r2 benchmarks/scripts/run_tables_netem.sh
cd "$(dirname "$0")/../.." || exit 1
mkdir -p results/tables
COMPOSE="docker compose -f benchmarks/netem_docker/compose_tables.yml"
docker build -q -f benchmarks/netem_docker/Dockerfile -t transform-netem . >/dev/null || exit 1
fill() {  # command that copies from /src into the volume, once: a bind mount is slow to query
  docker run --rm --entrypoint sh -v transform_bird_data:/bird -v "$PWD/data:/src:ro" transform-netem -c "$1" || exit 1
}
docker volume inspect transform_bird_data >/dev/null 2>&1 || docker volume create transform_bird_data >/dev/null
case ${DATASET:=bird} in
  bird) PREFIX="" DATA_ARGS="" BIRD_ROOT=/bird
    fill "[ -d /bird/dev_databases ] || { cp /src/dev_20240627/dev.json /bird/ && cp -r /src/dev_20240627/dev_databases /bird/; }" ;;
  spider) PREFIX=spider_ DATA_ARGS="--dev /bird/spider/dev.json --sql-field query --exclude none" BIRD_ROOT=/bird/spider
    fill "[ -d /bird/spider ] || { mkdir /bird/spider && cp /src/spider_data/dev.json /bird/spider/ && cp -r /src/spider_data/database /bird/spider/dev_databases; }" ;;
  tpcds) PREFIX=tpcds_ DATA_ARGS="--tpcds /bird/tpcds_catalog_sales_sf1.parquet" BIRD_ROOT=/bird
    fill "[ -f /bird/tpcds_catalog_sales_sf1.parquet ] || cp /src/tpcds_catalog_sales_sf1.parquet /bird/" ;;
  lineitem|acs|ontime) PREFIX=${DATASET}_ BIRD_ROOT=/bird  # the tables of "Don't Hold My Data Hostage" (benchmarks/datasets/hostage.py)
    DATA_ARGS="--tpcds /bird/hostage/$DATASET.parquet --shapes 10000x0,100000x16,300000x16"
    fill "[ -f /bird/hostage/acs.parquet ] || { mkdir -p /bird/hostage && cp /src/hostage/lineitem_sf1.parquet /bird/hostage/lineitem.parquet && cp /src/hostage/acs.parquet /src/hostage/ontime.parquet /bird/hostage/; }" ;;
  live) PREFIX=live_ DATA_ARGS="--dev /bird/live_calls.json --exclude none" BIRD_ROOT=/bird  # the calls of benchmarks/sweeps/live_agent.py
    fill "[ -d /bird/dev_databases ] || { cp /src/dev_20240627/dev.json /bird/ && cp -r /src/dev_20240627/dev_databases /bird/; }"
    docker run --rm --entrypoint sh -v transform_bird_data:/bird -v "$PWD/results/live:/src:ro" transform-netem -c "cp /src/calls.json /bird/live_calls.json" || exit 1 ;;
  *) echo "unknown DATASET $DATASET" >&2; exit 1 ;;
esac
export BIRD_ROOT

shape() {  # delay_ms rate_mbit loss_pct
  case $1 in
    lan) echo "1 1000 0" ;; wan) echo "40 50 0" ;; cellular) echo "80 10 0.1" ;;
    *) echo "unknown profile $1" >&2; exit 1 ;;
  esac
}
run() {  # profile delay rate loss setting
  export OUT=$PREFIX$1_$5$SUFFIX NETEM_DELAY_MS=$2 NETEM_RATE_MBIT=$3 NETEM_LOSS_PCT=$4 TABLE_ARGS="$DATA_ARGS ${LIMIT:+--limit $LIMIT}"
  unset FORMAT_LATENCY_RTT_MS FORMAT_COST_AWARE FORMAT_DELIVERY_COST FORMAT_TRANSPORT_CODEC
  local setting=$5
  case $setting in *_http_*)
    setting=${5%_http_*}
    export FORMAT_TRANSPORT_CODEC=${5##*_http_} TABLE_ARGS="$TABLE_ARGS --http-encoding ${5##*_http_}" ;;
  esac
  case $setting in
    json) TABLE_ARGS="$TABLE_ARGS --mode json" ;;
    jsononce) TABLE_ARGS="$TABLE_ARGS --mode jsononce" ;;
    selector) TABLE_ARGS="$TABLE_ARGS --mode selector" ;;
    model_cost) export FORMAT_DELIVERY_COST=1 FORMAT_COST_AWARE=1 FORMAT_LATENCY_RTT_MS=$((2 * $2)) TABLE_ARGS="$TABLE_ARGS --mode selector" ;;
    *) echo "unknown setting $5" >&2; exit 1 ;;
  esac
  echo "== $OUT"
  $COMPOSE up --abort-on-container-exit --exit-code-from client 2>&1 | grep -E "queries,|skip |Error|Traceback"
  $COMPOSE down >/dev/null 2>&1
}
for profile in ${@:-lan wan cellular}; do
  for setting in ${CONFIGS:-json json_http_zstd json_http_br json_http_auto selector model_cost model_cost_http_auto}; do
    run $profile $(shape $profile) $setting
  done
done
