# Data

None of the data is in the repository. `data/` holds inputs and `results/` holds downloads of published agent runs and everything the benchmarks write; both are ignored by git.

## Tables

| Workload | Where it comes from | Where it goes |
|---|---|---|
| BIRD dev | The dev set from the BIRD benchmark site (https://bird-bench.github.io), unpacked | `data/dev_20240627/` (`dev.json` and `dev_databases/`) |
| TPC-DS `catalog_sales`, SF1 | Generated: `python -m benchmarks.datasets.tpcds` (DuckDB's `tpcds` extension) | `data/tpcds_catalog_sales_sf1.parquet` |
| TPC-H `lineitem`, SF1 | Generated: `python -I benchmarks/datasets/hostage.py lineitem` (DuckDB's `tpch` extension) | `data/hostage/lineitem_sf1.parquet` |
| ACS PUMS persons, 2023 one-year | https://www2.census.gov/programs-surveys/acs/data/pums/2023/1-Year/csv_pus.zip (597 MB; `psam_pusa.csv` and `psam_pusb.csv`). US Census Bureau, public domain | `data/hostage/raw_acs/`, then `python -I benchmarks/datasets/hostage.py acs data/hostage/raw_acs/psam_pusa.csv data/hostage/raw_acs/psam_pusb.csv` |
| Airline On-Time, January to March 2022 | https://clickhouse-public-datasets.s3.amazonaws.com/ontime/csv_by_year/2022.csv.gz (101 MB), the ClickHouse public mirror of the BTS "Reporting Carrier On-Time Performance" table | `data/hostage/raw_ontime/`, then `python -I benchmarks/datasets/hostage.py ontime data/hostage/raw_ontime/2022.csv.gz` |

The last three are the tables of Raasveldt and Mühleisen, "Don't Hold My Data Hostage" (VLDB 2017). Our copies differ from theirs:

- ACS: the paper used 9.1M rows and 274 columns. This is the 2023 one-year US person file, 3,405,809 rows and 287 columns (263 integer, 24 string, 15.2% nulls). Columns holding only digits are read as integers; codes with letters or varying leading zeros stay strings.
- On-Time: the paper used 10M rows. This is three months of 2022, 1,598,468 rows and 109 columns (80 integer, 28 string, 1 date, 9.3% nulls). The mirror was exported with non-nullable numeric columns, so missing numbers are 0 and there are no float columns.
- lineitem: 6,001,215 rows and 16 columns, no nulls.

`python -I benchmarks/datasets/hostage.py stats` prints rows, columns, types and null shares of the three files.

## Recorded agent runs

| Corpus | Where it comes from | Where it goes |
|---|---|---|
| Toucan | Hugging Face dataset `Agent-Ark/Toucan-1.5M` (about 22 GB) | `results/census/toucan/` |
| MCPMark | Hugging Face dataset `Jakumetsu/mcpmark-trajectory-log` (MIT). `benchmarks/scripts/fetch_mcpmark_runs.sh claude-sonnet-4 deepseek-chat gemini-2-5-pro grok-4 o3 qwen-3-max` | `results/mcpmark/trajectories/` |
| MCP-Atlas | Hugging Face dataset `ScaleAI/MCP-Atlas` (CC BY 4.0), file `MCP-Atlas.parquet` | `results/mcp_atlas/` |
| DynamicMCPBench | Hugging Face dataset `TokenWasteGroup/DynamicMCPBench` (CC BY 4.0), file `traces.jsonl` | `results/dynamic_mcp_bench/` |

`python -m benchmarks.gateway.recordings mcpmark|atlas|dynamic` turns each download into one JSON line per tool call, which the gateway replay reads.

## Live run

The live run calls Gemini 2.5 Flash and needs a key in `VERTEX_API_KEY`. Its results depend on the model and cannot be reproduced exactly.
