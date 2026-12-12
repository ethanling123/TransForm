# Benchmarks

The measurements behind the paper. Each one is a client of the Python server in [`../python-server/`](../python-server):
it sends tool calls, counts the bytes that cross the connection and times each call until the client holds the decoded
result. The links are shaped in the kernel with `tc netem`, between two Docker containers.

## Layout

| Folder | What it holds |
|---|---|
| `sweeps/` | The measurement clients: `table_transport.py` (table results in each setting), `live_agent.py` (a model answering BIRD questions through the SQL tool), `census.py` (size and shape of every tool result in Toucan). |
| `gateway/` | Recorded agent runs through the gateway: `recordings.py` converts the published runs, `replay_upstream.py` serves a recording as an MCP server, `replay.py` replays it and measures, `http_compression.py` adds HTTP compression as a baseline. |
| `netem_docker/` | The image, the entrypoint that shapes a container's traffic, one compose file per experiment, and `quick.py`, the client for one table at several sizes. |
| `datasets/` | `tpcds.py` generates TPC-DS `catalog_sales`; `hostage.py` prepares TPC-H `lineitem`, ACS PUMS and Airline On-Time. |
| `scripts/` | Shell drivers, one per experiment on shaped links, and `fetch_mcpmark_runs.sh`. |
| `analysis/` | Turn the CSVs under `results/` into the tables the paper reports. |

## Setup

Run everything from the repository root. The client and the analysis scripts use `.venv` (from `requirements.txt`); the
server has its own environment, `python-server/.venv` (from `python-server/requirements.txt`). The experiments on shaped
links need Docker and build their image themselves.

`data/` and `results/` are not in the repository. [`../DATA.md`](../DATA.md) lists every source; in short:

- BIRD dev (`dev.json` and `dev_databases/`) at `data/dev_20240627/`, from the BIRD benchmark's download page.
- TPC-DS: `.venv/bin/python -m benchmarks.datasets.tpcds` writes `data/tpcds_catalog_sales_sf1.parquet`.
- The three large tables: see the docstring of `datasets/hostage.py` for the two downloads and the commands.
- Toucan-1.5M (`Agent-Ark/Toucan-1.5M` on Hugging Face, 21.8 GB) at `results/census/toucan/<config>/*.parquet`.
- The recorded agent runs: see the docstring of `gateway/recordings.py` for the three sources and where each file goes.

## Experiments

Every run on shaped links takes the links as arguments (default `lan wan cellular`) and `SUFFIX=_r2`, `SUFFIX=_r3` for
the second and third run of a setting.

### Tables against HTTP compression

```bash
benchmarks/scripts/run_tables_netem.sh                  # BIRD dev
DATASET=tpcds benchmarks/scripts/run_tables_netem.sh    # also lineitem, acs, ontime
.venv/bin/python -m benchmarks.analysis.table_transport
```

The default settings are the six of the paper: `json` (the records twice), `jsononce`, `jsononce_http_zstd`,
`jsononce_http_br`, `selector` and `model_cost`. The analysis writes `results/tables/<set>once.md` (first run),
`<set>once_repeats.md` (medians of three runs), `<set>once_chosen.md` (how each result was sent) and, for the table
slices, `<set>once_records.md` (medians when the client needs records).

### Agent traffic through the gateway

```bash
benchmarks/scripts/fetch_mcpmark_runs.sh claude-sonnet-4
.venv/bin/python -m benchmarks.gateway.recordings mcpmark --model claude-sonnet-4
benchmarks/scripts/run_gateway_replay.sh results/mcpmark/claude-sonnet-4_run-1.jsonl    # bytes, no shaped link
benchmarks/scripts/run_gateway_netem.sh results/mcpmark/claude-sonnet-4_run-1.jsonl     # seconds, shaped links
.venv/bin/python -m benchmarks.analysis.gateway_replay
```

The six MCPMark models are `claude-sonnet-4`, `deepseek-chat`, `gemini-2-5-pro`, `grok-4`, `o3` and `qwen-3-max`;
`recordings atlas` and `recordings dynamic` convert MCP-Atlas and DynamicMCPBench. The analysis writes, under
`results/gateway/`, `benchmarks.md` and `compression.md` (bytes), `repeats.md` (three runs of each setting), `netem.md`
(from the selector's rules to the cost model, one step at a time: `rules`, `rules_inline`, `cost_inline`, `model`,
`model_cost`), `encodings.md` and `by_cost.md` (the `Content-Encoding` chosen by cost).

### Live agent

```bash
VERTEX_API_KEY=... .venv/bin/python -m benchmarks.sweeps.live_agent --model gemini-2.5-flash --limit 1534 --out results/live
DATASET=live benchmarks/scripts/run_tables_netem.sh
.venv/bin/python -m benchmarks.analysis.live_agent
```

The first command needs the server running on port 8000 with `BIRD_SQLITE_ROOT` pointing at the BIRD databases. The
analysis writes `results/live/run.md` and `share.md`.

### One table at five sizes

```bash
benchmarks/scripts/run_delivery_netem.sh
.venv/bin/python -m benchmarks.analysis.delivery_cost
```

Writes `results/delivery_cost/netem.md`.

### Census of tool results

```bash
.venv/bin/python -m benchmarks.sweeps.census --local results/census/toucan --out results/census/toucan_full.csv
.venv/bin/python -m benchmarks.analysis.census
.venv/bin/python -m benchmarks.analysis.text_arm
```

Writes `results/census/toucan_full.md` and `text_arm.md` (what compressed JSON adds as an arm on the recorded tables).

### Sampled sizes

```bash
.venv/bin/python -m benchmarks.analysis.size_predictor
```

Runs in process, with no server. Writes `results/size_predictor/summary.md`.
