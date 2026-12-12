# TransForm: choosing how MCP tool results travel

Code and benchmarks for TransForm, an MCP server that decides for each tool result how it reaches the client: as JSON in the reply, or as compressed JSON, Parquet or Arrow IPC carried in the reply's `_meta`, behind an HTTP link, or as a chunk stream. The decision is made per result and for the link at hand by one delivery cost model. The repository also holds the gateway that applies the same selection to the results of unmodified MCP servers, and the scripts behind every table and figure of the paper.

Repository: https://github.com/ethanling123/TransForm

## Layout

| Path | Contents |
|---|---|
| `python-server/` | The MCP server, the gateway and their tests. Its README lists the tools, the HTTP routes and every environment variable |
| `client/` | Python client that speaks the control plane and fetches from the data plane |
| `benchmarks/` | Workload drivers, the emulated-link setup, the analysis scripts and the run scripts. Its README gives the commands for each experiment |
| `DATA.md` | Where each dataset comes from and where the scripts expect it |
| `paper/` | Camera-ready paper source (`main.tex`, `references.bib`, `figures/`) |

## Setup

The server and the client use different versions of the `mcp` package, so each has its own environment.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

```bash
python3 -m venv python-server/.venv && python-server/.venv/bin/pip install -r python-server/requirements.txt
```

The experiments on emulated links run the server and the client in two containers that shape their traffic with `tc netem`. They need Docker and one image:

```bash
docker build -f benchmarks/netem_docker/Dockerfile -t transform-netem .
```

## Running the server

```bash
cd python-server && BIRD_SQLITE_ROOT=../data/dev_20240627 .venv/bin/uvicorn server_app:app --host 127.0.0.1 --port 8000
```

The MCP endpoint is `http://localhost:8000/mcp/mcp`. The tests run with:

```bash
cd python-server && .venv/bin/python -m unittest discover -s tests
```

## Reproducing the paper

Fetch the data first (`DATA.md`). Each experiment has a run script that writes CSV files under `results/` and an analysis module that turns them into the tables. `benchmarks/README.md` has the exact commands, including the repeated runs.

| In the paper | Run | Analyze |
|---|---|---|
| Census of tool results (Figure 1) | `python -m benchmarks.sweeps.census` | `python -m benchmarks.analysis.census` |
| BIRD on emulated links (Table 1, Figure 3) | `benchmarks/scripts/run_tables_netem.sh` | `python -m benchmarks.analysis.table_transport` |
| TPC-DS and the three large tables (Table 2) | `DATASET=tpcds\|lineitem\|acs\|ontime benchmarks/scripts/run_tables_netem.sh` | `python -m benchmarks.analysis.table_transport` |
| Recorded agent runs, bytes (Table 3) | `benchmarks/scripts/run_gateway_replay.sh` | `python -m benchmarks.analysis.gateway_replay` |
| Recorded agent runs, time and ablation (Table 5) | `benchmarks/scripts/run_gateway_netem.sh` | `python -m benchmarks.analysis.gateway_replay` |
| Live agent run (Table 4) | `python -m benchmarks.sweeps.live_agent`, then `DATASET=live benchmarks/scripts/run_tables_netem.sh` | `python -m benchmarks.analysis.live_agent` |
| One table at five sizes (Figure 4) | `benchmarks/scripts/run_delivery_netem.sh` | `python -m benchmarks.analysis.delivery_cost` |
| Sampled sizes | none | `python -m benchmarks.analysis.size_predictor` |

Measurements are not in the repository. The numbers in the paper come from one host (Apple M4 Pro, 14 cores, 48 GB) and will differ on other hardware.

## Paper

`paper/main.tex` is the paper, "TransForm: Choosing How MCP Tool Results Travel, per Result and per Link" (Ling and Liu). It extends the NOVAS workshop version by Mukkera and Liu (cited as `transformNovas2026` in `references.bib`). Build with [Tectonic](https://tectonic-typesetting.github.io/):

```bash
cd paper && tectonic -o figures figures/figures.tex && tectonic main.tex
```

Figures are included from `figures/figures.pdf` (12 pages, one figure per page). Built `paper/*.pdf` files stay local via `.gitignore`, while `figures/figures.pdf` is tracked so `main.tex` can be compiled directly without rebuilding TikZ.
