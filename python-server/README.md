# TransForm Python server

Python implementation of the TransForm MCP server: a control plane (small JSON over MCP) plus a data plane
(Parquet, Arrow IPC, raw and gzip payloads over HTTP), with a format selector that picks the representation
per result. It exposes the same 18 MCP tools, with the same argument schemas, as `../java-server/`
(checked with `python -m benchmarks.analysis.parity --a <python-port> --b <java-port>` from the repo root).

Restored from the original Python implementation (commit `55de98c`) and changed in three places:
- duplicate SQL column names are renamed (`name`, `name_1`) instead of failing,
- mixed-type SQLite columns are cast to strings, and invalid UTF-8 text is replaced,
- the `describe_and_fetch_result` tool was added (Java had it, Python did not).

It runs on the stock `mcp` package; the vendored SDK fork from the old tree is not needed.

## Run

```bash
cd python-server
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
BIRD_SQLITE_ROOT=/path/to/dev_20240627 PARQUET_ENCODING_STRATEGY=data_driven \
  .venv/bin/uvicorn server_app:app --host 127.0.0.1 --port 8000
```

MCP endpoint: `http://localhost:8000/mcp/mcp`. The client and sweep scripts are in `../client/`.

## Configuration (environment)

| Variable | Default | Meaning |
|---|---|---|
| `BIRD_SQLITE_ROOT` | none | folder holding `dev_databases/<db>/<db>.sqlite` (BIRD and Spider layout) |
| `PARQUET_COMPRESSION` | `zstd` | Parquet codec (`snappy` was the default before the zstd comparison in REPORT.md) |
| `PARQUET_ENCODING_STRATEGY` | `default` | `data_driven` picks per-column encodings (the paper's setting) |
| `ARROW_IPC_COMPRESSION` | `zstd` | `none`, `lz4` or `zstd`; a reader needs zstd support in its Arrow build (pyarrow has it) |
| `FORMAT_COST_AWARE` | off | `1` enables the experimental cost-aware unstructured selector (`min_latency` only, needs `FORMAT_LATENCY_NETWORK_MBPS` > 0): sizes are sampled estimates, nothing is compressed to choose, and compute time is scored with transfer time (see `cost_model.py`) |
| `FORMAT_INLINE_MAX_BYTES` | `0` (off) | experimental: a blob arm whose bytes are at most this many is returned inside the tool result's `_meta` (key `transform/inline`, base64 with a sha256) instead of behind a URL. Measured gain up to about 460 KB on WAN and cellular and none on a LAN (REPORT.md section 17); 65536 is a reasonable value. Hosts that forward `_meta` to the model would put the base64 in context |
| `FORMAT_LEARN_LINK` | off | `1`: with no `FORMAT_LATENCY_NETWORK_MBPS`, use the median throughput of the last ten client-reported downloads of 200 KB or more (`record_format_outcome` with `bytes` and `latency_s`), and with no `FORMAT_LATENCY_RTT_MS` the median reported round trip (`rtt_s`, which `client.mcp_client.measure_rtt` takes from `GET /ping`); one estimate for the whole server |
| `TRANSFORM_SECURE` | off | `1`: secure data plane. Each key in `MCP_API_KEYS` (`alice:key1,bob:key2`) is a principal and only sees its own result handles; fetch links carry `exp` and `sig` (HMAC, bound to path and principal); descriptors carry a signed `grant` (Ed25519) with the requested result id and a payload digest, which `client/verify.py` checks. See `SECURITY_DESIGN.md` |
| `TRANSFORM_URL_TTL_S` | 300 | Lifetime of a signed fetch link and its grant |
| `TRANSFORM_PUBLIC_ORIGIN` | `http://localhost:8000` | Origin written into every URL the server mints; set it to the address clients reach this server at |
| `TRANSFORM_URL_SECRET`, `TRANSFORM_SIGNING_KEY` | random per process | HMAC secret for links and base64 Ed25519 private key for grants; set both for multi-worker or two-machine runs |
| `FORMAT_LATENCY_RTT_MS` | `0` | with a link speed set, inline only while the extra base64 transfer time is less than this round trip |
| `FORMAT_TEXT_ARMS` | on | zstd-compressed JSON (`json_zstd_blob`) is a selector candidate for tables in `large_result_auto` and `bird_query_run_inline`, scored with Parquet and Arrow for `min_bytes` and `min_latency`; `0` removes it. Clients decode it with `decode.content_codec` and `decode.uncompressed_bytes` |
| `FORMAT_HINTS_SAMPLE_ROWS` | `0` (off) | a table with more rows than this is sized for the selector from a sample of this many rows (`size_predictor.py`) instead of encoding every arm in full; only the arm that is fetched is then encoded. `2000` is the measured setting |
| `FORMAT_TEXT_ARMS_MAX_JSON_BYTES` | `1000000` | tables whose JSON is larger than this (or at most `FORMAT_HINTS_JSON_OBVIOUS_WINNER_BYTES`, which go inline) are not encoded as compressed JSON |
| `FORMAT_DELIVERY_COST` | off | `1`: one cost model (`delivery_cost.py`) picks the arm and how it is delivered for a table: JSON inline, a blob in `_meta`, a blob behind a link, or a stream, each priced in round trips, transfer, encode and decode. It replaces the inline cutoff above 4,096 bytes and the `FORMAT_INLINE_MAX_BYTES` rule. Text and other bytes are priced the same way: the text itself in the tool result, or the payload raw, gzip, zstd or brotli in `_meta` or behind a link; with `FORMAT_COST_AWARE=1` the codec sizes come from a sample and compression time is counted. The time targets need a link speed and a round-trip time (configured, or learned with `FORMAT_LEARN_LINK=1`); without them the old rules apply. Not used with `use_mab` |
| `FORMAT_DELIVERY_INLINE_MAX_BYTES` | `1000000` | with `FORMAT_DELIVERY_COST=1`: nothing larger than this is put in a tool result |
| `FORMAT_DELIVERY_DESCRIPTOR_BYTES` | `500` | with `FORMAT_DELIVERY_COST=1`: the bytes the reply spends describing a delivery, as the cost model prices them |
| `FORMAT_TRANSPORT_CODEC` | off | compress JSON responses of 500 bytes or more with `Content-Encoding` when the client accepts it (`transport_codec.py`): `zstd`, `br` or `gzip`, or `auto` to choose zstd, brotli, gzip or none for each response of 150 bytes or more by compression time, decompression time and transfer at the link speed (zstd when no link speed is known) |
| `FORMAT_GENERIC_EXTRACT` | off | for text and JSON results sent with `deliver_result` / `generic_result_auto`: `smaller` sends an embedded array of flat records through the table arms only when that is fewer bytes than the whole result compressed, `always` whenever the split is exact (see "Generic results") |
| `FORMAT_SELECT_TARGET` | `min_latency` | `min_bytes`, `min_latency` or `min_time_to_first_rows` |
| `FORMAT_LATENCY_NETWORK_MBPS` | `0` | link rate the latency target assumes; at 0 it falls back to bytes |
| `SQLITE_QUERY_TIMEOUT_S` | `30` | queries slower than this are interrupted |
| `TRANSFORM_SCRATCH_DIR` | the source folder | where generated files go (`data/materialized/`, `results/`); the benchmark scripts use `results/scratch/` |
| `MCP_API_KEY` | unset | when set, every request needs `Authorization: Bearer <key>` |

## Unstructured payload arms

Results registered with `POST /materialized-raw` (images, audio, text, any bytes) are served by five arms, and
`large_result_auto` picks one from the exact sizes (`describe_result_formats` shows them):

| Arm | Route | Notes |
|---|---|---|
| `text_inline` | none (in the tool result) | text up to 256 KB; for the min_bytes and min_latency targets, texts under 4 KB stay inline |
| `raw_blob` | `/raw/{id}` | as uploaded |
| `gzip_blob` | `/raw-gzip/{id}` | sent with `Content-Encoding: gzip`, so HTTP clients decode it themselves |
| `zstd_blob` | `/raw-zstd/{id}` | zstd level 3 |
| `brotli_blob` | `/raw-brotli/{id}` | brotli level 5 |

The zstd and brotli arms carry no `Content-Encoding` header. The response sets `X-Payload-Codec`,
`X-Uncompressed-Bytes` and `X-Original-Content-Type`, and the `large_result_auto` descriptor repeats the codec and the
uncompressed size. A client decompresses with the codec and the size, for example
`pyarrow.Codec("zstd").decompress(body, decompressed_size=n)`.

Payloads over 1 MB are sampled first: if the first 256 KB barely compresses (PNG, JPEG, Opus, zip), the codec arms are
left out of the hints and `raw_blob` wins, instead of compressing something that will not shrink. These arms exist only
in the Python server; the Java server has `text_inline`, `raw_blob` and `gzip_blob` only.

## Generic results (text and nested JSON)

`deliver_result(value)` in `server_app.py` sends whatever a tool returns through the selector: a `str` is a text result,
anything else a JSON value. The tool `generic_result_auto(result_id)` does the same for a payload registered with
`POST /materialized-raw`: `application/json` is delivered as the value it holds, `text/*` as that exact text, and other
types go to `large_result_auto` unchanged. No arm is added; the logic is in `generic_result.py`.

- At most `FORMAT_HINTS_JSON_OBVIOUS_WINNER_BYTES` (4,096): inline, `chosen_format` `text_inline` or `json`.
- Larger: the bytes are registered (`text/plain` or `application/json`) and go through the unstructured arms above.
- Off by default, because on recorded tool results it is almost never smaller: a JSON result that holds one array of flat
  records (the value itself, or the largest array one level down) can instead have the array sent through the table arms (`json_zstd_blob`, `parquet_blob`, `arrow_ipc_blob`, the streams) with the
  rest inline. This needs the array over the cutoff, the rest (the envelope) at most the cutoff, and an exact round trip:
  the same keys in the same order in every record, scalar values only, and columns that Arrow and pandas give back
  unchanged (integers next to floats or next to nulls are refused). A text result is only split when one of six
  `json.dumps` styles rebuilds it byte for byte. With `FORMAT_GENERIC_EXTRACT=smaller` the split is used only
  when the envelope plus the smallest table arm is fewer bytes than the whole result in its smallest codec arm.

The structured content is that of `large_result_auto` for the part that went through the selector, plus `generic`:
`kind` (`text`, `json` or `json_records`), `shape` (the census shapes), `bytes`, and for `json_records` the `pointer`
(JSON Pointer of the array: `""` for the whole value, `/items` for a key), the `envelope` (the value with the array
replaced by `[]`), `rows` and `text_style` (the `json.dumps` arguments that rebuild a text result, else null).
`client.mcp_client.fetch_generic_result` fetches, decodes and reassembles any of these into the text or value.

Measured on recorded tool results (`benchmarks/analysis/generic_arm.py`), the split almost never beats compressing the
whole result, because the tables are small and their smallest arm is compressed JSON; sending text and JSON over the
cutoff through the codec arms is where the bytes are saved. Python server only.

## Gateway (other MCP servers behind the selector)

[gateway.py](gateway.py) puts the selector in front of MCP servers that were not written for it. It connects to the
servers named in a config file (the `mcpServers` form MCP clients use: `command`, `args`, `env` for a stdio server, `url`
for a streamable HTTP one), offers their tools under their own names at `/gateway/`, and serves the data plane on the
same origin:

```bash
TRANSFORM_GATEWAY_CONFIG=servers.json .venv/bin/python -m uvicorn gateway:app --port 8000
```

A tool call is forwarded to the server that owns the tool. What comes back:

- A result whose text and structured content together are at most the inline cutoff, and any error: as the upstream
  sent it.
- Larger: each text block over the cutoff, and the structured content if it is over the cutoff, goes through
  `deliver_result`. A text block over 512 bytes that is the structured content serialised (servers often send both) is
  not sent; the client writes it again from the structured content. A result of many small blocks goes out as one JSON
  value. Images and other blocks pass through. If no part would change, the result is forwarded unchanged.

The reply lists the parts under `gateway` in its structured content, and `client.mcp_client.open_gateway_result` (or
`call_gateway_tool`) fetches, decodes and returns the result the upstream server gave. Two servers offering the same
tool name are refused at start.

| Variable | Default | Effect |
|---|---|---|
| `TRANSFORM_GATEWAY_CONFIG` | unset | path of the config file; without it the gateway has no tools |
| `TRANSFORM_GATEWAY_PASSTHROUGH` | off | `1`: every result is forwarded unchanged (the baseline in measurements) |
| `TRANSFORM_GATEWAY_RECORD` | unset | path of a file that gets one JSON line per call: server, tool, arguments, the upstream's result and its time |
| `TRANSFORM_GATEWAY_SLIM` | off | `1`: a text or JSON part is listed as `{"v": value}` or `{"z": {"k": kind, "c": codec, "n": bytes, "d": base64 or "u": url}}`, in place of the full description of the delivery. Measured with `FORMAT_DELIVERY_DESCRIPTOR_BYTES=100` and `FORMAT_HINTS_JSON_OBVIOUS_WINNER_BYTES=512` |

Recorded runs of MCPMark, MCP-Atlas and DynamicMCPBench are replayed through it by `benchmarks/gateway/` (REPORT.md,
section 21). Python server only.

## Arm registry

Every way of delivering a result is an arm, defined once in [arms.py](arms.py) (`ArmSpec`: modality, container, codec,
level, transport, `selectable`). The selector and the bandit only see selectable arms; the rest are fetched on request.

- `list_arms` returns the registry. `fetch_arm(arm, result_id)` returns a descriptor for any blob arm.
- Registered but never chosen by the selector: `parquet_{none,gzip,lz4,zstd1,zstd3,zstd9}_blob`,
  `arrow_ipc_{lz4,zstd}_blob`.
- `GET /data/{handle}` serves any minted handle by the arm it was minted for and adds `X-Payload-Codec` and
  `X-Content-Digest` (sha256). The old routes (`/blobs`, `/ipc-blobs`, `/streams`, `/raw*`) are unchanged.
- Descriptors keep their old fields and add `format`, `modality`, `mime_type`, `codec`, `data_url`, and `size` and
  `digest` when the encoded bytes are already in memory.
- `tests/golden_arm_bytes.json` holds digests of what every existing arm served before the registry; the tests fail if
  those bytes change.

## Known limitations

- A query that returns zero rows is rejected ("Empty result"); there is nothing to transport.
- Gold queries slower than the timeout fail (BIRD dev 518 and 701 take 32 s and 168 s in plain SQLite).
- The security gaps listed in `../REPORT.md` (shared bearer key, no result expiry, wide-open CORS) are unchanged.

## Model-aware arms (experimental, Python only)

`large_result_auto` takes an optional `consumer`: `"vision"` returns an image scaled to a vision model's input limits
(long edge 1568 px and 1568 visual tokens, the Claude standard tier; the original is kept when scaling would not make the
file smaller), `"asr"` returns 16 kHz mono 16-bit WAV. The arms are `image_fit_blob` and `audio_16k_blob`, registered
as lossy and never chosen by the selector. They need Pillow (in `requirements.txt`) and `ffmpeg` on the PATH. The extra
argument exists only in this server, so the tool schema no longer matches the Java server's for `large_result_auto`. The
provider's own resampler differs from Pillow's, so "the model sees the same thing" is approximate. Measured on the 212
M3-Bench images and 14 speech clips: `benchmarks/sweeps/model_aware.py`.

## Conditional and ranged fetches

The raw, Parquet and Arrow IPC blob routes send an `ETag` (the handle and the byte count, so no hashing per response), answer `If-None-Match` with `304`, and
accept a single `Range: bytes=a-b` header (`206`). Measured in REPORT.md section 17: a repeat of an unchanged 4.5 MB
result takes 0.1 s instead of 0.9 s on WAN; parallel ranges did not make a download faster.

