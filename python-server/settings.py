"""Configuration read from the environment, and the defaults behind it.

Every variable is read when it is needed, not at import, so tests and benchmark scripts can change it per call. The
variables are listed in README.md.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Optional

ROOT = Path(__file__).parent
# Where the server writes generated files (registered results); defaults to the source folder.
SCRATCH = Path(os.environ.get("TRANSFORM_SCRATCH_DIR", ROOT))
MATERIALIZED_DIR = SCRATCH / "data" / "materialized"
MATERIALIZED_RAW_DIR = SCRATCH / "data" / "materialized_raw"
RESULTS_DIR = SCRATCH / "results" / "materialized"

TRUTHY = ("1", "true", "yes")


def env_flag(name: str, truthy: Iterable[str] = TRUTHY) -> bool:
    """Whether a feature that is off by default is switched on."""
    return os.environ.get(name, "").strip().lower() in truthy


def env_flag_default_on(name: str) -> bool:
    """Whether a feature that is on by default is left on: off only for 0, false, no or off."""
    return os.environ.get(name, "").strip().lower() not in ("0", "false", "no", "off")


def env_int(name: str, default: int, minimum: Optional[int] = None) -> int:
    """The variable as an integer, or *default* when it is unset, empty or not a number."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return value if minimum is None else max(minimum, value)


def env_float(name: str, default: float, minimum: Optional[float] = None) -> float:
    """The variable as a float, or *default* when it is unset, empty or not a number."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if minimum is None else max(minimum, value)


def env_str(name: str, default: str = "") -> str:
    return os.environ.get(name, "").strip() or default


def env_choice(name: str, choices: Iterable[str], default: str) -> str:
    """The variable, lowercased, if it is one of *choices*; else *default*."""
    value = os.environ.get(name, "").strip().lower()
    return value if value in choices else default


# ----- Encodings ---------------------------------------------------------------------------------------------------

PARQUET_COMPRESSIONS = ("snappy", "gzip", "zstd", "brotli", "lz4", "none")
ENCODING_STRATEGIES = ("default", "data_driven")
ARROW_IPC_COMPRESSIONS = ("none", "lz4", "zstd")


def parquet_compression() -> str:
    return env_choice("PARQUET_COMPRESSION", PARQUET_COMPRESSIONS, "zstd")


def encoding_strategy() -> str:
    return env_choice("PARQUET_ENCODING_STRATEGY", ENCODING_STRATEGIES, "default")


def arrow_ipc_compression() -> str:
    return env_choice("ARROW_IPC_COMPRESSION", ARROW_IPC_COMPRESSIONS, "zstd")


def default_codecs() -> tuple[str, str, str]:
    """(Parquet codec, Parquet encoding strategy, Arrow IPC codec) of the process."""
    return parquet_compression(), encoding_strategy(), arrow_ipc_compression()


def text_arms_enabled() -> bool:
    """Compressed JSON (json_zstd_blob) is a selector candidate for tables unless FORMAT_TEXT_ARMS=0."""
    return env_flag_default_on("FORMAT_TEXT_ARMS")


def text_arms_max_json_bytes() -> int:
    """Tables whose JSON is larger than this are not tried as text: columnar wins there and encoding the JSON is not free."""
    return env_int("FORMAT_TEXT_ARMS_MAX_JSON_BYTES", 1_000_000, minimum=0)


# ----- Limits ------------------------------------------------------------------------------------------------------

MAX_MATERIALIZED_ROWS = 1_000_000
MAX_JSON_CELLS = 5_000_000
MAX_INLINE_TEXT_BYTES = 256 * 1024  # largest text returned in the tool result
DEFAULT_ROWS_PER_CHUNK = 8192
DEFAULT_MAX_ROWS = 500_000  # rows a SQL tool keeps of a query result


def json_cells_cap() -> Optional[int]:
    """Most cells (rows times columns) the JSON tools return: DISABLE_JSON_CAP=1 lifts the cap and
    MAX_JSON_CELLS_OVERRIDE sets another (0 or less lifts it too)."""
    if env_flag("DISABLE_JSON_CAP", TRUTHY + ("y",)):
        return None
    cap = env_int("MAX_JSON_CELLS_OVERRIDE", MAX_JSON_CELLS)
    return cap if cap > 0 else None


def result_cache_max_bytes() -> int:
    return env_int("RESULT_CACHE_MAX_BYTES", 64 * 1024 * 1024, minimum=0)


def sqlite_timeout_s() -> float:
    return env_float("SQLITE_QUERY_TIMEOUT_S", 30.0)


def rtt_ms_configured() -> float:
    return env_float("FORMAT_LATENCY_RTT_MS", 0.0)


def inline_limit_bytes() -> int:
    return env_int("FORMAT_INLINE_MAX_BYTES", 0, minimum=0)


# ----- URLs --------------------------------------------------------------------------------------------------------


def origin() -> str:
    """The origin of every URL the server mints: TRANSFORM_PUBLIC_ORIGIN, the address other machines reach it at."""
    return os.environ.get("TRANSFORM_PUBLIC_ORIGIN", "").strip().rstrip("/") or "http://localhost:8000"


def url(path: str) -> str:
    return origin() + path
