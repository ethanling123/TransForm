"""Results that are not flat tables: the shape of a text or JSON result, and the array of flat records inside a JSON value.

A tool result is text or a JSON value. Most of the bytes of a nested JSON result are often one array of flat records (an API
response with `items` and a few fields around it); `inspect` finds it so the server can send the array through the table
arms and the rest (the envelope) inline. The split is only offered when putting the array back gives exactly the result
the tool returned; everything else goes out whole through the unstructured arms.

This module does not import ``server_app``; the server and the census (benchmarks/sweeps/census.py) call into it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import pyarrow as pa

COMPACT = {"ensure_ascii": False, "separators": (",", ":")}
# json.dumps arguments tried, in order, to reproduce a text result from its parsed value: Python's default and
# JSON.stringify's compact and indented forms.
TEXT_STYLES: Tuple[Dict[str, Any], ...] = (
    COMPACT,
    {"ensure_ascii": False},
    {"ensure_ascii": False, "indent": 2},
    {"ensure_ascii": True},
    {"ensure_ascii": True, "separators": (",", ":")},
    {"ensure_ascii": True, "indent": 2},
)


def records_in(value) -> list | None:
    """The list of objects a JSON value is mostly made of: the value itself, or the largest list of objects one level down."""
    if isinstance(value, list):
        return value if value and all(isinstance(v, dict) for v in value) else None
    if isinstance(value, dict):
        lists = [v for v in value.values() if isinstance(v, list) and v and all(isinstance(x, dict) for x in v)]
        return max(lists, key=len) if lists else None
    return None


def shape_of(value) -> tuple:
    """(shape, rows, cols, records) of a parsed JSON value: json_table (objects whose values are all scalars), json_records
    (objects with nested values), json_object or json_other. records is the row list for json_table only."""
    records = records_in(value)
    if records:
        cols = len({key for record in records for key in record})
        flat = all(not isinstance(v, (dict, list)) for record in records for v in record.values())
        return ("json_table" if flat else "json_records"), len(records), cols, (records if flat else None)
    return ("json_object" if isinstance(value, dict) else "json_other"), 0, 0, None


def parse(text: str):
    """The JSON value a text result holds, or None when it is not a JSON object or array."""
    stripped = text.strip()
    if stripped[:1] not in ("[", "{"):
        return None
    try:
        return json.loads(stripped)
    except ValueError:
        return None


def classify(text: str, value=None) -> tuple:
    """(shape, rows, cols, records) of a text result. Shapes: those of `shape_of` when the text is JSON, else markdown_table,
    text or empty. Pass *value* when the text is already parsed."""
    stripped = text.strip()
    if not stripped:
        return "empty", 0, 0, None
    value = parse(stripped) if value is None else value
    if value is not None:
        return shape_of(value)
    lines = stripped.splitlines()
    table_lines = [line for line in lines if line.lstrip().startswith("|")]
    if len(table_lines) >= 3 and any(set(line.strip()) <= set("|-: ") for line in table_lines):
        return "markdown_table", len(table_lines) - 2, table_lines[0].count("|") - 1, None
    return "text", 0, 0, None


def pointer_to(key: Optional[str]) -> str:
    """JSON Pointer (RFC 6901) of a top-level key; the empty pointer is the value itself."""
    return "" if key is None else "/" + key.replace("~", "~0").replace("/", "~1")


def table_or_reason(records: list) -> Tuple[Optional[pa.Table], str]:
    """(the records as an Arrow table, "") or (None, why the table would not give the same records back).

    Refused: keys that differ between records or in order, nested values, columns Arrow cannot type or retypes (1 next to
    2.5), integers too large for it, and columns that change on the way through pandas, which the server's table path uses
    (integers or booleans next to nulls come back as floats)."""
    keys = tuple(records[0])
    if not keys or any(tuple(record) != keys for record in records):
        return None, "keys differ between records"
    if any(isinstance(v, (dict, list)) for record in records for v in record.values()):
        return None, "nested values in records"
    try:
        table = pa.Table.from_pylist(records)
        wanted = json.dumps(records)
        if json.dumps(table.to_pylist()) != wanted:
            return None, "Arrow changes a column's values"
        if json.dumps(pa.Table.from_pandas(table.to_pandas(), preserve_index=False).to_pylist()) != wanted:
            return None, "pandas changes a column's values"
    except (pa.ArrowException, ValueError, TypeError, OverflowError):
        return None, "Arrow cannot type a column"
    return table, ""


def lossless_table(records: list) -> Optional[pa.Table]:
    return table_or_reason(records)[0]


def text_style(text: str, value) -> Optional[Dict[str, Any]]:
    """json.dumps arguments that give back *text* from its parsed *value*, or None when none of TEXT_STYLES does."""
    for style in TEXT_STYLES:
        if json.dumps(value, **style) == text:
            return style
    return None


@dataclass
class Extraction:
    pointer: str  # where the array goes back in the envelope
    envelope: Any  # the value with the array replaced by []; None when the array is the whole value
    table: pa.Table
    array_bytes: int
    envelope_bytes: int
    style: Optional[Dict[str, Any]]  # for a text result, the json.dumps arguments that reproduce it


@dataclass
class Inspected:
    kind: str  # "text" | "json"
    raw: bytes  # the text as UTF-8, or the value as compact JSON
    shape: str
    rows: int
    cols: int
    extraction: Optional[Extraction] = None


def split(value, max_envelope_bytes: int, min_array_bytes: int) -> Tuple[Optional[Extraction], str]:
    """(the array of flat records in *value* with what is left around it, "") or (None, why the result is not split).

    Worth splitting: the array is larger than *min_array_bytes* and the envelope, which travels uncompressed, is at most
    *max_envelope_bytes*; with both set to the inline cutoff the array holds most of the bytes. Exact: see `table_or_reason`."""
    records = records_in(value)
    if not records:
        return None, "no array of records"
    if len(records) < 2:
        return None, "one record"
    try:
        if records is value:
            key, envelope, envelope_bytes = None, None, 0
        else:
            key = next(k for k, v in value.items() if v is records)
            envelope = {k: ([] if k == key else v) for k, v in value.items()}
            envelope_bytes = len(json.dumps(envelope, **COMPACT).encode())
        array_bytes = len(json.dumps(records, **COMPACT).encode())
    except UnicodeEncodeError:  # "\ud835" alone parses to a string that UTF-8 cannot carry
        return None, "a string that is not valid Unicode"
    if array_bytes <= min_array_bytes:
        return None, "array at most the inline cutoff"
    if envelope_bytes > max_envelope_bytes:
        return None, "envelope over the inline cutoff"
    table, why = table_or_reason(records)
    if table is None:
        return None, why
    return Extraction(pointer_to(key), envelope, table, array_bytes, envelope_bytes, None), ""


def extract(value, max_envelope_bytes: int, min_array_bytes: int) -> Optional[Extraction]:
    return split(value, max_envelope_bytes, min_array_bytes)[0]


def inspect(value, inline_cutoff: int, extracting: bool = True) -> Inspected:
    """What a tool result is and, when it is over the inline cutoff, the record array that can leave through the table arms.

    A str is a text result and must come back as the same string, so a text that holds JSON is only split when one of
    TEXT_STYLES rebuilds it exactly. Anything else is a JSON value and must come back as an equal value."""
    if isinstance(value, str):
        parsed = parse(value)
        shape, rows, cols, _ = classify(value, parsed)
        found = Inspected("text", value.encode("utf-8"), shape, rows, cols)
    else:
        parsed = value
        shape, rows, cols, _ = shape_of(value)
        try:
            raw = json.dumps(value, **COMPACT).encode("utf-8")
        except UnicodeEncodeError:  # a lone surrogate in a string: only the escaped form can be sent
            raw = json.dumps(value, separators=COMPACT["separators"]).encode("ascii")
        found = Inspected("json", raw, shape, rows, cols)
    if not extracting or parsed is None or len(found.raw) <= inline_cutoff:
        return found
    extraction = extract(parsed, inline_cutoff, inline_cutoff)
    if extraction is not None and found.kind == "text":
        extraction.style = text_style(value, parsed)
        if extraction.style is None:
            return found
    found.extraction = extraction
    return found


def assemble(envelope, pointer: str, records: List[Dict[str, Any]], style: Optional[Dict[str, Any]] = None):
    """The original result from its envelope and the extracted records: the value, or its text when *style* is given."""
    if pointer == "":
        value = records
    else:
        key = pointer[1:].replace("~1", "/").replace("~0", "~")
        value = {k: (records if k == key else v) for k, v in envelope.items()}
    return json.dumps(value, **style) if style is not None else value
