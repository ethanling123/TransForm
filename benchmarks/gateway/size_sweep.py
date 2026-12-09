"""A recording of results that compress poorly, by size: each is one text block holding binary data as base64, as a
tool that reads a file or takes a screenshot returns it. The recorded benchmarks hold no such result of any size
(their largest compress more than tenfold), so this is where delivery behind a link can be compared with the reply.

    .venv/bin/python -m benchmarks.gateway.size_sweep results/gateway_sweep/sweep.jsonl
"""

from __future__ import annotations

import base64
import json
import random
import sys
from pathlib import Path

SIZES = (65_536, 262_144, 1_048_576, 4_194_304, 16_777_216)
PER_SIZE = 4


def main() -> None:
    out = Path(sys.argv[1])
    out.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(21)
    with open(out, "w") as fh:
        for size in SIZES:
            for n in range(PER_SIZE):
                text = base64.b64encode(rng.randbytes(size)).decode()
                fh.write(json.dumps({"server": "files", "task": f"sweep-{size}", "tool": "read_binary_file",
                                     "arguments": {"path": f"{size}_{n}.bin"},
                                     "result": {"content": [{"type": "text", "text": text}], "isError": False}}) + "\n")


if __name__ == "__main__":
    main()
